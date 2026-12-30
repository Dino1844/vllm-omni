# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Admission control for host memory used during diffusion startup.

Diffusion workers may materialize one host-side copy of a checkpoint while the
DLO loader is being initialized.  This guard runs before executor workers are
spawned and serializes startup across independent engine launches on one host.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

_GIB = 1024**3
_DEFAULT_MULTIPLIER = 1.25
_DEFAULT_RESERVE_GIB = 32.0
_DEFAULT_LOCK_PATH = "/tmp/vllm-omni-diffusion-host-memory.lock"
_DEFAULT_ORDINARY_LOAD_LOCK_PATH = "/tmp/vllm-omni-diffusion-ordinary-load.lock"
_WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".sft"})


_CGROUP_UNLIMITED_THRESHOLD = 1 << 60


def _read_int_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _read_stat_key(path: Path, key: str) -> int:
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == key:
                    return max(0, int(parts[1]))
    except (OSError, ValueError):
        return 0
    return 0


def _read_cgroup_v2_available_bytes(
    *,
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Return the tightest available memory across cgroup v2 ancestors, if bounded."""
    rel_path = ""
    try:
        for line in proc_cgroup.read_text(encoding="utf-8").splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
                rel_path = parts[2].strip().lstrip("/")
                break
    except OSError:
        rel_path = ""

    candidate_dirs: list[Path] = []
    if rel_path:
        current = cgroup_root / rel_path
        while True:
            candidate_dirs.append(current)
            if current == cgroup_root or current.parent == current:
                break
            current = current.parent
    else:
        candidate_dirs.append(cgroup_root)

    tightest: int | None = None
    for cg_dir in candidate_dirs:
        limit = _read_int_file(cg_dir / "memory.max")
        if limit is None or limit >= _CGROUP_UNLIMITED_THRESHOLD:
            continue
        usage = _read_int_file(cg_dir / "memory.current")
        if usage is None:
            continue
        reclaimable = _read_stat_key(cg_dir / "memory.stat", "inactive_file")
        effective_used = max(0, usage - reclaimable)
        avail = max(0, limit - effective_used)
        tightest = avail if tightest is None else min(tightest, avail)
    return tightest


def _read_cgroup_v1_available_bytes(
    *,
    cgroup_mem_root: Path = Path("/sys/fs/cgroup/memory"),
) -> int | None:
    """Return available memory from legacy cgroup v1 memory controller, if bounded."""
    limit = _read_int_file(cgroup_mem_root / "memory.limit_in_bytes")
    if limit is None or limit >= _CGROUP_UNLIMITED_THRESHOLD:
        return None
    usage = _read_int_file(cgroup_mem_root / "memory.usage_in_bytes")
    if usage is None:
        return None
    reclaimable = _read_stat_key(cgroup_mem_root / "memory.stat", "total_inactive_file")
    effective_used = max(0, usage - reclaimable)
    return max(0, limit - effective_used)


def _read_host_meminfo_available_bytes(meminfo_path: Path = Path("/proc/meminfo")) -> int | None:
    """Return host available memory from Linux procfs, when available."""
    try:
        with meminfo_path.open(encoding="utf-8") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _read_available_memory_bytes() -> int | None:
    """Return effective available memory bounded by both host MemAvailable and container cgroup limits."""
    host_avail = _read_host_meminfo_available_bytes()
    cgroup_avail = _read_cgroup_v2_available_bytes()
    if cgroup_avail is None:
        cgroup_avail = _read_cgroup_v1_available_bytes()
    if host_avail is not None and cgroup_avail is not None:
        return min(host_avail, cgroup_avail)
    return cgroup_avail if cgroup_avail is not None else host_avail


def _checkpoint_bytes(model: str | os.PathLike[str] | None) -> int | None:
    """Sum local checkpoint files without opening or materializing tensors."""
    if not model:
        return None
    path = Path(model).expanduser()
    try:
        if path.is_file():
            return path.stat().st_size if path.suffix.lower() in _WEIGHT_SUFFIXES else None
        if not path.is_dir():
            return None
        total = 0
        found = False
        for file_path in path.rglob("*"):
            if not file_path.is_file() or file_path.suffix.lower() not in _WEIGHT_SUFFIXES:
                continue
            with contextlib.suppress(OSError):
                total += file_path.stat().st_size
                found = True
        return total if found else None
    except OSError:
        return None


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r", name, value)
        return default
    return parsed if parsed > 0 else default


def _guard_enabled() -> bool:
    return os.environ.get("VLLM_OMNI_HOST_MEMORY_GUARD", "1").strip().lower() not in {"0", "false", "off", "no"}


def _ordinary_load_serialization_enabled() -> bool:
    """Return whether DLO ordinary weight materialization is serialized.

    Direct checkpoint mmap does not enter this gate. The gate only protects
    the fallback path where several diffusion workers would otherwise read and
    cast every checkpoint shard concurrently. The admission guard remains the
    authority for the total host-memory budget.
    """
    return os.environ.get("VLLM_OMNI_HOST_LOAD_SERIALIZE", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def _open_shared_lock_file(lock_path: Path) -> int:
    """Open a lock file with a cross-user readable mode and atomic publish."""
    try:
        return os.open(lock_path, os.O_RDWR)
    except FileNotFoundError:
        pass
    except PermissionError:
        return os.open(lock_path, os.O_RDONLY)

    tmp_fd, tmp_path = tempfile.mkstemp(dir=lock_path.parent, prefix=".vllm_omni_memory_lock_")
    published = False
    try:
        os.fchmod(tmp_fd, 0o644)
        try:
            os.link(tmp_path, lock_path)
        except FileExistsError:
            pass
        else:
            published = True
            return tmp_fd
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        if not published:
            with contextlib.suppress(OSError):
                os.close(tmp_fd)

    try:
        return os.open(lock_path, os.O_RDWR)
    except PermissionError:
        return os.open(lock_path, os.O_RDONLY)


@contextmanager
def _shared_lock(lock_path: Path) -> Iterator[int]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = _open_shared_lock_file(lock_path)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def host_memory_guard(
    model: str | os.PathLike[str] | None,
    worker_count: int,
) -> Iterator[None]:
    """Budget one host checkpoint per local worker before spawning the group.

    Only the worker can verify which weights are covered by mmap or a host
    weight plan. Even with DLO AllGather, ordinary loading can materialize a
    private copy on every rank. Serializing those reads bounds transient
    allocations while the loaded weights can stay resident together.

    The check is intentionally fail-closed for known local checkpoints.  A
    remote model identifier has no local size to inspect and is logged then
    allowed to proceed.  The lock prevents two independent launches from both
    passing the check before either has materialized its workers.
    """
    if not _guard_enabled():
        yield
        return
    try:
        workers = max(1, int(worker_count))
    except (TypeError, ValueError):
        workers = 1

    checkpoint_bytes = _checkpoint_bytes(model)
    if checkpoint_bytes is None:
        logger.info("Host memory guard skipped because checkpoint size is unavailable for model=%r", model)
        yield
        return

    multiplier = _env_float("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", _DEFAULT_MULTIPLIER)
    reserve_gib = _env_float("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", _DEFAULT_RESERVE_GIB)
    required_bytes = int(checkpoint_bytes * workers * multiplier + reserve_gib * _GIB)
    lock_path = Path(os.environ.get("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", _DEFAULT_LOCK_PATH))

    with _shared_lock(lock_path) as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        available_bytes = _read_available_memory_bytes()
        if available_bytes is None:
            logger.warning("Host memory guard could not read MemAvailable, allowing startup")
        elif available_bytes < required_bytes:
            raise MemoryError(
                "Insufficient host memory for diffusion startup: "
                f"available={available_bytes / _GIB:.1f} GiB, "
                f"estimated_required={required_bytes / _GIB:.1f} GiB, "
                f"checkpoint={checkpoint_bytes / _GIB:.1f} GiB, workers={workers}, "
                f"multiplier={multiplier:.2f}, reserve={reserve_gib:.1f} GiB. "
                "Reduce the local worker count or free host memory before retrying."
            )
        else:
            logger.info(
                "Host memory admission passed for diffusion startup: available=%.1f GiB, "
                "estimated_required=%.1f GiB, checkpoint=%.1f GiB, workers=%d",
                available_bytes / _GIB,
                required_bytes / _GIB,
                checkpoint_bytes / _GIB,
                workers,
            )
        try:
            yield
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)


@contextmanager
def ordinary_weight_load_guard(*, enabled: bool = True) -> Iterator[None]:
    """Serialize ordinary checkpoint materialization across local workers.

    A DLO fallback still needs every worker to materialize its own host
    weights. Serializing shard reads and dtype casts avoids the transient IO
    and allocator spike caused by four workers loading the same checkpoint at
    once. This lock is separate from :func:`host_memory_guard`, which is held
    by the parent while workers are being created.
    """
    if not enabled or not _ordinary_load_serialization_enabled():
        yield
        return

    lock_path = Path(os.environ.get("VLLM_OMNI_HOST_LOAD_LOCK_PATH", _DEFAULT_ORDINARY_LOAD_LOCK_PATH))
    with _shared_lock(lock_path) as lock_fd:
        logger.info("Waiting for ordinary diffusion weight-load slot: %s", lock_path)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        logger.info("Acquired ordinary diffusion weight-load slot: %s", lock_path)
        try:
            yield
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            logger.info("Released ordinary diffusion weight-load slot: %s", lock_path)
