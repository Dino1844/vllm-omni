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
import json
import logging
import math
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from vllm_omni.diffusion.distributed.bootstrap import remaining_startup_time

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


def _read_cgroup_available_bytes(proc_cgroup: Path, root: Path, *, v1: bool) -> int | None:
    """Find the tightest effective memory limit from the process group up to the mount root."""
    current = root
    try:
        for line in proc_cgroup.read_text(encoding="utf-8").splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            hierarchy, controllers, path = parts
            matches = "memory" in controllers.split(",") if v1 else hierarchy == "0" and not controllers
            if matches:
                relative = Path(path.lstrip("/"))
                if ".." not in relative.parts:
                    current = root / relative
                break
    except OSError:
        pass  # A container may only expose its own cgroup at the mount root.

    limit_file = "memory.limit_in_bytes" if v1 else "memory.max"
    usage_file = "memory.usage_in_bytes" if v1 else "memory.current"
    inactive_key = "total_inactive_file" if v1 else "inactive_file"
    tightest: int | None = None
    while True:
        limit = _read_int_file(current / limit_file)
        if limit is not None and limit < _CGROUP_UNLIMITED_THRESHOLD:
            usage = _read_int_file(current / usage_file)
            if usage is not None:
                reclaimable = _read_stat_key(current / "memory.stat", inactive_key)
                available = max(0, limit - max(0, usage - reclaimable))
                tightest = available if tightest is None else min(tightest, available)
        if current == root:
            return tightest
        current = current.parent


def _read_cgroup_v2_available_bytes(
    *,
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    return _read_cgroup_available_bytes(proc_cgroup, cgroup_root, v1=False)


def _read_cgroup_v1_available_bytes(
    *,
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_mem_root: Path = Path("/sys/fs/cgroup/memory"),
) -> int | None:
    return _read_cgroup_available_bytes(proc_cgroup, cgroup_mem_root, v1=True)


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
        if math.isfinite(parsed) and parsed > 0:
            return parsed
    except ValueError:
        pass
    logger.warning("Ignoring invalid %s=%r, using %s", name, value, default)
    return default


def _guard_enabled(*, default: bool) -> bool:
    setting = os.environ.get("VLLM_OMNI_HOST_MEMORY_GUARD", "").strip().lower()
    if setting in {"1", "true", "on", "yes"}:
        return True
    if setting in {"0", "false", "off", "no"}:
        return False
    return default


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


def _acquire_memory_lock(fd: int, deadline: float | None, cancelled: Event | None) -> None:
    if deadline is None and cancelled is None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    while True:
        remaining = remaining_startup_time(deadline, cancelled, "waiting for the host memory lock")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            delay = min(0.1, remaining)
            if cancelled is None:
                time.sleep(delay)
            else:
                cancelled.wait(delay)


@dataclass(frozen=True)
class HostMemoryBudget:
    """One launch-time snapshot shared by workers while the parent holds the lock."""

    workers: int
    available_bytes: int
    checkpoint_bytes: int
    multiplier: float
    reserve_gib: float
    dit_bytes: dict[str, int]

    def check(self, per_worker: int, phase: str) -> None:
        required = per_worker * self.workers * self.multiplier + self.reserve_gib * _GIB
        detail = (
            f"{phase}, available={self.available_bytes / _GIB:.1f} GiB, "
            f"estimated_required={required / _GIB:.1f} GiB, "
            f"checkpoint={self.checkpoint_bytes / _GIB:.1f} GiB, workers={self.workers}, "
            f"per_worker={per_worker / _GIB:.1f} GiB, "
            f"multiplier={self.multiplier:.2f}, reserve={self.reserve_gib:.1f} GiB"
        )
        if self.available_bytes < required:
            raise MemoryError(
                f"Insufficient host memory for diffusion startup: {detail}. "
                "Free host memory or reduce the local worker count. "
                "Verify peak usage before lowering VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER "
                "or VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB."
            )
        logger.info("Host memory admission passed for diffusion startup: %s", detail)


def _uses_standard_weight_sources(config: object) -> bool:
    """Can the default pipeline's source inventory be used for admission?"""
    from vllm_omni.diffusion.weight_management.startup import is_unified

    return not (
        is_unified(config)
        or getattr(config, "diffusion_load_format", "default") != "default"
        or getattr(config, "host_weight_runtime_mode", "disabled") != "disabled"
        or getattr(config, "quantization_config", None) is not None
        or getattr(config, "lora_path", None)
        or getattr(config, "lora_application", None) == "startup-merge"
        or getattr(config, "custom_pipeline_args", None)
    )


def _can_plan_dit_shards(config: object) -> bool:
    """Only a local dense DLO launch can defer the DiT part of admission."""
    from vllm_omni.diffusion.offloader.config import DIT_COMPONENT, OffloadStrategy, resolve_offload

    parallel = getattr(config, "parallel_config", None)
    if (
        parallel is None
        or (
            (getattr(parallel, "data_parallel_size", 1) or 1) <= 1
            and (getattr(parallel, "sequence_parallel_size", 1) or 1) <= 1
        )
        or not _uses_standard_weight_sources(config)
        or getattr(config, "weight_sharing", None) is not None
        or getattr(parallel, "use_hsdp", False)
        or getattr(parallel, "tensor_parallel_size", 1) != 1
        or getattr(parallel, "pipeline_parallel_size", 1) != 1
    ):
        return False
    resolved = resolve_offload(config)
    return (
        resolved.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
        and resolved.offloads(DIT_COMPONENT)
        and resolved.uses_allgather(DIT_COMPONENT)
    )


def _local_safetensors_files(folder: Path) -> list[Path]:
    """Use the default loader's index precedence or decline the smaller budget."""
    from vllm_omni.diffusion.utils.hf_utils import PT_INDEX_FILES, SAFETENSORS_INDEX_FILES, read_weight_index

    indices = [folder / file for file in SAFETENSORS_INDEX_FILES if (folder / file).is_file()]
    if len(indices) > 1:
        raise ValueError(f"Ambiguous local weights in {folder}")
    if indices:
        shards = read_weight_index(indices[0])
        if any(Path(shard).name != shard or not shard.endswith(".safetensors") for shard in shards):
            raise ValueError(f"Ambiguous local weights in {folder}")
        files = [folder / shard for shard in shards]
    else:
        # Indexed PT wins over loose safetensors. Unknown formats
        # retain the conservative checkpoint budget before spawn.
        if any((folder / file).is_file() for file in PT_INDEX_FILES):
            raise ValueError(f"Ambiguous local weights in {folder}")
        files = list(folder.glob("*.safetensors"))
        if not files and _checkpoint_bytes(folder) is not None:
            raise ValueError(f"Ambiguous local weights in {folder}")
    return files


def _local_shared_consumer_bytes(model: Path, config: object, workers: int) -> tuple[int, int] | None:
    """Price private entries only for a verified, root-checkpoint sharing deployment."""
    from vllm_omni.distributed.weight_sharing.runtime import CONFIG_KEY

    if CONFIG_KEY not in (getattr(config, "additional_config", None) or {}):
        return None

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.model_loader.host_weight_plan import private_checkpoint_bytes
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
    from vllm_omni.diffusion.registry import resolve_diffusion_pipeline_cls
    from vllm_omni.distributed.weight_sharing.worker_session import resolve_worker_sharing

    # The current sharing profile uses a single root source, plain
    # safetensors and an early name filter. Never infer sharing from a flag.
    if (
        not isinstance(config, OmniDiffusionConfig)
        or not get_diffusion_model_metadata(config.model_class_name).single_root_checkpoint
        or config.parallel_config.tensor_parallel_size != workers
        or not model.is_dir()
    ):
        return None
    try:
        model_id = str(model.resolve())
        for rank in range(workers):
            sharing = resolve_worker_sharing(config, role="consumer", rank=rank)
            if sharing is None or sharing[0].tp_size != workers or sharing[0].model_id != model_id:
                return None
        get_adapter = getattr(resolve_diffusion_pipeline_cls(config), "get_weight_sharing_adapter", None)
        if not callable(get_adapter):
            return None
        files = _local_safetensors_files(model)
        if not files:
            return None
        private = private_checkpoint_bytes(files, get_adapter().is_shared_checkpoint_name)
        if private is not None:
            return private, sum(file.stat().st_size for file in files)
    except (OSError, ValueError, TypeError):
        return None
    return None


def _local_component_bytes(model: Path, config: object) -> tuple[int, dict[str, int]] | None:
    """Return private bytes and candidate DiT sizes for a known local layout.

    The model index names the pipeline. Its second expert can be present on
    disk even when absent from the index. Only the worker knows which experts
    the requested stage actually instantiated.
    """
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata

    try:
        model_class = getattr(config, "model_class_name", None)
        if get_diffusion_model_metadata(model_class).single_root_checkpoint:
            files = _local_safetensors_files(model)
            return (sum(file.stat().st_size for file in files), {}) if files else None
        with (model / "model_index.json").open(encoding="utf-8") as f:
            index = json.load(f)
        if not isinstance(index, dict) or not isinstance(index.get("_class_name"), str):
            return None
        if model_class not in (None, index["_class_name"]):
            return None
        dits = get_diffusion_model_metadata(index["_class_name"]).deferred_dit_sources
        if not dits:
            return None
        # These pipelines load private components during construction. Use
        # the index for their shards as well, excluding stale local copies.
        names = set(dits) | {"text_encoder", "vae"}
        names.update(name for name, spec in index.items() if isinstance(spec, list) and len(spec) == 2 and spec[0])
        sizes: dict[str, int] = {}
        for name in names:
            if not name.isidentifier():
                return None
            folder = model / name
            if not folder.is_dir():
                continue
            files = _local_safetensors_files(folder)
            if files:
                sizes[name] = sum(file.stat().st_size for file in files)
        candidates = {name: sizes.pop(name) for name in dits if name in sizes}
        return (sum(sizes.values()), candidates) if candidates else None
    except (OSError, ValueError):
        return None


@contextmanager
def host_memory_guard(
    model: str | os.PathLike[str] | None,
    worker_count: int | None,
    *,
    config: object | None = None,
    deadline: float | None = None,
    cancelled: Event | None = None,
) -> Iterator[HostMemoryBudget | None]:
    """Serialize local launches and admit private state before spawning workers.

    For eligible DLO models the loader finishes admission against this same
    snapshot, before either packing a validated plan or loading ordinary weights.
    A verified sharing consumer needs only the entries its loader will read.
    """
    remaining_startup_time(deadline, cancelled, "before host memory admission")
    if not _guard_enabled(default=worker_count is not None and worker_count > 1):
        yield None
        return
    if worker_count is None:
        logger.warning("Skipping VLLM_OMNI_HOST_MEMORY_GUARD because the executor's local worker count is unknown")
        yield None
        return

    workers = max(1, worker_count)
    components = None
    shared = None
    if model and config is not None and _uses_standard_weight_sources(config):
        root = Path(model).expanduser()
        if getattr(config, "additional_config", None):
            shared = _local_shared_consumer_bytes(root, config, workers)
        if shared is None:
            components = _local_component_bytes(root, config)
    private, dit_bytes = components or (0, {})
    checkpoint_bytes: int | None
    if shared is not None:
        private, checkpoint_bytes = shared
    else:
        checkpoint_bytes = private + sum(dit_bytes.values()) if components else _checkpoint_bytes(model)
    remaining_startup_time(deadline, cancelled, "after scanning the checkpoint")
    if checkpoint_bytes is None:
        logger.info("Host memory guard skipped because checkpoint size is unavailable for model=%r", model)
        yield None
        return

    multiplier = _env_float("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", _DEFAULT_MULTIPLIER)
    reserve_gib = _env_float("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", _DEFAULT_RESERVE_GIB)
    lock_path = Path(os.environ.get("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", _DEFAULT_LOCK_PATH))

    with _shared_lock(lock_path) as lock_fd:
        _acquire_memory_lock(lock_fd, deadline, cancelled)
        remaining_startup_time(deadline, cancelled, "after acquiring the host memory lock")
        available_bytes = _read_available_memory_bytes()
        remaining_startup_time(deadline, cancelled, "during host memory admission")
        budget = None
        if available_bytes is None:
            logger.warning("Host memory guard could not read MemAvailable, allowing startup")
        else:
            snapshot = HostMemoryBudget(workers, available_bytes, checkpoint_bytes, multiplier, reserve_gib, dit_bytes)
            if shared is not None:
                snapshot.check(private, "private entries with a shared backbone")
            elif dit_bytes and workers > 1 and _can_plan_dit_shards(config):
                snapshot.check(private, "private components before DiT planning")
                budget = snapshot
            else:
                snapshot.check(checkpoint_bytes, "private copy per worker")
        try:
            yield budget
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
