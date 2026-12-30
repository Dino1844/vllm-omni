# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_omni.diffusion import startup_memory_guard as guard

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _write_checkpoint(path: Path, size: int = 100) -> Path:
    path.mkdir()
    (path / "model-00001.safetensors").write_bytes(b"0" * size)
    return path


def test_checkpoint_bytes_sums_supported_shards(tmp_path):
    model = _write_checkpoint(tmp_path / "model", 11)
    (model / "model-00002.safetensors").write_bytes(b"1" * 7)
    (model / "tokenizer.json").write_bytes(b"x" * 100)
    assert guard._checkpoint_bytes(model) == 18


def test_host_memory_guard_rejects_before_startup(monkeypatch, tmp_path):
    model = _write_checkpoint(tmp_path / "model", 100)
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 100)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "2")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "0.000000001")

    with pytest.raises(MemoryError, match="Insufficient host memory"):
        with guard.host_memory_guard(model, worker_count=2):
            raise AssertionError("startup must not enter the guarded section")


def test_host_memory_guard_allows_when_budget_fits(monkeypatch, tmp_path):
    model = _write_checkpoint(tmp_path / "model", 100)
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 1000)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "2")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "0.000000001")

    with guard.host_memory_guard(model, worker_count=2):
        entered = True
    assert entered


def test_host_memory_guard_can_use_effective_copy_count(monkeypatch, tmp_path):
    model = _write_checkpoint(tmp_path / "model", 100)
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 250)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "2")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "0.000000001")

    with guard.host_memory_guard(model, worker_count=2, effective_copies=1):
        entered = True
    assert entered


def test_host_memory_guard_skips_unknown_model(monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 0)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    with guard.host_memory_guard("remote/model-id", worker_count=4):
        entered = True
    assert entered


def test_host_memory_guard_can_be_disabled(monkeypatch, tmp_path):
    model = _write_checkpoint(tmp_path / "model", 100)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD", "0")
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 0)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    with guard.host_memory_guard(model, worker_count=4):
        entered = True
    assert entered


def test_ordinary_weight_load_guard_can_be_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_HOST_LOAD_SERIALIZE", "0")
    monkeypatch.setenv("VLLM_OMNI_HOST_LOAD_LOCK_PATH", str(tmp_path / "load.lock"))
    with guard.ordinary_weight_load_guard():
        entered = True
    assert entered
    assert not (tmp_path / "load.lock").exists()


def test_ordinary_weight_load_guard_uses_separate_lock(monkeypatch, tmp_path):
    load_lock = tmp_path / "load.lock"
    memory_lock = tmp_path / "memory.lock"
    monkeypatch.setenv("VLLM_OMNI_HOST_LOAD_LOCK_PATH", str(load_lock))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(memory_lock))

    with guard.ordinary_weight_load_guard():
        assert load_lock.exists()
        assert not memory_lock.exists()

    assert load_lock.exists()


def test_shared_lock_is_cross_user_readable(monkeypatch, tmp_path):
    lock_path = tmp_path / "memory.lock"
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(lock_path))
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 10**12)
    model = _write_checkpoint(tmp_path / "model", 100)

    with guard.host_memory_guard(model, worker_count=2):
        assert lock_path.stat().st_mode & 0o777 == 0o644


def test_stage_diffusion_proc_checks_memory_before_engine_creation(monkeypatch):
    import vllm_omni.diffusion.stage_diffusion_proc as stage_diffusion_proc
    from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProc

    od_config = SimpleNamespace(model=None, num_gpus=3)
    proc = StageDiffusionProc("local-model", od_config)
    calls: dict[str, object] = {}

    @contextmanager
    def fake_guard(model, worker_count, **kwargs):
        calls["model"] = model
        calls["worker_count"] = worker_count
        calls.update(kwargs)
        yield

    monkeypatch.setattr(proc, "_enrich_config", lambda: None)
    monkeypatch.setattr(stage_diffusion_proc, "host_memory_guard", fake_guard)
    monkeypatch.setattr(
        stage_diffusion_proc.DiffusionEngine,
        "make_engine",
        staticmethod(lambda config, **kwargs: object()),
    )

    proc.initialize()
    try:
        assert calls == {"model": "local-model", "worker_count": 3}
    finally:
        proc._executor.shutdown(wait=True)


def test_stage_diffusion_proc_skips_local_guard_for_coupled_cohort(monkeypatch):
    import vllm_omni.diffusion.stage_diffusion_proc as stage_diffusion_proc
    from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec
    from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProc

    od_config = SimpleNamespace(model=None, num_gpus=1)
    bootstrap = BootstrapSpec(
        generation=0,
        master_addr="127.0.0.1",
        master_port=29501,
        dp_rank=0,
        dp_size=4,
    )
    proc = StageDiffusionProc("local-model", od_config, bootstrap_spec=bootstrap)
    created = False

    def forbidden_guard(*_args, **_kwargs):
        raise AssertionError("coupled cohort must use the StageRuntime admission")

    monkeypatch.setattr(proc, "_enrich_config", lambda: None)
    monkeypatch.setattr(stage_diffusion_proc, "host_memory_guard", forbidden_guard)

    def make_engine(_config, **_kwargs):
        nonlocal created
        created = True
        return object()

    monkeypatch.setattr(stage_diffusion_proc.DiffusionEngine, "make_engine", staticmethod(make_engine))

    proc.initialize()
    try:
        assert created
    finally:
        proc._executor.shutdown(wait=True)


def test_stage_runtime_admits_coupled_group_once(monkeypatch):
    import vllm_omni.engine.stage_runtime as stage_runtime
    from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec

    runtime = object.__new__(stage_runtime.StageRuntime)
    runtime._model = "local-model"
    runtime._diffusion_cohorts = {}
    runtime._init_cancelled = lambda: False
    runtime._get_omni_master_server = lambda: None
    bootstrap = BootstrapSpec(
        generation=0,
        master_addr="127.0.0.1",
        master_port=29501,
        dp_rank=0,
        dp_size=4,
    )
    plans = [
        SimpleNamespace(
            bootstrap_spec=bootstrap,
            stage_cfg=object(),
            replica_id=replica_id,
            dp_group_id="group-0",
            metadata=SimpleNamespace(stage_id=0, runtime_cfg={}),
        )
        for replica_id in range(4)
    ]
    calls: dict[str, object] = {}

    @contextmanager
    def fake_guard(model, worker_count, **kwargs):
        calls["guard"] = (model, worker_count, kwargs)
        yield

    class FakeCohort:
        def __init__(self, stage_id, group_id=None):
            self.group_id = group_id
            self.has_pending_exits = False

        def start(self, group_plans, *_args):
            calls["members"] = len(group_plans)
            return [object() for _ in group_plans]

        def shutdown(self):
            calls["shutdown"] = True

    monkeypatch.setattr(stage_runtime, "host_memory_guard", fake_guard)
    monkeypatch.setattr(stage_runtime, "DiffusionCohort", FakeCohort)

    clients = runtime._initialize_local_diffusion_cohort(plans, 5)
    assert len(clients) == 4
    assert calls == {"guard": ("local-model", 4, {"effective_copies": None}), "members": 4}


def test_stage_runtime_admission_counts_all_coupled_workers(monkeypatch):
    import vllm_omni.engine.stage_runtime as stage_runtime
    from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec

    runtime = object.__new__(stage_runtime.StageRuntime)
    runtime._model = "local-model"
    runtime._diffusion_cohorts = {}
    runtime._init_cancelled = lambda: False
    runtime._get_omni_master_server = lambda: None
    plans = []
    for replica_rank in range(2):
        bootstrap = BootstrapSpec(
            generation=0,
            master_addr="127.0.0.1",
            master_port=29501,
            dp_rank=replica_rank,
            dp_size=2,
        )
        plans.append(
            SimpleNamespace(
                bootstrap_spec=bootstrap,
                stage_cfg=object(),
                replica_id=replica_rank,
                dp_group_id=f"group-{replica_rank}",
                metadata=SimpleNamespace(stage_id=0, runtime_cfg={}),
            )
        )
    calls: dict[str, object] = {}

    @contextmanager
    def fake_guard(model, worker_count, **kwargs):
        calls["guard"] = (model, worker_count, kwargs)
        yield

    class FakeCohort:
        def __init__(self, stage_id, group_id=None):
            self.group_id = group_id
            self.has_pending_exits = False

        def start(self, group_plans, *_args):
            calls.setdefault("members", []).append(len(group_plans))
            return [object() for _ in group_plans]

        def shutdown(self):
            pass

    monkeypatch.setattr(stage_runtime, "host_memory_guard", fake_guard)
    monkeypatch.setattr(stage_runtime, "DiffusionCohort", FakeCohort)

    clients = runtime._initialize_local_diffusion_cohort(plans, 5)
    assert len(clients) == 2
    assert calls == {"guard": ("local-model", 2, {"effective_copies": None}), "members": [2]}


def test_cgroup_v2_available_bytes_respects_tightest_ancestor_and_reclaimable(tmp_path):
    cg_root = tmp_path / "cgroup"
    pod_dir = cg_root / "kubepods" / "pod1"
    ctr_dir = pod_dir / "ctr1"
    ctr_dir.mkdir(parents=True)
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/kubepods/pod1/ctr1\n", encoding="utf-8")

    # Container itself has "max", parent pod caps at 1000 bytes with 600 used and 100 inactive_file.
    (ctr_dir / "memory.max").write_text("max\n", encoding="utf-8")
    (ctr_dir / "memory.current").write_text("400\n", encoding="utf-8")
    (pod_dir / "memory.max").write_text("1000\n", encoding="utf-8")
    (pod_dir / "memory.current").write_text("600\n", encoding="utf-8")
    (pod_dir / "memory.stat").write_text("anon 500\ninactive_file 100\n", encoding="utf-8")

    avail = guard._read_cgroup_v2_available_bytes(proc_cgroup=proc_cg, cgroup_root=cg_root)
    assert avail == 500


def test_cgroup_v1_available_bytes_ignores_unlimited_and_reads_bounded(tmp_path):
    cg_mem = tmp_path / "cg1"
    cg_mem.mkdir()
    (cg_mem / "memory.limit_in_bytes").write_text(f"{(1 << 63) - 4096}\n", encoding="utf-8")
    (cg_mem / "memory.usage_in_bytes").write_text("1000\n", encoding="utf-8")
    assert guard._read_cgroup_v1_available_bytes(cgroup_mem_root=cg_mem) is None

    (cg_mem / "memory.limit_in_bytes").write_text("2000\n", encoding="utf-8")
    (cg_mem / "memory.usage_in_bytes").write_text("1200\n", encoding="utf-8")
    (cg_mem / "memory.stat").write_text("total_inactive_file 200\n", encoding="utf-8")
    assert guard._read_cgroup_v1_available_bytes(cgroup_mem_root=cg_mem) == 1000


def test_available_memory_uses_min_of_host_and_cgroup(monkeypatch):
    monkeypatch.setattr(guard, "_read_host_meminfo_available_bytes", lambda: 10_000)
    monkeypatch.setattr(guard, "_read_cgroup_v2_available_bytes", lambda: 2_500)
    monkeypatch.setattr(guard, "_read_cgroup_v1_available_bytes", lambda: None)
    assert guard._read_available_memory_bytes() == 2_500

    monkeypatch.setattr(guard, "_read_cgroup_v2_available_bytes", lambda: None)
    monkeypatch.setattr(guard, "_read_cgroup_v1_available_bytes", lambda: 15_000)
    assert guard._read_available_memory_bytes() == 10_000
