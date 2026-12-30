# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import fcntl
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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


def test_serializing_ordinary_loads_still_budgets_each_worker(monkeypatch, tmp_path):
    model = _write_checkpoint(tmp_path / "model", 100)
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 250)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD", "1")
    monkeypatch.setenv("VLLM_OMNI_HOST_LOAD_SERIALIZE", "1")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "2")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "0.000000001")

    with guard.host_memory_guard(model, worker_count=1):
        pass
    with pytest.raises(MemoryError, match="workers=2"), guard.host_memory_guard(model, worker_count=2):
        pytest.fail("both workers can retain their own weights")


@pytest.mark.parametrize("setting", ["MULTIPLIER", "RESERVE_GIB"])
@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
def test_invalid_memory_estimate_uses_default(monkeypatch, tmp_path, caplog, setting, value):
    name = f"VLLM_OMNI_HOST_MEMORY_GUARD_{setting}"
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD", "1")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "1.25")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "32")
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(guard, "_checkpoint_bytes", lambda _: 4 * 2**30)
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 41 * 2**30)

    with pytest.raises(MemoryError, match="estimated_required=42.0 GiB"), guard.host_memory_guard("model", 2):
        pytest.fail("invalid settings must not bypass admission")
    assert name in caplog.text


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


@pytest.mark.parametrize(
    "backend,workers,override,reject",
    [
        (None, 1, None, False),
        ("mp", 1, None, False),
        ("uni", 1, "1", True),
        (None, 3, None, True),
        ("mp", 2, None, True),
        ("mp", 2, "0", False),
        ("vllm_omni.diffusion.executor.multiproc_executor.MultiprocDiffusionExecutor", 2, None, True),
        ("ray", 4, None, False),
        ("ray", 4, "1", False),
    ],
)
def test_stage_diffusion_proc_checks_memory_before_engine_creation(
    monkeypatch, tmp_path, caplog, backend, workers, override, reject
):
    from vllm_omni.diffusion.stage_diffusion_proc import DiffusionEngine, StageDiffusionProc

    config = SimpleNamespace(model=None, num_gpus=workers, distributed_executor_backend=backend, enrich_config=Mock())
    proc = StageDiffusionProc("model", config)
    make_engine = Mock()
    checkpoint = Mock(return_value=4 * 2**30)
    monkeypatch.setattr(DiffusionEngine, "make_engine", make_engine)
    monkeypatch.setattr(guard, "_checkpoint_bytes", checkpoint)
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 32 * 2**30)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.delenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", raising=False)
    monkeypatch.delenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", raising=False)
    if override is None:
        monkeypatch.delenv("VLLM_OMNI_HOST_MEMORY_GUARD", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD", override)

    try:
        if reject:
            with pytest.raises(MemoryError, match=f"workers={workers}"):
                proc.initialize()
            checkpoint.assert_called_once_with("model")
            make_engine.assert_not_called()
        else:
            proc.initialize()
            make_engine.assert_called_once()
            checkpoint.assert_not_called()
        if backend == "ray" and override == "1":
            assert "local worker count" in caplog.text
    finally:
        proc.close()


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


def _cohort_plans(group_size, groups):
    from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec
    from vllm_omni.engine.stage_init_utils import ReplicaInitPlan

    return [
        ReplicaInitPlan(
            num_replicas=group_size * groups,
            launch_mode="local",
            stage_cfg=object(),
            stage_connector_spec={},
            omni_kv_connector=(None, None, None),
            bootstrap_spec=BootstrapSpec(
                generation=0,
                master_addr="127.0.0.1",
                master_port=29501,
                dp_rank=replica_id % group_size,
                dp_size=group_size,
                visible_device=str(replica_id),
            ),
            replica_id=replica_id,
            dp_group_id=f"group-{replica_id // group_size}",
            metadata=SimpleNamespace(stage_id=0, runtime_cfg={}),
        )
        for replica_id in range(groups * group_size)
    ]


@pytest.mark.parametrize(("group_size", "groups"), [(4, 1), (2, 1), (2, 2)])
def test_stage_runtime_admits_each_coupled_group_once(monkeypatch, startup_clock, group_size, groups):
    import vllm_omni.engine.stage_runtime as stage_runtime

    runtime = stage_runtime.StageRuntime(
        stage_configs=[], model="local-model", config_path=None, stage_init_timeout=5, async_chunk=False
    )
    plans = _cohort_plans(group_size, groups)
    calls = []

    @contextmanager
    def fake_guard(model, worker_count, *, config, deadline, cancelled):
        assert model == "local-model"
        assert cancelled is runtime._init_cancelled
        assert deadline == 105.0  # All groups share the initial stage deadline.
        calls.append(("enter", worker_count))
        yield
        calls.append(("exit", worker_count))

    def start(self, group_plans, *_args):
        startup_clock.return_value += 1
        calls.append(("start", len(group_plans)))
        return [object() for _ in group_plans]

    monkeypatch.setattr(stage_runtime, "host_memory_guard", fake_guard)
    monkeypatch.setattr(stage_runtime.DiffusionCohort, "start", start)

    clients = runtime._initialize_local_diffusion_cohort(plans, 5)
    assert len(clients) == len(plans)
    assert calls == [("enter", group_size), ("start", group_size), ("exit", group_size)] * groups


@pytest.fixture(params=["startup", "recovery"])
def cohort_launch(monkeypatch, tmp_path, request):
    from vllm_omni.engine.stage_runtime import DiffusionCohort, StageRuntime

    model = _write_checkpoint(tmp_path / "model")
    runtime = StageRuntime(
        stage_configs=[], model=str(model), config_path=None, stage_init_timeout=5, async_chunk=False
    )
    lock = tmp_path / "guard.lock"
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD", "1")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(lock))
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 1024 * 2**30)
    start = Mock(return_value=[object(), object()])
    monkeypatch.setattr(DiffusionCohort, "start", start)
    launch = partial(runtime._initialize_local_diffusion_cohort, _cohort_plans(2, 1), 5)
    if request.param == "recovery":
        launch()
        start.reset_mock()
        launch = partial(runtime.recover_diffusion_cohort, 0, runtime._diffusion_cohorts[0][0], 1)
    return runtime, launch, start, lock


@pytest.fixture
def startup_clock(monkeypatch):
    from vllm_omni.diffusion.distributed import bootstrap
    from vllm_omni.engine import diffusion_cohort, stage_runtime

    clock = Mock(return_value=100.0)
    for module in (stage_runtime, diffusion_cohort, bootstrap):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock))
    return clock


@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "deadline"])
def test_contended_memory_lock_observes_startup_limits(monkeypatch, cohort_launch, startup_clock, cancel):
    runtime, launch, start, lock = cohort_launch
    waiting = threading.Event()
    flock = fcntl.flock

    def observe(fd, mode):
        if mode & fcntl.LOCK_EX:
            waiting.set()
        return flock(fd, mode)

    with ThreadPoolExecutor(max_workers=1) as pool, lock.open("a+") as held:
        flock(held, fcntl.LOCK_EX)
        monkeypatch.setattr(fcntl, "flock", observe)
        task = pool.submit(launch)
        assert waiting.wait(2)
        if cancel:
            runtime.cancel_initialization()
        else:
            startup_clock.return_value += 6
        with pytest.raises(RuntimeError if cancel else TimeoutError, match="cancelled" if cancel else "deadline"):
            task.result(timeout=2)
    start.assert_not_called()


@pytest.mark.parametrize("elapsed", [2, 5])
def test_admission_uses_cohort_startup_budget(monkeypatch, cohort_launch, startup_clock, elapsed):
    _, launch, start, _ = cohort_launch

    def available():
        startup_clock.return_value += elapsed
        return 1024 * 2**30

    monkeypatch.setattr(guard, "_read_available_memory_bytes", available)
    if elapsed == 5:
        with pytest.raises(TimeoutError, match="deadline"):
            launch()
        start.assert_not_called()
    else:
        launch()
        assert start.call_args.args[-1] == 5 - elapsed


@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "deadline"])
def test_contended_launch_lock_observes_startup_limits(monkeypatch, startup_clock, cancel):
    from vllm_omni.engine.stage_runtime import StageRuntime

    runtime = StageRuntime(stage_configs=[], model="model", config_path=None, stage_init_timeout=5, async_chunk=False)
    waiting = threading.Event()
    launch_lock = runtime._cohort_launch_lock

    def observe(deadline):
        waiting.set()
        return launch_lock(deadline)

    monkeypatch.setattr(runtime, "_cohort_launch_lock", observe)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD", "0")
    with ThreadPoolExecutor(max_workers=1) as pool, runtime._replica_launch_lock:
        task = pool.submit(runtime._initialize_local_diffusion_cohort, _cohort_plans(2, 1), 5)
        assert waiting.wait(2)
        if cancel:
            runtime.cancel_initialization()
        else:
            startup_clock.return_value += 6
        with pytest.raises(RuntimeError if cancel else TimeoutError, match="cancelled" if cancel else "deadline"):
            task.result(timeout=2)


@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "deadline"])
def test_late_worker_configuration_rolls_back_previous_rank(monkeypatch, startup_clock, cancel):
    from vllm_omni.diffusion import stage_diffusion_proc
    from vllm_omni.engine import stage_runtime

    runtime = stage_runtime.StageRuntime(
        stage_configs=[], model="model", config_path=None, stage_init_timeout=5, async_chunk=False
    )
    worker = Mock()

    def launch(*args, addresses, **kwargs):
        worker.addresses = addresses
        return worker

    manager = Mock(side_effect=launch)

    def configure(*args, bootstrap_spec):
        if bootstrap_spec.dp_rank == 0:
            startup_clock.return_value += 1
        elif cancel:
            runtime.cancel_initialization()
        else:
            startup_clock.return_value += 4

    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD", "0")
    monkeypatch.setattr(runtime, "_prepare_diffusion_kv_connectors", Mock())
    monkeypatch.setattr(stage_runtime, "scoped_spawn_device_env", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(stage_runtime, "build_diffusion_config", configure)
    monkeypatch.setattr(stage_diffusion_proc, "StageDiffusionProcManager", manager)
    with pytest.raises(RuntimeError if cancel else TimeoutError, match="cancelled" if cancel else "deadline"):
        runtime._initialize_local_diffusion_cohort(_cohort_plans(2, 1), 5)
    manager.assert_called_once()
    assert manager.call_args.kwargs["bootstrap_spec"].startup_timeout_s == 4
    worker.shutdown.assert_called_once_with()
    assert not runtime._replica_launch_lock.locked()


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


@pytest.mark.parametrize("pod_limit,expected", [(2000, 400), (800, 250)])
def test_cgroup_v1_checks_process_memory_controller_and_ancestors(tmp_path, pod_limit, expected):
    root = tmp_path / "memory"
    pod = root / "pod"
    child = pod / "ctr"
    child.mkdir(parents=True)
    proc = tmp_path / "cgroup"
    proc.write_text("5:cpu,cpuacct:/unrelated\n4:memory,devices:/pod/ctr\n", encoding="utf-8")
    for group, limit, usage, reclaimable in [
        (root, 10000, 2000, 0),
        (pod, pod_limit, 600, 50),
        (child, 1000, 700, 100),
    ]:
        (group / "memory.limit_in_bytes").write_text(str(limit), encoding="utf-8")
        (group / "memory.usage_in_bytes").write_text(str(usage), encoding="utf-8")
        (group / "memory.stat").write_text(f"total_inactive_file {reclaimable}\n", encoding="utf-8")
    assert guard._read_cgroup_v1_available_bytes(proc_cgroup=proc, cgroup_mem_root=root) == expected


def test_available_memory_uses_min_of_host_and_cgroup(monkeypatch):
    monkeypatch.setattr(guard, "_read_host_meminfo_available_bytes", lambda: 10_000)
    monkeypatch.setattr(guard, "_read_cgroup_v2_available_bytes", lambda: 2_500)
    monkeypatch.setattr(guard, "_read_cgroup_v1_available_bytes", lambda: None)
    assert guard._read_available_memory_bytes() == 2_500

    monkeypatch.setattr(guard, "_read_cgroup_v2_available_bytes", lambda: None)
    monkeypatch.setattr(guard, "_read_cgroup_v1_available_bytes", lambda: 15_000)
    assert guard._read_available_memory_bytes() == 10_000


def _dlo_config(*, dp=2, sp=1, **overrides):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=dp, sequence_parallel_size=sp),
        enable_distributed_layerwise_offload=True,
        **overrides,
    )


def _local_wan(model):
    # The stock Wan loader discovers its second expert directly on disk.
    (model / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "WanPipeline",
                "transformer": ["diffusers", "WanTransformer3DModel"],
                "transformer_2": [None, None],
            }
        )
    )
    first = _write_checkpoint(model / "transformer", 100)
    (first / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(["a", "b"], "model-00001.safetensors")})
    )
    (first / "stale.safetensors").write_bytes(b"x" * 500)
    _write_checkpoint(model / "transformer_2", 200)
    _write_checkpoint(model / "text_encoder", 30)
    _write_checkpoint(model / "vae", 10)
    _write_checkpoint(model / "old-checkpoints", 700)


def test_ordinary_load_counts_indexed_sources_in_full_per_worker(tmp_path, monkeypatch):
    _local_wan(tmp_path)
    config = _dlo_config(dlo_use_allgather=False)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "1")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "1")
    limit = 2**30 + 2 * 340
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: limit)
    with guard.host_memory_guard(tmp_path, 2, config=config) as budget:
        assert budget is None
    limit -= 1
    with pytest.raises(MemoryError, match="private copy"), guard.host_memory_guard(tmp_path, 2, config=config):
        pytest.fail("ordinary loading needs the full selected weights on each worker")


@pytest.mark.parametrize("dp,sp", [(2, 1), (1, 2)])
def test_guard_defers_only_known_dit_sources(tmp_path, monkeypatch, dp, sp):
    _local_wan(tmp_path)
    config = _dlo_config(dp=dp, sp=sp)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "1")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "1")
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 2**30 + 80)
    with guard.host_memory_guard(tmp_path, 2, config=config) as budget:
        assert budget is not None
        assert budget.checkpoint_bytes == 340
        assert budget.dit_bytes == {"transformer": 100, "transformer_2": 200}
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 2**30 + 79)
    with pytest.raises(MemoryError, match="private components"), guard.host_memory_guard(tmp_path, 2, config=config):
        pytest.fail("private encoder and VAE must fit before model construction")


@pytest.mark.parametrize("case", ["unknown", "foreign", "pt", "bin-index", "missing", "duplicate-index", "bad-index"])
def test_ambiguous_layout_keeps_conservative_admission(tmp_path, case):
    _local_wan(tmp_path)
    config = _dlo_config()
    folder = tmp_path / "transformer_2"
    if case == "unknown":
        (tmp_path / "model_index.json").write_text('{"_class_name": "Unknown"}')
    elif case == "foreign":
        config.model_class_name = "CustomPipeline"
    elif case == "pt":
        (folder / "model-00001.safetensors").rename(folder / "fallback.pt")
    elif case == "bin-index":
        (folder / "diffusion_pytorch_model.bin.index.json").write_text('{"weight_map": {"w": "indexed.bin"}}')
        (folder / "indexed.bin").write_bytes(b"x" * 800)
    elif case == "missing":
        (folder / "model.safetensors.index.json").write_text('{"weight_map": {"w": "missing.safetensors"}}')
    elif case == "duplicate-index":
        (tmp_path / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text("{}")
    else:
        (folder / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    assert guard._local_component_bytes(tmp_path, config) is None


@pytest.mark.parametrize(
    "options",
    [
        {"dp": 1},
        {"dlo_use_allgather": False},
        {"quantization_config": "fp8"},
        {"lora_path": "adapter"},
        {"host_weight_runtime_mode": "preferred"},
        {"custom_pipeline_args": {"unexpected": 1}},
        {"diffusion_load_format": "custom_pipeline"},
    ],
)
def test_unsupported_weight_modes_keep_prelaunch_budget(options):
    assert not guard._can_plan_dit_shards(_dlo_config(**options))


def _sharing_consumer(model, *, role="consumer"):
    import msgspec

    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.distributed.weight_sharing.runtime import CONFIG_KEY, DeviceBudget, SharingPlan, SharingRuntime

    plan = SharingPlan(
        0,
        1,
        ("GPU-a", "GPU-b"),
        (DeviceBudget(100, 10, 10, 10),) * 2,
        str(model.resolve()),
        "local-test",
        "hunyuan-image3-v1:bfloat16:tp2:ep0:moe=triton",
    )
    bootstrap = SharingRuntime(plan, Mock()).bootstrap(role, (b"a", b"b") if role == "consumer" else ())
    return OmniDiffusionConfig(
        model=str(model),
        model_class_name="HunyuanImage3ForCausalMM",
        additional_config={CONFIG_KEY: msgspec.to_builtins(bootstrap)},
        parallel_config=DiffusionParallelConfig(tensor_parallel_size=2),
    )


def test_shared_consumer_prices_only_private_checkpoint_entries(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    # The loader filters individual keys, even when the same shard contains
    # both shared and private tensors. Also count private keys absent from the index.
    shared = "model.layers.0.self_attn.q_proj.weight"
    save_file(
        {shared: torch.ones(200), "vae.weight": torch.ones(3), "model.private": torch.ones(2)},
        tmp_path / "active.safetensors",
    )
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {shared: "active.safetensors"}}))
    (tmp_path / "stale.safetensors").write_bytes(b"x" * 4096)
    config = _sharing_consumer(tmp_path)
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "1")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "1")
    limit = 2**30 + 2 * (3 + 2) * 4
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: limit)
    with guard.host_memory_guard(tmp_path, 2, config=config):
        pass
    limit -= 1
    with pytest.raises(MemoryError, match="shared backbone"), guard.host_memory_guard(tmp_path, 2, config=config):
        pytest.fail("private weights must fit before starting workers")

    # The ordinary root loader sees the active shard in full but never
    # selects the stale copy. It does not get the consumer discount.
    config.additional_config.clear()
    limit = 2**30 + 2 * (tmp_path / "active.safetensors").stat().st_size
    with guard.host_memory_guard(tmp_path, 2, config=config) as budget:
        assert budget is None
    limit -= 1
    with pytest.raises(MemoryError, match="private copy"), guard.host_memory_guard(tmp_path, 2, config=config):
        pytest.fail("ordinary loading must include the backbone")


@pytest.mark.parametrize(
    "case",
    ["flag-only", "provider", "other-model", "rank-count", "rank-source", "rank-payload", "pt", "invalid", "custom"],
)
def test_shared_discount_requires_filtered_consumer(tmp_path, monkeypatch, case):
    import torch
    from safetensors.torch import save_file

    from vllm_omni.distributed.weight_sharing.runtime import CONFIG_KEY

    config = _sharing_consumer(tmp_path, role="provider" if case == "provider" else "consumer")
    path = tmp_path / "model.safetensors"
    save_file({"model.embed_tokens.weight": torch.ones(200), "vae.weight": torch.ones(2)}, path)
    if case == "flag-only":
        config.additional_config.clear()
        config.weight_sharing = True
    elif case == "other-model":
        config.model_class_name = "WanPipeline"
    elif case == "rank-source":
        config.additional_config[CONFIG_KEY]["groups"][1]["model_id"] = str(tmp_path / "other")
    elif case == "rank-payload":
        config.additional_config[CONFIG_KEY]["groups"][1]["payload"] = None
    elif case == "pt":
        path.rename(tmp_path / "model.bin")
    elif case == "invalid":
        path.write_bytes(b"x" * 800)
    elif case == "custom":
        config.custom_pipeline_args = {"pipeline_class": "unknown"}
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "32")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "1.25")
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: 32 * 2**30 + 200)
    with (
        pytest.raises(MemoryError, match="private copy per worker"),
        guard.host_memory_guard(tmp_path, 3 if case == "rank-count" else 2, config=config),
    ):
        pytest.fail("no evidence of early filtering")
