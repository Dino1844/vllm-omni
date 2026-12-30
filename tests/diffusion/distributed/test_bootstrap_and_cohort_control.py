# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import os
import signal
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import janus
import pytest
import torch.distributed as dist
import torch.multiprocessing as mp
import zmq
import zmq.asyncio
from omegaconf import OmegaConf
from vllm.utils.network_utils import get_open_zmq_ipc_path
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.utils import EngineZmqAddresses

from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP
from tests.helpers.stage_metadata import make_stage_metadata
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
from vllm_omni.engine import stage_runtime
from vllm_omni.engine.cohort_controller import DiffusionCohortController
from vllm_omni.engine.diffusion_cohort import DiffusionCohort
from vllm_omni.engine.messages import AbortRequestMessage, CollectiveRPCRequestMessage, ShutdownRequestMessage
from vllm_omni.engine.orchestrator import Orchestrator
from vllm_omni.engine.stage_client import StagePoolLLMClient
from vllm_omni.engine.stage_init_utils import LogicalStageInitPlan, ReplicaInitPlan, compute_replica_layout
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


def _coupled_pool(runtime, clients, *, external=False):
    cohort = DiffusionCohort(0)
    cohort._peers.update(enumerate(clients))
    if not external:
        cohort._store = Mock()
    pool = StagePool(0, clients, prefer_idle_replica=True)
    controller = DiffusionCohortController([pool], {0: [cohort]})
    runtime._cohort_controller = controller
    return pool, controller


def _runtime(stage=None):
    return stage_runtime.StageRuntime(
        stage_configs=[] if stage is None else [stage],
        model="test-model",
        config_path=None,
        stage_init_timeout=5,
        async_chunk=False,
    )


def _legacy_stage(engine_args, devices=None, num_replicas=1):
    return OmegaConf.create(
        {
            "stage_id": 0,
            "stage_type": "diffusion",
            "final_output": True,
            "final_output_type": "image",
            "engine_args": engine_args,
            "runtime": {"devices": devices, "num_replicas": num_replicas},
        }
    )


def test_legacy_stage_rejects_removed_dp_mode():
    from vllm_omni.engine.stage_init_utils import independent_diffusion_dp_size

    stage = _legacy_stage({"parallel_config": {"diffusion_dp_mode": "in_engine"}})
    with pytest.raises(ValueError, match="diffusion_dp_mode"):
        independent_diffusion_dp_size(stage, 0, 1)


def _legacy_ep_stage(**options):
    return _legacy_stage(
        {
            "parallel_config": {"data_parallel_size": 2, "enable_expert_parallel": True},
            "diffusion_dp_mode": "cross_engine",
            "enforce_eager": True,
            "step_execution": False,
            **options,
        },
        "0,1",
    )


def test_legacy_flat_mode_preserves_parallel_config_and_resolves_missing_runtime(monkeypatch, tmp_path):
    monkeypatch.setenv(current_omni_platform.device_control_env_var, "5,7")
    stage = _legacy_ep_stage()
    stage.runtime = None
    runtime = _runtime(stage)
    monkeypatch.setattr(stage_runtime, "load_omni_transfer_config_for_model", lambda *a, **k: None)
    start = Mock(return_value={})
    monkeypatch.setattr(runtime, "_initialize_stage_replicas", start)
    monkeypatch.setattr(runtime, "_finalize_initialized_stages", Mock())
    runtime.initialize()
    (plan,) = start.call_args.args[0]
    specs = DiffusionCohort(0)._allocate(plan.replicas, time.monotonic() + 5)
    assert [spec.visible_device for spec in specs] == ["5", "7"]
    assert stage.runtime is None
    for replica in plan.replicas:
        config = stage_runtime.build_diffusion_config(
            str(tmp_path), replica.stage_cfg, replica.metadata, bootstrap_spec=replica.bootstrap_spec
        )
        assert config.parallel_config.diffusion_dp_mode == "cross_engine"


def test_legacy_none_dp_mode_keeps_wave():
    stage = _legacy_ep_stage(diffusion_dp_mode=None)
    stage.engine_args.parallel_config.diffusion_dp_mode = None
    (plan,) = _runtime(stage)._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))
    assert len(plan.replicas) == 1
    assert plan.replicas[0].bootstrap_spec is None


@pytest.mark.parametrize("typed", [False, True], ids=["legacy", "typed"])
@pytest.mark.parametrize("compact", [False, True], ids=["flag", "compact"])
def test_dlo_cohort_budgets_ordinary_load_on_start_and_recovery(monkeypatch, tmp_path, typed, compact):
    from vllm_omni.diffusion import startup_memory_guard as guard

    monkeypatch.setenv(current_omni_platform.device_control_env_var, "0,1")
    options = {
        "parallel_config": {"data_parallel_size": 2, "diffusion_dp_mode": "cross_engine"},
        "enforce_eager": True,
        "step_execution": False,
    }
    if compact:
        options["diffusion_offload_config"] = {
            "mode": "layer",
            "components": ["dit"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        }
    else:
        options["enable_distributed_layerwise_offload"] = True
    if typed:
        stage = StageConfigFactory.create_typed_default_diffusion("test-model", options).stage_configs[0]
    else:
        stage = _legacy_stage(options, "0,1")
    runtime = _runtime(stage)
    (plan,) = runtime._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))

    # One copy fits in 50 GiB. Two workers falling back to ordinary loading need 57 GiB.
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD", "1")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "1.25")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "32")
    monkeypatch.setattr(guard, "_checkpoint_bytes", lambda _: 10 * 2**30)
    monkeypatch.setattr(guard, "_read_available_memory_bytes", Mock(side_effect=[gib * 2**30 for gib in (50, 57, 50)]))
    start = Mock(return_value=[Mock(), Mock()])
    monkeypatch.setattr(DiffusionCohort, "start", start)

    with pytest.raises(MemoryError, match="estimated_required=57.0 GiB"):
        runtime._initialize_local_diffusion_cohort(plan.replicas, 5)
    start.assert_not_called()
    runtime._initialize_local_diffusion_cohort(plan.replicas, 5)
    (original,) = runtime._diffusion_cohorts[0]
    with pytest.raises(MemoryError, match="estimated_required=57.0 GiB"):
        runtime.recover_diffusion_cohort(0, original, 1)
    start.assert_called_once()


@pytest.mark.parametrize("key", ["quantization", "diffusion_quantization_config", "quantization_config"])
def test_legacy_ep_rejects_quantization_during_planning(key):
    stage = _legacy_ep_stage(**{key: "fp8"})
    stage.engine_args.parallel_config.diffusion_dp_mode = "cross_engine"
    with pytest.raises(ValueError, match="unquantized"):
        _runtime(stage)._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))


def test_legacy_ep_rejects_inline_diffusion():
    stage = _legacy_ep_stage(inline_diffusion=True)
    with pytest.raises(ValueError, match="inline_diffusion"):
        _runtime(stage)._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ({"omni_kv_config": {"enable_kv_async_prefetch": True}}, "cross-request KV prefetch"),
        ({"enable_moe_lora": True}, "LoRA"),
        ({"additional_config": {"diffusion_graph_warmup_profiles": []}}, "diffusion_graph_warmup_profiles"),
    ],
)
def test_plan_rejects_incompatible_typed_stage_before_allocating_replicas(option, message):
    stage = StageConfigFactory.create_typed_default_diffusion(
        "test-model",
        {
            "parallel_config": {
                "data_parallel_size": 2,
                "diffusion_dp_mode": "cross_engine",
                "enable_expert_parallel": True,
            },
            "enforce_eager": True,
            "step_execution": False,
            "max_num_seqs": 1,
            **option,
        },
    ).stage_configs[0]
    with pytest.raises(ValueError, match=message):
        _runtime(stage)._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))


@pytest.mark.parametrize("devices", ["0,1", None])
@pytest.mark.parametrize("typed", [False, True])
def test_default_dp_keeps_original_stage_topology(devices, typed):
    if typed:
        stage = StageConfigFactory.create_typed_default_diffusion(
            "test-model",
            {"parallel_config": {"data_parallel_size": 2}},
        ).stage_configs[0]
        stage.runtime_config.devices = devices
    else:
        stage = _legacy_stage({"parallel_config": {"data_parallel_size": 2}, "num_gpus": 2}, devices)
    runtime = _runtime(stage)
    counts, device_slices = compute_replica_layout([stage])
    (plan,) = runtime._build_logical_stage_init_plans(None, counts, device_slices)

    (replica,) = plan.replicas
    assert replica.bootstrap_spec is None
    config = replica.stage_cfg
    if typed:
        assert config.parallel_config.data_parallel_size == 2
    else:
        assert config.engine_args["parallel_config"]["data_parallel_size"] == config.engine_args["num_gpus"] == 2
    assert (stage.runtime_config if typed else stage.runtime).devices == devices


@pytest.mark.parametrize(
    ("parallel", "options"),
    [
        ({"ulysses_degree": 2}, {"enable_distributed_layerwise_offload": True}),
        ({"data_parallel_size": 2, "ulysses_degree": 2}, {"enable_distributed_layerwise_offload": True}),
        (
            {"data_parallel_size": 2, "ulysses_degree": 2},
            {"enable_distributed_layerwise_offload": True, "dlo_use_allgather": False},
        ),
        ({"data_parallel_size": 2, "enable_expert_parallel": True}, {}),
        ({"use_hsdp": True, "hsdp_data_parallel": True, "hsdp_shard_size": 2}, {}),
    ],
)
def test_cohort_disabled_keeps_original_dp_layout(parallel, options):
    config = DiffusionParallelConfig(**parallel)
    stage = _legacy_stage(
        {"parallel_config": parallel, **options},
        ",".join(map(str, range(config.world_size))),
    )
    (plan,) = _runtime(stage)._build_logical_stage_init_plans(None, [1], {})
    (replica,) = plan.replicas
    assert replica.bootstrap_spec is None
    assert replica.stage_cfg.engine_args["parallel_config"] == parallel


@pytest.mark.parametrize("devices", ["0,1,2,3", "0,1"])
def test_independent_cohorts_use_disjoint_devices_and_group_local_ranks(devices, monkeypatch):
    monkeypatch.setattr(current_omni_platform, "get_device_count", lambda: 4)
    parallel: dict[str, int | str] = {"data_parallel_size": 2}
    stage = _legacy_stage(
        {"parallel_config": parallel, "enable_distributed_layerwise_offload": True},
        devices,
        num_replicas=2,
    )
    assert compute_replica_layout([stage]) == ([2], {0: ["0,1", "2,3"]})
    del stage.engine_args["enable_distributed_layerwise_offload"]
    stage.engine_args.parallel_config.diffusion_dp_mode = "cross_engine"
    stage.engine_args["diffusion_offload_config"] = {
        "mode": "layer",
        "components": ["dit"],
        "layer_options": {"dit": {"weight_transfer": "allgather"}},
    }
    stage.engine_args.enforce_eager = True
    stage.engine_args.step_execution = False
    layout = compute_replica_layout([stage])
    (plan,) = _runtime(stage)._build_logical_stage_init_plans(None, *layout)
    assert [r.replica_id for r in plan.replicas] == [0, 1, 2, 3]
    specs = [r.bootstrap_spec for r in plan.replicas]
    assert [s.dp_rank for s in specs] == [0, 1, 0, 1]
    assert [s.dp_size for s in specs] == [2] * 4
    assert len({s.visible_device for s in specs}) == 4
    assert specs[0].store_prefix != specs[2].store_prefix


@pytest.mark.parametrize("devices", ["0,1", "0,1,2,3", None])
def test_flat_cross_engine_resolves_all_groups_against_the_captured_mask(devices):
    stage = _legacy_ep_stage()
    del stage.engine_args.parallel_config
    stage.engine_args.data_parallel_size = 2
    stage.engine_args.enable_expert_parallel = True
    stage.runtime.num_replicas = 2
    stage.runtime.devices = devices
    runtime = _runtime(stage)
    runtime._init_visible_devices_baseline = "5,7,3,1"
    (plan,) = runtime._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))
    assert [r.bootstrap_spec.visible_device for r in plan.replicas] == ["5", "7", "3", "1"]


@pytest.mark.parametrize(
    ("devices", "visible"),
    [
        ("0,1", "2,0"),
        ("0,1,2,3", "2,3"),
        ("0,1,00,2", None),
        ("0,1,2,3", "2,3,02,5"),
        ("0,1,2,3", "2,3,-1,5"),
        ("0,1,2,4", "5,7,3,1"),
        (None, "5,7,3"),
    ],
)
def test_cross_engine_rejects_invalid_stage_placement_before_launch(devices, visible):
    stage = _legacy_ep_stage()
    stage.runtime.num_replicas = 2
    stage.runtime.devices = devices
    runtime = _runtime(stage)
    runtime._init_visible_devices_baseline = visible
    with pytest.raises(ValueError, match="visible|distinct"):
        runtime._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))


def test_unmasked_cross_engine_checks_device_count_before_launch(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "device_type", "cuda")
    monkeypatch.setattr(current_omni_platform, "get_device_count", lambda: 2)
    stage = _legacy_ep_stage()
    stage.runtime.devices = "0,99"
    runtime = _runtime(stage)
    runtime._init_visible_devices_baseline = None
    with pytest.raises(ValueError, match="logical device 99"):
        runtime._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))


@pytest.mark.parametrize(("spec", "warmup"), [(None, True), (BOOTSTRAP, False)])
def test_bootstrap_defers_engine_warmup(monkeypatch, spec, warmup):
    engine = Mock()
    ctor = Mock(return_value=engine)
    monkeypatch.setattr(DiffusionEngine, "resolve_engine_class", lambda _: ctor)
    config = object()
    assert DiffusionEngine.make_engine(config, bootstrap_spec=spec) is engine
    assert engine.run_startup_warmup.call_count == int(warmup)
    assert ctor.call_args.kwargs.get("bootstrap_spec") == spec


@pytest.fixture
def cohort_plans():
    return [
        ReplicaInitPlan(
            replica_id=rank,
            num_replicas=2,
            launch_mode="local",
            stage_cfg=object(),
            metadata=make_stage_metadata(stage_id=0, stage_type="diffusion", replica_id=rank),
            stage_connector_spec={},
            omni_kv_connector=(None, None, None),
            bootstrap_spec=replace(BOOTSTRAP, dp_rank=rank, master_port=0, visible_device=str(rank + 5)),
        )
        for rank in range(2)
    ]


@pytest.mark.parametrize("device", ["5", "05", " 5 ", "6,7", "6,6", "cpu", "-1", None])
def test_cohort_rejects_overlapping_or_multiple_devices_before_rendezvous(cohort_plans, device, monkeypatch):
    monkeypatch.setattr(current_omni_platform, "device_type", "cuda")
    plan = cohort_plans[1]
    cohort_plans[1] = replace(plan, bootstrap_spec=replace(plan.bootstrap_spec, visible_device=device))
    with pytest.raises(ValueError, match="one distinct device"):
        DiffusionCohort(0)._allocate(cohort_plans, time.monotonic() + 5)


@pytest.mark.parametrize("platform", ["cuda", "cpu"])
def test_cpu_assignment_requires_cpu_platform(monkeypatch, platform):
    monkeypatch.setattr(current_omni_platform, "device_type", platform)
    stage = _legacy_ep_stage()
    stage.runtime.devices = "cpu"
    runtime = _runtime(stage)
    if platform == "cuda":
        with pytest.raises(ValueError, match="cpu"):
            runtime._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))
    else:
        (plan,) = runtime._build_logical_stage_init_plans(None, *compute_replica_layout([stage]))
        assert [p.bootstrap_spec.visible_device for p in plan.replicas] == [None, None]


@pytest.mark.parametrize("platform", ["cuda", "cpu"])
def test_cohort_allows_missing_devices_only_on_cpu(cohort_plans, monkeypatch, platform):
    monkeypatch.setattr(current_omni_platform, "device_type", platform)
    cpu_plans = [
        replace(
            plan,
            metadata=make_stage_metadata(
                stage_id=0, stage_type="diffusion", replica_id=plan.replica_id, runtime_cfg={"devices": "cpu"}
            ),
            bootstrap_spec=replace(plan.bootstrap_spec, visible_device=None),
        )
        for plan in cohort_plans
    ]
    cohort = DiffusionCohort(0)
    try:
        if platform == "cuda":
            with pytest.raises(ValueError, match="one distinct device"):
                cohort._allocate(cpu_plans, time.monotonic() + 5)
            assert cohort._store is None
            return
        specs = cohort._allocate(cpu_plans, time.monotonic() + 5)
        assert [spec.visible_device for spec in specs] == [None, None]
        assert specs[0].master_port > 0
        assert specs[0].master_port == specs[1].master_port
    finally:
        cohort.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_before_start", [True, False])
async def test_cancelled_cohort_shutdown_retains_unconfirmed_clients(cancel_before_start):
    runtime = _runtime()
    started = asyncio.Event()
    released = asyncio.Event()

    async def block():
        started.set()
        await released.wait()

    clients = [Mock(spec=StageDiffusionClient), Mock(spec=StageDiffusionClient)]
    first, second = clients
    second.shutdown_async.side_effect = block
    pool, controller = _coupled_pool(runtime, clients.copy())
    runtime.stage_pools = [pool]
    stop = controller.shutdown_async()
    if not cancel_before_start:
        await asyncio.wait_for(started.wait(), 2)
    stop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stop
    # Cancelling a waiter leaves retirement running. Simulate event-loop
    # teardown before handing unfinished exits to synchronous cleanup.
    retirement = controller._stage_records[0][0].task
    assert retirement is not None and not retirement.done()
    retirement.cancel()
    with pytest.raises(asyncio.CancelledError):
        await retirement
    assert pool.clients == [None, None]
    assert controller.cohorts_for_stage(0)[0]._store is not None
    runtime.shutdown()
    assert first.shutdown.call_count == int(cancel_before_start)
    second.shutdown.assert_called_once_with()
    assert controller.cohorts_for_stage(0)[0]._store is None and not controller.cohorts_for_stage(0)[0]._peers


def test_external_rendezvous_still_shuts_peers_down_concurrently():
    runtime = _runtime()
    peers = [Mock(spec=StageDiffusionClient) for _ in range(2)]
    barrier = threading.Barrier(2, timeout=2)
    for peer in peers:
        peer.shutdown.side_effect = barrier.wait
    pool, _ = _coupled_pool(runtime, peers, external=True)
    runtime.stage_pools = [pool]
    runtime.shutdown()
    assert not barrier.broken
    for peer in peers:
        peer.shutdown.assert_called_once_with()


@pytest.mark.parametrize("fail_warmup", [False, True])
def test_runtime_bootstrap_publishes_only_after_every_peer_is_ready(monkeypatch, fail_warmup, cohort_plans, tmp_path):
    from vllm_omni.diffusion import stage_diffusion_client, stage_diffusion_proc

    runtime = _runtime()
    events = []
    clients = [Mock(), Mock()]
    for plan in cohort_plans:
        plan.metadata.runtime_cfg = {"env": {"VLLM_RPC_BASE_PATH": str(tmp_path / str(plan.replica_id))}}

    class Manager:
        def __init__(self, *, omni_replica_id, bootstrap_spec, addresses: EngineZmqAddresses, **_):
            self.rank = omni_replica_id
            assert bootstrap_spec.master_port == 48888
            assert os.environ[current_omni_platform.device_control_env_var] == str(self.rank + 5)
            prefix = f"ipc://{tmp_path}/{self.rank}/"
            assert addresses.inputs[0].startswith(prefix) and addresses.outputs[0].startswith(prefix)
            self.addresses = addresses
            events.append(("spawn", self.rank))

        @staticmethod
        def wait_for_cohort_startup(managers, deadline, cancelled):
            assert events == [("allocate", 0), ("spawn", 0), ("spawn", 1)]
            assert [manager.rank for manager in managers] == [0, 1]
            assert 0 < deadline - time.monotonic() <= 5
            assert not cancelled.is_set()
            for manager in managers:
                if fail_warmup and manager.rank == 1:
                    raise RuntimeError("peer failed")
                events.append(("ready", manager.rank))

        def shutdown(self):
            assert runtime._diffusion_cohorts[0][0]._store.port == 48888
            events.append(("rollback", self.rank))

    def allocate_store(*args, **kwargs):
        events.append(("allocate", args[1]))
        return SimpleNamespace(port=48888)

    def attach(metadata, *_, **__):
        events.append(("attach", metadata.replica_id))
        assert ("ready", 0) in events and ("ready", 1) in events
        return clients[metadata.replica_id]

    monkeypatch.setattr(dist, "TCPStore", allocate_store)
    monkeypatch.setattr(current_omni_platform, "device_control_env_var", "CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(
        current_omni_platform,
        "set_device_control_env_var",
        lambda value: os.environ.__setitem__("CUDA_VISIBLE_DEVICES", value),
    )
    monkeypatch.setattr(
        current_omni_platform, "unset_device_control_env_var", lambda: os.environ.pop("CUDA_VISIBLE_DEVICES")
    )
    monkeypatch.setattr(runtime, "_prepare_diffusion_kv_connectors", Mock())
    monkeypatch.setattr(stage_runtime, "build_diffusion_config", Mock())
    monkeypatch.setattr(stage_diffusion_proc, "StageDiffusionProcManager", Manager)
    monkeypatch.setattr(stage_diffusion_client.StageDiffusionClient, "from_addresses", attach)
    stage_plans = [LogicalStageInitPlan(stage_idx=0, stage_id=0, replicas=cohort_plans)]
    if not fail_warmup:
        try:
            assert runtime._initialize_stage_replicas(stage_plans, 5) == {0: clients}
            assert events[-2:] == [("attach", 0), ("attach", 1)]
            assert runtime._diffusion_cohorts[0][0]._store.port == 48888
        finally:
            runtime._diffusion_cohorts[0][0].shutdown()
    else:
        with pytest.raises(RuntimeError, match="peer failed") as error:
            runtime._initialize_stage_replicas(stage_plans, 5)
        assert error.value._initialized_clients_by_stage == {0: [None, None]}
        assert {rank for phase, rank in events if phase == "rollback"} == {0, 1}
        assert not any(phase == "attach" for phase, _ in events)
        assert runtime._diffusion_cohorts[0][0]._store is None


def test_second_group_start_failure_rolls_back_first_group(monkeypatch, cohort_plans):
    runtime = _runtime()
    first, second = Mock(), Mock()
    first.start.return_value = [Mock(), Mock()]
    second.start.side_effect = RuntimeError("late group failed")
    monkeypatch.setattr(stage_runtime, "DiffusionCohort", Mock(side_effect=[first, second]))
    plans = cohort_plans + [replace(p, replica_id=p.replica_id + 2) for p in cohort_plans]
    with pytest.raises(RuntimeError, match="late group failed"):
        runtime._initialize_local_diffusion_cohort(plans, 5)
    assert not runtime.stage_pools
    assert first.start.call_args.args[0] == plans[:2]
    assert second.start.call_args.args[0] == plans[2:]
    assert 0 < second.start.call_args.args[-1] <= first.start.call_args.args[-1] <= 5
    first.shutdown.assert_called_once_with()
    second.shutdown.assert_called_once_with()


def test_cohort_startup_watches_ready_peer_until_other_peers_are_ready(monkeypatch):
    from vllm_omni.diffusion import stage_diffusion_proc

    with ExitStack() as stack:
        managers = []
        writers = []
        exits = []
        for rank in range(2):
            reader, writer = map(stack.enter_context, mp.Pipe(duplex=False))
            sentinel_reader, sentinel_writer = map(stack.enter_context, mp.Pipe(duplex=False))
            proc = SimpleNamespace(pid=rank + 10, exitcode=None, sentinel=sentinel_reader)
            managers.append(SimpleNamespace(_startup_pipe=reader, proc=proc))
            writers.append(writer)
            exits.append(sentinel_writer)
        writers[0].send("READY")
        wait = stage_diffusion_proc.multiprocessing.connection.wait

        def exit_ready_peer(handles, timeout):
            if managers[0]._startup_pipe is None:
                managers[0].proc.exitcode = 1
                exits[0].close()
            return wait(handles, timeout)

        monkeypatch.setattr(stage_diffusion_proc.multiprocessing.connection, "wait", exit_ready_peer)
        with pytest.raises(RuntimeError, match="Diffusion subprocess 10 exited during startup"):
            stage_diffusion_proc.StageDiffusionProcManager.wait_for_cohort_startup(
                managers, time.monotonic() + 2, threading.Event()
            )
        assert managers[0]._startup_pipe is None


@pytest.mark.asyncio
async def test_ordinary_sleep_stops_at_first_failed_replica():
    first = AsyncMock(side_effect=RuntimeError("sleep failed"))
    second = AsyncMock()
    pool = StagePool(0, [Mock(spec=StagePoolLLMClient, stage_type="llm", sleep_async=rpc) for rpc in (first, second)])
    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = [pool]
    orchestrator._stage_input_processors = {}
    msg = CollectiveRPCRequestMessage(rpc_id="sleep", method="sleep", args=(1, "abort"), kwargs={}, stage_ids=None)
    with pytest.raises(RuntimeError, match="sleep failed"):
        await orchestrator._handle_collective_rpc(msg)
    first.assert_awaited_once_with(1, "abort")
    second.assert_not_awaited()


@pytest.mark.parametrize("bootstrap", [None, BOOTSTRAP], ids=["wave", "cross_engine"])
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signal_exit_seen_by_poll_before_monitor(bootstrap, signum):
    client = StageDiffusionClient.from_addresses(
        make_stage_metadata(stage_id=0, stage_type="diffusion"), get_open_zmq_ipc_path(), get_open_zmq_ipc_path()
    )
    manager = Mock(bootstrap_spec=bootstrap)
    manager.proc.is_alive.return_value = False
    manager.proc.exitcode = 128 + signum
    client._proc_manager = manager
    try:
        if bootstrap is None:
            assert client.get_diffusion_output_nowait() is None
        else:
            with pytest.raises(EngineDeadError):
                client.get_diffusion_output_nowait()
    finally:
        client.shutdown()
    assert client.get_diffusion_output_nowait() is None


@pytest.mark.asyncio
async def test_coupled_shutdown_reaches_all_peers_together():
    barrier = threading.Barrier(2)
    closed = []

    async def shutdown():
        closed.append(await asyncio.to_thread(barrier.wait, timeout=2))

    pool, controller = _coupled_pool(
        _runtime(), [Mock(spec=StageDiffusionClient, stage_type="diffusion", shutdown_async=shutdown) for _ in range(2)]
    )
    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = [pool]
    orchestrator._cohorts = controller
    orchestrator._stages_shutdown = False
    await asyncio.wait_for(orchestrator._shutdown_stages(), timeout=4)
    await controller.shutdown_async()
    assert sorted(closed) == [0, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["rpc", "load", "backpressure"])
async def test_peer_failure_stops_pending_io_on_the_socket_owner(monkeypatch, operation):
    client = StageDiffusionClient.from_addresses(
        make_stage_metadata(stage_id=0, stage_type="diffusion"), get_open_zmq_ipc_path(), get_open_zmq_ipc_path()
    )
    runtime = _runtime()
    pool, controller = _coupled_pool(runtime, [client])
    owner = threading.get_ident()
    closed, joined = [], []
    close = client._response_socket.close

    def record_close(**kwargs):
        closed.append(threading.get_ident())
        close(**kwargs)

    def stop(timeout):
        joined.append(threading.get_ident())
        return True

    monkeypatch.setattr(client._response_socket, "close", record_close)
    client._proc_manager = SimpleNamespace(
        proc=SimpleNamespace(is_alive=lambda: True),
        bootstrap_spec=BOOTSTRAP,
        distributed_executor_backend="mp",
        shutdown=stop,
        wait_for_shutdown=stop,
    )
    with zmq.asyncio.Context() as ctx, ctx.socket(zmq.PULL) as peer:
        if operation != "backpressure":
            peer.connect(client.request_address)
            assert client._request_socket.poll(2000, zmq.POLLOUT)
        call = (
            client.get_dit_load_async(timeout_s=2)
            if operation == "load"
            else client.collective_rpc_async("check_health")
        )
        pending = asyncio.create_task(call)
        try:
            if operation == "backpressure":
                await asyncio.sleep(0)
            else:
                await asyncio.wait_for(peer.recv(), timeout=2)
            assert not pending.done()
            await asyncio.wait_for(controller.shutdown_async("other peer failed"), timeout=3)
            if operation == "load":
                assert await pending is None
            else:
                with pytest.raises(EngineDeadError):
                    await asyncio.wait_for(pending, timeout=1)
            assert closed == [owner]
            assert len(joined) == 1 and joined[0] != owner
            assert not client._pending_rpcs
            assert client._zmq_ctx.closed
            assert not controller.cohorts_for_stage(0)[0]._peers
            assert controller.cohorts_for_stage(0)[0]._store is None
        finally:
            await controller.shutdown_async()
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_stage_rpc_transport_backpressure_respects_deadline():
    client = object.__new__(StageDiffusionClient)
    client._engine_dead = False
    client._encoder = Mock()
    client._proc_manager = None
    client._pending_rpcs = {}
    client._request_socket = Mock()
    client._request_socket.send.side_effect = zmq.Again

    with pytest.raises(TimeoutError, match="timed out waiting to send"):
        await asyncio.wait_for(client.collective_rpc_async("check_health", timeout=0.02), timeout=1)
    assert client._request_socket.send.call_count >= 1
    client._request_socket.poll.assert_not_called()
    assert not client._pending_rpcs


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_ids", [[0], [0, 1], None])
async def test_request_handler_processes_abort_during_independent_diagnostic_rpc(monkeypatch, stage_ids):
    requests, outputs, rpcs = janus.Queue(), janus.Queue(), janus.Queue()
    rpc_started = asyncio.Event()
    abort_received = asyncio.Event()

    async def rpc(*, method, timeout, args, kwargs):
        assert method == "check_health"
        rpc_started.set()
        await abort_received.wait()
        return True

    client = Mock(spec=StageDiffusionClient, stage_type="diffusion", collective_rpc_async=rpc)
    pool, controller = _coupled_pool(_runtime(), [client])
    sibling = Mock(spec=StagePoolLLMClient, stage_type="llm", collective_rpc_async=AsyncMock(return_value=True))
    orchestrator = Orchestrator(
        requests.async_q,
        outputs.async_q,
        rpcs.async_q,
        [pool, StagePool(1, [sibling])],
        stage_metadata=[
            make_stage_metadata(stage_id=0, stage_type="diffusion"),
            make_stage_metadata(stage_id=1, stage_type="llm"),
        ],
        cohort_controller=controller,
    )

    async def abort(_):
        abort_received.set()

    monkeypatch.setattr(orchestrator, "_handle_abort", abort)
    handler = asyncio.create_task(orchestrator._request_handler())
    try:
        await requests.async_q.put(
            CollectiveRPCRequestMessage(
                rpc_id="health", method="check_health", timeout=2, args=(), kwargs={}, stage_ids=stage_ids
            )
        )
        await asyncio.wait_for(rpc_started.wait(), timeout=1)
        await requests.async_q.put(AbortRequestMessage(request_ids=["running"]))
        result = await asyncio.wait_for(rpcs.async_q.get(), timeout=1)
        assert result.results == ([True] if stage_ids == [0] else [True, True])
        await requests.async_q.put(ShutdownRequestMessage())
        await handler
    finally:
        handler.cancel()
        await asyncio.gather(handler, return_exceptions=True)
        for queue in (requests, outputs, rpcs):
            await queue.aclose()
