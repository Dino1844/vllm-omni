# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Independent request admission through the real scheduler and engine loop."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from dataclasses import replace
from unittest.mock import Mock

import pytest
import pytest_asyncio

from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP, make_mp_executor
from vllm_omni.diffusion.data import (
    DiffusionOutput,
    DiffusionParallelConfig,
    OmniDiffusionConfig,
    validate_independent_requests,
)
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched import RequestScheduler
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _config(**changes):
    defaults = dict(
        parallel_config=DiffusionParallelConfig(
            data_parallel_size=2, diffusion_dp_mode="cross_engine", enable_expert_parallel=True
        ),
        max_num_seqs=1,
        request_batch_max_wait_ms=60000,
        distributed_executor_backend="mp",
        step_execution=False,
        enforce_eager=True,
    )
    return OmniDiffusionConfig(**(defaults | changes))


def _submit(engine, name, steps):
    request = OmniDiffusionRequest(
        prompt=f"image {name}",
        request_id=name,
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=steps, height=steps * 128),
    )
    engine._add_prepared_request(request)
    return engine.get_output_stream(name)


async def _final(stream):
    async def collect():
        (result,) = [out async for out in stream]
        return result

    return await asyncio.wait_for(collect(), timeout=3)


class _Executor:
    is_dead = False

    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.calls: asyncio.Queue[tuple[str, Future]] = asyncio.Queue()
        self.collective_rpc = Mock(return_value=["healthy"])
        self.drop_output = Mock()
        self.shutdown = Mock()

    def execute_batch(self, scheduled):
        (name,) = scheduled.scheduled_request_ids
        assert len(scheduled.scheduled_new_reqs) == 1
        future: Future[RunnerOutput] = Future()
        self.loop.call_soon_threadsafe(self.calls.put_nowait, (name, future))
        return BatchRunnerOutput.from_list([future.result(timeout=5)])

    async def dispatched(self, expected_name):
        name, future = await asyncio.wait_for(self.calls.get(), 3)
        assert name == expected_name
        return future


@pytest_asyncio.fixture
async def engine():
    e = object.__new__(DiffusionEngine)
    e.od_config = _config()
    e.execution_mode = DiffusionExecutionMode.REQUEST_BATCH
    e.bootstrap_spec = BOOTSTRAP
    e.step_execution = False
    e.executor = _Executor()
    e.scheduler = RequestScheduler()
    e.scheduler.initialize(e.od_config)
    e._init_runtime_state()
    e._init_execute_fn()
    try:
        await e._check_and_start_background_loop()
        yield e
    finally:
        e.close()


@pytest.mark.asyncio
async def test_cross_engine_uses_serial_admission_even_with_a_long_batch_wait(engine):
    ex = engine.executor
    long = _submit(engine, "long", 14)
    slow = await ex.dispatched("long")
    short = _submit(engine, "short", 3)
    assert engine.scheduler.num_running_requests() == engine.scheduler.max_num_running_reqs == 1
    assert not engine.dp_concurrent and ex.calls.empty()
    slow.set_result(RunnerOutput("long", finished=True, result=DiffusionOutput(output="long")))
    fast = await ex.dispatched("short")
    fast.set_result(RunnerOutput("short", finished=True, result=DiffusionOutput(output="short")))
    assert (await _final(short)).output == "short"
    assert (await _final(long)).output == "long"
    assert not engine.scheduler.has_requests()


@pytest.mark.asyncio
async def test_abort_discards_late_output_and_allows_id_reuse(engine):
    ex = engine.executor
    running = _submit(engine, "active", 14)
    active = await ex.dispatched("active")
    queued = _submit(engine, "queued", 4)
    engine.abort(["queued", "active"])
    assert ex.calls.empty()
    active.set_result(RunnerOutput("active", finished=True, async_output_id="late"))
    assert (await _final(running)).aborted
    assert (await _final(queued)).aborted
    ex.drop_output.assert_called_once_with("late")
    engine.abort("active")
    retry = _submit(engine, "active", 2)
    following = await ex.dispatched("active")
    following.set_result(RunnerOutput("active", finished=True, result=DiffusionOutput(output="ok")))
    assert (await _final(retry)).output == "ok"


@pytest.mark.asyncio
async def test_health_check_during_generation(engine):
    ex = engine.executor
    long = _submit(engine, "long", 14)
    slow = await ex.dispatched("long")
    try:
        with pytest.raises(TimeoutError):
            engine.collective_rpc("check_health", timeout=0)
        ex.collective_rpc.assert_not_called()
        assert await asyncio.to_thread(engine.collective_rpc, "check_health", timeout=1) == ["healthy"]
        assert await engine.async_collective_rpc("check_health", timeout=1) == ["healthy"]
        assert not slow.done()
    finally:
        slow.set_result(RunnerOutput("long", finished=True, result=DiffusionOutput(output="long")))
    assert (await _final(long)).output == "long"
    assert ex.collective_rpc.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("lock_wait", [0.0, 0.5, 1.0])
async def test_health_check_deadline_includes_lock_and_probe(started, lock_wait, mocker):
    engine = object.__new__(DiffusionEngine)
    executor = make_mp_executor(bootstrap_spec=BOOTSTRAP)
    engine.executor = executor
    engine.bootstrap_spec = BOOTSTRAP
    engine._loop_started = started
    engine._closed = False
    engine._cv = mocker.MagicMock()
    worker = Mock()
    executor._processes = [worker]

    clock = mocker.patch("vllm_omni.diffusion.diffusion_engine.time")
    mocker.patch("vllm_omni.diffusion.executor.multiproc_executor.time", clock)
    clock.monotonic.return_value = 0.0

    def acquire():
        clock.monotonic.return_value = lock_wait

    def is_alive():
        clock.monotonic.return_value = 1.0
        return True

    engine._cv.__enter__.side_effect = acquire
    worker.is_alive.side_effect = is_alive
    with pytest.raises(TimeoutError, match="check_health"):
        engine.collective_rpc("check_health", timeout=1)
    assert worker.is_alive.call_count == int(lock_wait < 1)

    engine._cv.__enter__.side_effect = None
    assert engine.collective_rpc("check_health", timeout=1) == [None]
    assert await engine.async_collective_rpc("check_health", unique_reply_rank=0) is None
    assert engine._loop_started == started
    executor._broadcast_mq.enqueue.assert_not_called()


def test_unsupported_placement_is_rejected_before_worker_launch():
    with pytest.raises(ValueError, match="diffusion_dp_mode"):
        DiffusionParallelConfig(data_parallel_size=2, diffusion_dp_mode="in_engine")
    with pytest.raises(ValueError, match="BootstrapSpec"):
        DiffusionEngine(_config())
    with pytest.raises(ValueError, match="cross_engine"):
        DiffusionEngine(
            _config(parallel_config=DiffusionParallelConfig(data_parallel_size=2)),
            bootstrap_spec=BOOTSTRAP,
        )


def _dlo_config(**changes):
    return _config(
        parallel_config=DiffusionParallelConfig(data_parallel_size=2, diffusion_dp_mode="cross_engine"),
        enable_distributed_layerwise_offload=True,
        **changes,
    )


@pytest.fixture
def executor_boundary(mocker):
    # Avoid downloading processor assets or starting a worker.
    mocker.patch.object(DiffusionEngine, "_init_process_hooks")
    return mocker.patch.object(DiffusionEngine, "_init_executor", side_effect=RuntimeError("reached executor"))


@pytest.mark.parametrize(
    ("stage_role", "model_stage"),
    [("encode", "dit"), ("decode", None), (None, "text_encode"), (None, "vae_decode")],
)
def test_independent_stage_must_load_the_shared_root(stage_role, model_stage):
    with pytest.raises(ValueError, match="load.*DiT"):
        validate_independent_requests(_dlo_config(stage_role=stage_role, model_stage=model_stage))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"model_class_name": "HunyuanImage3ForCausalMM"}, "HunyuanImage3Pipeline.*independent dlo"),
        ({"model_class_name": "WanPipeline", "cache_backend": "step_cache"}, "step_cache.*Wan22Pipeline"),
        ({"model_class_name": "QwenImagePipeline", "cache_backend": "step_cache"}, "step_cache.*QwenImagePipeline"),
    ],
)
def test_reject_incompatible_pipeline_before_executor(options, message, executor_boundary):
    with pytest.raises(ValueError, match=message):
        DiffusionEngine(_dlo_config(**options), bootstrap_spec=BOOTSTRAP)
    executor_boundary.assert_not_called()


@pytest.mark.parametrize("custom_args", [None, {}, {"components_path": "unused"}])
def test_diffusers_options_do_not_opt_into_native_dp(custom_args, executor_boundary):
    config = _dlo_config(
        model_class_name="WanPipeline", diffusion_load_format="diffusers", custom_pipeline_args=custom_args
    )
    with pytest.raises(ValueError, match="DiffusersAdapterPipeline"):
        DiffusionEngine(config, bootstrap_spec=BOOTSTRAP)
    executor_boundary.assert_not_called()


def test_custom_pipeline_must_opt_in_even_when_native_class_supports_backend(executor_boundary):
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

    class Derived(Wan22Pipeline):
        pass

    config = _dlo_config(model_class_name="WanPipeline", custom_pipeline_args={"pipeline_class": Derived})
    with pytest.raises(ValueError, match="Derived.*independent dlo"):
        DiffusionEngine(config, bootstrap_spec=BOOTSTRAP)
    executor_boundary.assert_not_called()


def test_independent_preflight_uses_the_same_stepcache_registration_as_enable(executor_boundary, monkeypatch):
    from vllm_omni.diffusion.cache.stepcache import CUSTOM_STEPCACHE_ENABLERS, StepCacheBackend

    class Custom:
        independent_dp_backends = frozenset({"dlo"})

    config = _dlo_config(custom_pipeline_args={"pipeline_class": Custom}, cache_backend="step_cache")
    enabler = Mock()
    monkeypatch.setitem(CUSTOM_STEPCACHE_ENABLERS, Custom.__name__, enabler)
    with pytest.raises(RuntimeError, match="reached executor"):
        DiffusionEngine(config, bootstrap_spec=BOOTSTRAP)
    enabler.assert_not_called()
    pipe = Custom()
    StepCacheBackend(config.cache_config).enable(pipe)
    enabler.assert_called_once_with(pipe, config.cache_config)


@pytest.mark.parametrize(
    "options",
    [
        {"model_class_name": "WanDMDPipeline", "stage_role": "denoise", "model_stage": "text_encode"},
        {"model_class_name": "UnresolvedAtEngineStartup"},
        {
            "model_class_name": "HunyuanImage3ForCausalMM",
            "diffusion_load_format": "diffusers",
            "custom_pipeline_args": {
                "pipeline_class": "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image.QwenImagePipeline"
            },
        },
    ],
)
def test_independent_preflight_respects_class_resolution_and_defers_unknown_classes(options, executor_boundary):
    with pytest.raises(RuntimeError, match="reached executor"):
        DiffusionEngine(_dlo_config(**options), bootstrap_spec=BOOTSTRAP)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step_execution", True),
        ("max_num_seqs", 2),
        ("streaming_output", True),
        ("enforce_eager", False),
        ("distributed_executor_backend", "ray"),
        ("distributed_executor_backend", "uni"),
        ("diffusion_kv_mode", DiffusionKVCacheMode.PAGED_SCHEDULER),
    ],
)
def test_reject_incompatible_modes(field, value):
    config = _config()
    setattr(config, field, value)
    with pytest.raises(ValueError):
        validate_independent_requests(config)


@pytest.mark.parametrize(
    "axis",
    ["use_hsdp", "tensor_parallel_size", "text_encoder_tp_size", "vae_patch_parallel_size"],
)
def test_reject_unimplemented_parallel_axes(axis):
    config = _config()
    setattr(config.parallel_config, axis, 2 if axis.endswith("_size") else True)
    with pytest.raises(ValueError):
        validate_independent_requests(config)


@pytest.mark.parametrize("components", [["text_encoder"], ["dit", "text_encoder"]])
def test_cross_engine_rejects_encoder_collectives_before_launch(components):
    config = _config(
        parallel_config=DiffusionParallelConfig(diffusion_dp_mode="cross_engine", data_parallel_size=2),
        diffusion_offload_config={
            "mode": "layer",
            "components": components,
            "layer_options": {name: {"weight_transfer": "allgather"} for name in components},
        },
    )
    with pytest.raises(ValueError, match="rank-local text_encoder"):
        validate_independent_requests(config)


@pytest.mark.parametrize("backend", ["dlo", "hsdp", "ep"])
def test_all_shared_backends_use_the_standard_mp_executor(backend, monkeypatch):
    from vllm_omni.diffusion.data import shared_dp_backend, uses_rank_local_dp_concurrency
    from vllm_omni.diffusion.offloader.base import OffloadConfig

    hsdp = backend == "hsdp"
    parallel = DiffusionParallelConfig(
        diffusion_dp_mode="cross_engine",
        data_parallel_size=2,
        enable_expert_parallel=backend == "ep",
        use_hsdp=hsdp,
        hsdp_data_parallel=hsdp,
        hsdp_shard_size=2 if hsdp else -1,
    )
    cfg = _config(
        parallel_config=parallel,
        num_gpus=parallel.world_size,
        distributed_executor_backend=None,
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit", "text_encoder"] if backend == "dlo" else ["text_encoder"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}} if backend == "dlo" else {},
        },
        dlo_chunk_size_mb=64,
    )
    validate_independent_requests(cfg)
    assert shared_dp_backend(cfg) == backend and not uses_rank_local_dp_concurrency(cfg)
    assert OffloadConfig.from_od_config(cfg).independent_requests is (backend == "dlo")
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_executor", lambda self: None)
    engine = object.__new__(DiffusionEngine)
    engine.bootstrap_spec = replace(BOOTSTRAP, dp_rank=1)
    engine._init_executor(cfg)
    assert isinstance(engine.executor, MultiprocDiffusionExecutor)
    assert engine.executor.local_world_size == 1 and cfg.num_gpus == 2


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"enable_distributed_layerwise_offload": True}, "one shared backend"),
        ({"enable_layerwise_offload": True}, "DiT weights"),
        ({"lora_path": "adapter"}, "LoRA"),
        ({"enable_moe_lora": True}, "LoRA"),
        ({"weight_backend": "unified"}, "weight_backend"),
        ({"quantization_config": "fp8"}, "unquantized"),
    ],
)
def test_ep_rejects_conflicting_weight_owners(options, message):
    cfg = _config(**options)
    with pytest.raises(ValueError, match=message):
        validate_independent_requests(cfg)


def test_bootstrap_width_must_match_config():
    from vllm_omni.diffusion.data import validate_cohort_capabilities

    with pytest.raises(ValueError, match="differs from data_parallel_size"):
        validate_cohort_capabilities(_config(), replace(BOOTSTRAP, dp_size=4))
