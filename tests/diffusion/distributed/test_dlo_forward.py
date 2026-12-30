# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise real and assisting DLO forwards over Gloo and NCCL."""

from __future__ import annotations

import copy
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from threading import Event
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP, run_ranks
from tests.diffusion.offloader.dlo_helpers import (
    RequestOnlyDLOPipeline,
    TinyTransformer,
    dlo_config,
)
from tests.diffusion.offloader.helpers import patch_offload_runtime
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import get_open_port
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_model_parallel,
    get_world_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.forward_context import denoise_loop, set_forward_context
from vllm_omni.diffusion.offloader.base import OffloadConfig
from vllm_omni.diffusion.offloader.config import (
    DIT_COMPONENT,
    TEXT_ENCODER_COMPONENT,
    DLOTransfer,
    OffloadStrategy,
)
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import (
    DistributedLayerwiseOffloadBackend,
)
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


class _TinyWanTransformer(TinyTransformer):
    dtype = torch.float32

    def forward(self, hidden_states, **kwargs):
        return (super().forward(hidden_states),)


def _dual_wan_pipeline():
    from tests.diffusion.models.wan2_2.test_wan22_pipeline_diffuse import _make_pipeline
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import build_wan_scheduler

    pipeline = _make_pipeline()
    pipeline.od_config = dlo_config()
    pipeline.od_config.model_class_name = "WanPipeline"
    pipeline.od_config.flow_shift = pipeline._flow_shift = 12.0
    pipeline.scheduler = build_wan_scheduler("unipc", pipeline._flow_shift)
    pipeline.transformer = _TinyWanTransformer()
    pipeline.transformer_2 = _TinyWanTransformer()
    return pipeline


def _warmup_wan(worker):
    # Run the production engine, worker, runner and pipeline paths in this
    # rank's process. Only the executor's local IPC hop is bypassed.
    def rpc(method, *, args, kwargs, timeout):
        return getattr(worker, method)(*args, **kwargs)

    engine = object.__new__(DiffusionEngine)
    engine.od_config = worker.od_config
    engine.bootstrap_spec = worker.bootstrap_spec
    engine._init_process_hooks(engine.od_config)
    engine.executor = Mock(collective_rpc=rpc)
    engine.close = Mock()
    engine.run_startup_warmup()


def _start_worker(pipeline, backend, device) -> tuple[DiffusionWorker, Mock]:
    forwards = Mock(wraps=backend.dit_forward)
    backend.dit_forward = forwards
    runner = DiffusionModelRunner(None, getattr(pipeline, "od_config", None) or dlo_config(), device)
    runner.pipeline = pipeline
    runner.offload_backend = backend
    worker = object.__new__(DiffusionWorker)
    worker.od_config = runner.od_config
    worker.model_runner = runner
    worker.lora_manager = None
    worker.device = device
    worker.bootstrap_spec = replace(BOOTSTRAP, generation=0, dp_rank=torch.distributed.get_rank())
    worker._start_dp()
    return worker, forwards


@contextmanager
def _check_warmup_on_all_ranks(worker: DiffusionWorker) -> Iterator[None]:
    # A peer's first request can immediately add an assist to our live counters.
    # Exchange failures too, so no peer waits at a barrier after a local assertion.
    failure = None
    try:
        yield
    except (Exception, pytest.fail.Exception):
        failure = traceback.format_exc()
        # A peer can still be waiting for our warmup vote.
        worker._stop_dp()

    group = get_world_group().cpu_group
    failures: list[str | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(failures, failure, group=group)
    errors = [f"Warmup check failed on rank {rank}\n{error}" for rank, error in enumerate(failures) if error]
    if errors:
        raise AssertionError("\n".join(errors))


def _assert_request_boundary(worker: DiffusionWorker, forwards: Mock, *, warmup_calls: int = 2) -> None:
    worker.wait_for_shutdown(timeout_s=20)
    group = get_world_group().cpu_group
    boundaries = [None] * dist.get_world_size(group)
    dist.all_gather_object(boundaries, forwards.call_count, group=group)
    assert all(other == forwards.call_count for other in boundaries)
    assert worker._dp.fault is None
    assert worker._dp._assisted and worker._dp._real
    metrics = worker._dp.metrics
    assert sum(m.real_steps + m.assist_steps for m in metrics) == forwards.call_count - warmup_calls
    for m in metrics:
        assert m.vote_wait_s > 0
        assert (m.assist_s > 0) == (m.assist_steps > 0)


def _cpu_gloo_worker(rank: int, world_size: int, port: int, mode: str) -> None:
    backend: DistributedLayerwiseOffloadBackend | None = None
    worker: DiffusionWorker | None = None
    patch = pytest.MonkeyPatch()
    try:
        patch_offload_runtime(patch, current_omni_platform, synchronize=True)
        patch.setattr(current_omni_platform, "get_torch_device", lambda ordinal=None: torch.device("cpu"))
        patch.setattr(current_omni_platform, "get_device_count", lambda: world_size)
        patch.setattr(current_omni_platform, "set_device", lambda device: None)
        store = dist.TCPStore("127.0.0.1", port, world_size, is_master=(rank == 0), timeout=timedelta(seconds=30))
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            local_rank=0,
            backend="gloo",
            store=dist.PrefixStore("dlo_pg", store),
        )
        initialize_model_parallel(
            data_parallel_size=world_size,
            backend="gloo",
        )
        torch.manual_seed(1234)
        with_text_embedder = mode == "concurrent_local_encoder_and_nested"
        with_encoder = with_text_embedder
        num_blocks = 3 if mode == "concurrent_local_encoder_and_nested" else 4
        if mode == "opposite_roots":
            pipeline = _dual_wan_pipeline()
        else:
            pipeline = RequestOnlyDLOPipeline(
                dim=8,
                num_blocks=num_blocks,
                with_text_embedder=with_text_embedder,
                with_encoder=with_encoder,
            )
        golden = copy.deepcopy(pipeline)

        transfers = {
            DIT_COMPONENT: DLOTransfer.ALLGATHER,
            TEXT_ENCODER_COMPONENT: DLOTransfer.RANK_LOCAL,
        }
        components = frozenset({DIT_COMPONENT, TEXT_ENCODER_COMPONENT}) if with_encoder else frozenset({DIT_COMPONENT})
        cfg = OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=False,
            dp_size=world_size,
            dlo_use_allgather=True,
            chunk_size_bytes=64,
            components=components,
            dlo_transfers=transfers,
            independent_requests=True,
        )
        backend = DistributedLayerwiseOffloadBackend(cfg, torch.device("cpu"))
        backend.enable(pipeline)
        count = Mock(return_value=None)
        pipeline.transformer.register_forward_hook(count)
        worker, forwards = _start_worker(pipeline, backend, torch.device("cpu"))

        if mode == "warmup_failure":
            # The leader fails before the first vote while its peer waits for work.
            with pytest.raises(AssertionError, match="leader warmup failed") as error:
                with _check_warmup_on_all_ranks(worker):
                    worker._dp.warmup(lambda: pytest.fail("leader warmup failed"), timeout_s=20.0)
            assert "Peer aborted the DP rendezvous" in str(error.value)
            return

        warmup_prompt = torch.full((1, 8), 0.25 + 0.1 * rank)
        warmup_latent = torch.full((1, 8), 0.5 - 0.1 * rank)

        if mode == "opposite_roots":
            with _check_warmup_on_all_ranks(worker):
                _warmup_wan(worker)
                assert worker._dp._real == worker._dp._assisted == {1, 2}
                assert forwards.call_count == 6  # Three native UniPC steps in each role.
            with torch.no_grad(), worker._dp.request():
                for i in range(8):
                    name = "transformer" if (rank + i) % 2 == 0 else "transformer_2"
                    actual = getattr(pipeline, name)(warmup_latent)
                    expected = getattr(golden, name)(warmup_latent)
                    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
            _assert_request_boundary(worker, forwards, warmup_calls=6)
            assert [m.real_steps for m in worker._dp.metrics] == [4, 4]
            return

        def _warmup_real() -> None:
            with torch.no_grad(), worker._dp.request():
                pipeline.run_request(warmup_prompt, warmup_latent, num_steps=1)

        with _check_warmup_on_all_ranks(worker):
            worker._dp.warmup(_warmup_real, timeout_s=20.0)
            assert forwards.call_count == 2 and worker._dp._real and worker._dp._assisted
            (metrics,) = worker._dp.metrics
            assert metrics.real_steps == metrics.assist_steps == 0
            worker._dp.warmup(lambda: pytest.fail("Repeated warmup"), 1)
            assert forwards.call_count == 2

        @torch.no_grad()
        def compare(prompt, latent, steps, delay=0.0):
            p = torch.linspace(*prompt, 8).unsqueeze(0)
            z = torch.linspace(*latent, 8).unsqueeze(0)
            with worker._dp.request():
                result = pipeline.run_request(p, z, num_steps=steps, encode_delay_s=delay)
            expected = golden.run_request(p, z, num_steps=steps)
            torch.testing.assert_close(result, expected, atol=1e-6, rtol=0)

        if mode == "alternating_cache":
            # Exercise asymmetric calls at the DP layer, independent of a
            # pipeline's support for installing a cache backend.
            from vllm_omni.diffusion.cache.stepcache import StepCacheConfig, StepCacheState

            config = StepCacheConfig(sim_thresholds=(-1.0,), skip_countdowns=(rank + 1,))

            def cached_steps(root, *, synchronize):
                cache = StepCacheState(config)
                history: list[tuple[torch.Tensor, ...]] = []
                latent = warmup_latent.clone()
                computed = []
                for step in range(8):
                    if synchronize:
                        dist.barrier(group=get_world_group().cpu_group)
                    if cache.should_run_step(history):
                        computed.append(step)
                        history.append((root(latent),))
                        cache.trim_history(history)
                    latent = latent + 0.1 * history[-1][0]
                assert computed == ([0, 1, 3, 5, 7] if rank == 0 else [0, 1, 4, 7])
                return latent

            with torch.no_grad(), worker._dp.request(), set_forward_context(None, None), denoise_loop(enabled=False):
                result = cached_steps(pipeline.transformer, synchronize=True)
                expected = cached_steps(golden.transformer, synchronize=False)
                torch.testing.assert_close(result, expected, atol=1e-6, rtol=0)
            assert count.call_count == (6 if rank == 0 else 5)
        elif mode == "asymmetric_refill":
            if rank == 0:
                compare((0.1, 0.8), (-0.4, 0.4), 6)
            else:
                for i in range(2):
                    compare((0.2 + 0.1 * i, 0.9), (-0.2, 0.5 + 0.1 * i), 3)
            assert count.call_count == 1 + 6
        elif mode == "rejoin_and_release":
            waiting = Event()
            cv = worker._dp._cv
            wait = cv.wait

            def observe_wait(timeout=None):
                if worker._dp._loop is not None and not worker._dp._pending and not worker._dp._running:
                    waiting.set()
                return wait(timeout)

            if rank == 0:
                patch.setattr(cv, "wait", observe_wait)
                with torch.no_grad(), worker._dp.request(), set_forward_context(None, None):
                    with denoise_loop():
                        pipeline.transformer(warmup_latent)
                        store.set("first", "done")
                        assert waiting.wait(5)
                        waiting.clear()
                        pipeline.transformer(warmup_latent)
                        assert waiting.wait(5)
                    store.wait(["peer-finished"], timedelta(seconds=5))
            else:
                store.wait(["first"], timedelta(seconds=5))
                compare((0.1, 0.8), (-0.3, 0.3), 2)
                store.set("peer-finished", "done")
        elif mode == "concurrent_local_encoder_and_nested":
            if rank == 0:
                compare((0.1, 0.8), (-0.3, 0.3), 5)
            else:
                compare((0.3, 1.0), (-0.5, 0.2), 2, delay=0.03)
        elif mode == "early_shutdown":
            if rank == 1:
                compare((0.0, 0.5), (-0.4, 0.4), 4)
                assert count.call_count == 5
            else:
                assert count.call_count == 1
        _assert_request_boundary(worker, forwards)
        if mode == "early_shutdown":
            assert (metrics.real_steps, metrics.assist_steps) == ((4, 0) if rank == 1 else (0, 4))
            assert forwards.call_count == 2 + 4
        elif mode == "rejoin_and_release":
            assert forwards.call_count == 2 + 3
    finally:
        if worker is not None:
            worker._stop_dp()
        if backend is not None:
            backend.shutdown()
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()
        patch.undo()


@pytest.mark.cpu
@pytest.mark.parametrize(
    "mode",
    [
        "warmup_failure",
        "opposite_roots",
        "alternating_cache",
        "asymmetric_refill",
        "rejoin_and_release",
        "concurrent_local_encoder_and_nested",
        "early_shutdown",
    ],
)
def test_dlo_cpu_gloo(mode):
    run_ranks(_cpu_gloo_worker, 2, get_open_port(), mode)


def _cuda_nccl_worker(rank: int, world_size: int, port: int) -> None:
    backend: DistributedLayerwiseOffloadBackend | None = None
    worker: DiffusionWorker | None = None
    try:
        device = torch.device(f"cuda:{rank}")
        current_omni_platform.set_device(device)
        store = dist.TCPStore("127.0.0.1", port, world_size, is_master=(rank == 0), timeout=timedelta(seconds=30))
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            local_rank=rank,
            backend="nccl",
            store=dist.PrefixStore("dlo_pg_cuda", store),
        )
        initialize_model_parallel(
            data_parallel_size=world_size,
            backend="nccl",
        )
        torch.manual_seed(2026)
        pipeline = RequestOnlyDLOPipeline(dim=32, num_blocks=5, with_text_embedder=True, with_encoder=True)
        golden = copy.deepcopy(pipeline).to(device)

        cfg = OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=True,
            dp_size=world_size,
            dlo_use_allgather=True,
            chunk_size_bytes=4096,
            components=frozenset({DIT_COMPONENT, TEXT_ENCODER_COMPONENT}),
            dlo_transfers={DIT_COMPONENT: DLOTransfer.ALLGATHER, TEXT_ENCODER_COMPONENT: DLOTransfer.RANK_LOCAL},
            independent_requests=True,
        )
        backend = DistributedLayerwiseOffloadBackend(cfg, device)
        backend.enable(pipeline)
        worker, forwards = _start_worker(pipeline, backend, device)

        def _warmup_real() -> None:
            with torch.no_grad(), worker._dp.request():
                warmup_prompt = torch.full((2, 32), 0.2 + 0.1 * rank, device=device)
                warmup_latent = torch.full((2, 32), 0.4 - 0.1 * rank, device=device)
                pipeline.run_request(warmup_prompt, warmup_latent, num_steps=1)

        with _check_warmup_on_all_ranks(worker):
            worker._dp.warmup(_warmup_real, timeout_s=30.0)
            assert forwards.call_count == 2

        max_diffs: list[float] = []
        with torch.no_grad():
            if rank == 0:
                with worker._dp.request():
                    p = torch.linspace(0.1, 0.9, 64, device=device).view(2, 32)
                    z = torch.linspace(-0.5, 0.5, 64, device=device).view(2, 32)
                    c, out = pipeline.run_request(p, z, num_steps=6)
                    first = DiffusionOutput(output=(c, out))
                    first._record_device_ready()
                first._wait_device_ready()
                gc, gout = golden.run_request(p, z, num_steps=6)
                max_diffs.append(float((c - gc).abs().max().item()))
                max_diffs.append(float((out - gout).abs().max().item()))
            else:
                with worker._dp.request():
                    p1 = torch.linspace(0.2, 1.0, 64, device=device).view(2, 32)
                    z1 = torch.linspace(-0.4, 0.6, 64, device=device).view(2, 32)
                    c1, out1 = pipeline.run_request(p1, z1, num_steps=2, encode_delay_s=0.02, decode_delay_s=0.03)
                    first = DiffusionOutput(output=(c1, out1))
                    first._record_device_ready()

                with worker._dp.request():
                    p2 = torch.linspace(-0.3, 0.7, 64, device=device).view(2, 32)
                    z2 = torch.linspace(0.0, 0.8, 64, device=device).view(2, 32)
                    c2, out2 = pipeline.run_request(p2, z2, num_steps=2)
                    second = DiffusionOutput(output=(c2, out2))
                    second._record_device_ready()
                assert first._ready_event is not None and first._ready_event is not second._ready_event
                second._wait_device_ready()
                first._wait_device_ready()

                gc1, gout1 = golden.run_request(p1, z1, num_steps=2)
                gc2, gout2 = golden.run_request(p2, z2, num_steps=2)
                max_diffs.append(float((c1 - gc1).abs().max().item()))
                max_diffs.append(float((out1 - gout1).abs().max().item()))
                max_diffs.append(float((c2 - gc2).abs().max().item()))
                max_diffs.append(float((out2 - gout2).abs().max().item()))

        with torch.no_grad():
            dist.barrier(group=get_world_group().cpu_group)
            with worker._dp.request():
                x = torch.full((rank + 1, 32), 0.1, device=device)
                output = pipeline.transformer(x)
                last = DiffusionOutput(output=output)
                last._record_device_ready()
            last._wait_device_ready()
            torch.testing.assert_close(output, golden.transformer(x))
        _assert_request_boundary(worker, forwards)
        assert max(max_diffs) < 1e-4
    finally:
        if worker is not None:
            worker._stop_dp()
        if backend is not None:
            backend.shutdown()
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.accelerator.device_count() < 2,
    reason="Requires at least 2 CUDA GPUs",
)
@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_dlo_cuda_nccl_two_gpu_concurrent_overlap_and_fidelity() -> None:
    run_ranks(_cuda_nccl_worker, 2, get_open_port())


def _sp_replica_worker(rank: int, port: int) -> None:
    """Four-card protocol experiment, deliberately outside public executor admission."""
    import random
    from contextlib import ExitStack

    from vllm_omni.diffusion.distributed.parallel_state import get_dp_group, get_sp_group

    device = torch.device(f"cuda:{rank}")
    current_omni_platform.set_device(device)
    store = dist.TCPStore("127.0.0.1", port, 4, rank == 0, timeout=timedelta(seconds=60))
    init_distributed_environment(world_size=4, rank=rank, local_rank=rank, backend="nccl", store=store)
    try:
        initialize_model_parallel(data_parallel_size=2, sequence_parallel_size=2, ulysses_degree=2, backend="nccl")
        dp = get_dp_group()
        sp = get_sp_group()
        replica, lane = divmod(rank, 2)
        assert list(dp.ranks) == [lane, lane + 2]
        assert list(sp.ranks) == [2 * replica, 2 * replica + 1]
        if lane == 0:
            dp.init_request_sync(37, roots=2)
        torch.manual_seed(2026)
        pipeline = RequestOnlyDLOPipeline(dim=32, num_blocks=4, with_encoder=False)
        pipeline.transformer_2 = copy.deepcopy(pipeline.transformer)
        with torch.no_grad():
            for param in pipeline.transformer_2.parameters():
                param.mul_(0.5)
        pipeline._dit_modules = ["transformer", "transformer_2"]
        pipeline._offload_plan = replace(
            pipeline._offload_plan, block_attrs={name: ("blocks",) for name in pipeline._dit_modules}
        )
        golden = copy.deepcopy(pipeline).to(device)
        config = OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=True,
            dp_size=2,
            dlo_use_allgather=True,
            chunk_size_bytes=4096,
            components=frozenset({DIT_COMPONENT}),
            independent_requests=True,
        )
        backend = DistributedLayerwiseOffloadBackend(config, device)
        with ExitStack() as stack, torch.no_grad():
            stack.callback(backend.shutdown)
            backend.enable(pipeline)
            for name in pipeline._dit_modules:
                backend.bind_dit_ring(getattr(pipeline, name), dp.ranks, stack)
            rng = random.Random(7)
            work = [1 + replica] + [rng.choice((1, 2)) for _ in range(15 - 6 * replica)]
            x = torch.arange(256, device=device, dtype=torch.float32).view(8, 32) / 256 + replica
            executed = cancelled = 0
            for iteration in range(40):
                wanted = work[0] if work else 0
                cancel = lane == 1 and iteration > 0 and wanted != 0 and rng.random() < 0.3
                local = 0 if cancel else wanted
                ready = torch.tensor([local, -local], dtype=torch.int32)
                dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=sp.cpu_group)
                pending, negative_max = ready.tolist()
                assert not pending or pending == -negative_max, "SP ranks proposed conflicting DiTs"
                if wanted and not pending:
                    work.pop(0)
                    cancelled += 1
                role = torch.zeros(1, dtype=torch.int32)
                if lane == 0:
                    vote = dp.sync_dp_state(pending, 0)
                    assert vote is not None
                    root, _ = vote
                    role[0] = root if root == pending else -root
                dist.broadcast(role, src=sp.ranks[0], group=sp.cpu_group)
                decision = int(role.item())
                if not decision:
                    continue
                if decision < 0:
                    backend.prefetch_dit(-decision - 1)
                    continue
                assert work.pop(0) == decision
                name = pipeline._dit_modules[decision - 1]
                with backend.dit_forward(decision - 1):
                    result = getattr(pipeline, name)(x.chunk(2)[lane])
                parts = [torch.empty_like(result) for _ in range(2)]
                dist.all_gather(parts, result, group=sp.device_group)
                torch.testing.assert_close(torch.cat(parts), getattr(golden, name)(x), atol=1e-5, rtol=1e-5)
                executed += 1
            assert not work and executed > 0 and cancelled > 0
            dist.barrier(group=get_world_group().cpu_group)
    finally:
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(torch.accelerator.device_count() < 4, reason="Requires four GPUs")
@hardware_test(res={"cuda": "L4"}, num_cards=4)
def test_dlo_dp2_sp2_leader_broadcast_matches_unsharded_output():
    run_ranks(_sp_replica_worker, get_open_port(), nprocs=4, timeout=180)
