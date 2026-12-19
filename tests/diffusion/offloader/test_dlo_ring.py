# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check DLO hook binding, ring traversal and buffer isolation on CPU."""

from __future__ import annotations

import copy
from contextlib import ExitStack
from dataclasses import replace
from itertools import cycle
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

import vllm_omni.diffusion.offloader.distributed_layerwise_backend as dlo_module
from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP
from tests.diffusion.offloader.dlo_helpers import (
    RequestOnlyDLOPipeline,
    TinyBlock,
    TinySubmoduleDiT,
    TinyTextEmbedder,
    TinyTransformer,
    dlo_config,
)
from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.data import validate_cohort_capabilities
from vllm_omni.diffusion.offloader.base import OffloadConfig
from vllm_omni.diffusion.offloader.config import (
    DIT_COMPONENT,
    TEXT_ENCODER_COMPONENT,
    DLOTransfer,
    OffloadStrategy,
)
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import (
    DistributedLayerwiseOffloadBackend,
    PinnedResidentLayerGroup,
)
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.offloader.submodule_offload_backend import SubmoduleOffloadBackend
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _mock_shard_gather(monkeypatch: pytest.MonkeyPatch, peer: DistributedLayerwiseOffloadBackend | None = None) -> None:
    """Mirror the input shard or replay the other rank's packed transfer order."""
    chunks = []
    if peer is not None:
        for hooks in peer._all_hook_groups:
            for hook in hooks:
                if hook.dp_size == 1:
                    continue
                assert hook.manifest is not None
                for layout in hook.manifest.dtypes:
                    shard = hook.cpu_shards[layout.dtype]
                    for chunk in layout.chunks:
                        chunks.append(shard[chunk.cpu_offset : chunk.cpu_offset + chunk.local_numel])
        assert chunks
    peers = cycle(chunks)

    def gather(output: torch.Tensor, input_tensor: torch.Tensor, group=None) -> None:
        n = input_tensor.numel()
        output[:n].copy_(input_tensor)
        if output.numel() == 2 * n:
            output[n:].copy_(next(peers) if peer is not None else input_tensor)
        else:
            assert output.numel() == n

    monkeypatch.setattr(dlo_module, "_all_gather_shard", gather)


@pytest.fixture
def coupled_offload_config() -> OffloadConfig:
    return OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        pin_cpu_memory=False,
        dp_size=2,
        dlo_use_allgather=True,
        chunk_size_bytes=256,
        components=frozenset({DIT_COMPONENT}),
        independent_requests=True,
    )


@pytest.fixture
def cpu_backend(monkeypatch, request):
    """Build a local half of a two-rank DLO backend, including cleanup on failed enable."""
    patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
    _mock_shard_gather(monkeypatch)

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _: [0, 1])

    def enable(pipeline, config, *, rank=0, backend_cls=DistributedLayerwiseOffloadBackend, layout_only=False):
        backend = backend_cls(config, torch.device("cpu"))
        request.addfinalizer(backend.shutdown)
        backend.dp_group = object()
        backend.dp_size = 2
        backend.rank = rank
        backend.enable(pipeline)
        guards = ExitStack()
        request.addfinalizer(guards.close)
        layout = backend.bind_dit_ring(pipeline.transformer, [0, 1], guards)
        if layout_only:
            return layout
        return backend

    return enable


@pytest.mark.cpu
def test_strict_pool_isolation_collective_vs_rank_local_and_nested_submodule(cpu_backend) -> None:
    torch.manual_seed(7)
    pipeline = RequestOnlyDLOPipeline(dim=8, num_blocks=4, with_text_embedder=True, with_encoder=True)

    config = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        pin_cpu_memory=False,
        dp_size=2,
        dlo_use_allgather=True,
        chunk_size_bytes=256,
        components=frozenset({DIT_COMPONENT, TEXT_ENCODER_COMPONENT}),
        dlo_transfers={DIT_COMPONENT: DLOTransfer.ALLGATHER, TEXT_ENCODER_COMPONENT: DLOTransfer.RANK_LOCAL},
        independent_requests=True,
    )
    backend = cpu_backend(pipeline, config)

    assert backend.local_copy_stream is not backend.copy_stream
    assert backend.local_copy_stream is not backend.comm_stream

    all_hooks = [h for g in backend._all_hook_groups for h in g]
    collective_hooks = [h for h in all_hooks if h.dp_size > 1]
    local_hooks = [h for h in all_hooks if h.dp_size <= 1]
    assert len(collective_hooks) == 4
    assert len(local_hooks) == 5

    for ch in collective_hooks:
        assert ch.copy_stream is backend.copy_stream
        assert ch.comm_stream is backend.comm_stream
        assert ch._check_block == backend._dit_rings[0][1].check_block

    for lh in local_hooks:
        assert lh.copy_stream is backend.local_copy_stream
        assert lh.comm_stream is backend.local_copy_stream
        assert lh._check_block is None
        assert lh.dp_group is None
        assert lh.gpu_buffers is not collective_hooks[0].gpu_buffers
        assert lh._shared_slot_group is not collective_hooks[0]._shared_slot_group
        assert lh._shared_slot_owner is not collective_hooks[0]._shared_slot_owner


@pytest.mark.parametrize("num_blocks", [2, 3, 4, 5])
@pytest.mark.cpu
def test_real_and_assist_advance_the_same_ring(
    monkeypatch: pytest.MonkeyPatch,
    num_blocks: int,
    cpu_backend,
) -> None:
    torch.manual_seed(11 + num_blocks)
    pipeline_r0 = RequestOnlyDLOPipeline(dim=8, num_blocks=num_blocks, with_text_embedder=False, with_encoder=False)
    pipeline_r1 = copy.deepcopy(pipeline_r0)
    golden = copy.deepcopy(pipeline_r0.transformer)

    cfg = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        pin_cpu_memory=False,
        dp_size=2,
        dlo_use_allgather=True,
        chunk_size_bytes=64,
        components=frozenset({DIT_COMPONENT}),
        independent_requests=True,
    )
    b0 = cpu_backend(pipeline_r0, cfg)

    b1 = cpu_backend(pipeline_r1, cfg, rank=1)

    _mock_shard_gather(monkeypatch, b1)

    recorded: list[tuple[int, int]] = []
    assert b0._dit_rings[0][0] is not None
    for idx, hook in enumerate(b0._dit_rings[0][0]):

        def record(slot, non_blocking=True, *, _prefetch=hook.prefetch_layer, _index=idx):
            recorded.append((_index, slot))
            _prefetch(slot, non_blocking=non_blocking)

        monkeypatch.setattr(hook, "prefetch_layer", record)

    x = torch.randn(2, 8)
    with torch.no_grad():
        expected = golden(x)
        with b0.dit_forward():
            torch.testing.assert_close(pipeline_r0.transformer(x), expected)

        assert [index for index, _ in recorded] == [*range(num_blocks), 0]
        b0._dit_rings[0][0][1].offload_layer()
        for assist in (True, False, False):
            previous_slot = recorded[-1][1]
            recorded.clear()
            if assist:
                with monkeypatch.context() as patch:
                    patch.setattr(
                        pipeline_r0.transformer.blocks[0], "forward", lambda *_: pytest.fail("assist ran model")
                    )
                    b0.prefetch_dit()
            else:
                with b0.dit_forward():
                    torch.testing.assert_close(pipeline_r0.transformer(x), expected)
            assert recorded == [(i % num_blocks, (previous_slot + i) % 2) for i in range(1, num_blocks + 1)]
            assert b0._dit_rings[0][0][1].is_materialized


@pytest.mark.cpu
def test_submodule_offload_backend_ring_parity(monkeypatch, cpu_backend) -> None:
    torch.manual_seed(23)
    p0 = nn.Module()
    p0.transformer = TinySubmoduleDiT(dim=8, num_blocks=3)
    p1 = copy.deepcopy(p0)
    golden = copy.deepcopy(p0.transformer)

    cfg = OffloadConfig(
        strategy=OffloadStrategy.SUBMODULE,
        pin_cpu_memory=False,
        dp_size=2,
        dlo_use_allgather=True,
        chunk_size_bytes=64,
        components=frozenset({DIT_COMPONENT}),
        independent_requests=True,
    )
    b0 = cpu_backend(p0, cfg, backend_cls=SubmoduleOffloadBackend)

    b1 = cpu_backend(p1, cfg, rank=1, backend_cls=SubmoduleOffloadBackend)

    _mock_shard_gather(monkeypatch, b1)
    assert b0._dit_rings[0][0] is not None
    assert len(b0._dit_rings[0][0]) == 9

    x = torch.randn(2, 8)
    with torch.no_grad():
        expected = golden(x)
        with b0.dit_forward():
            out1 = p0.transformer(x)
        torch.testing.assert_close(out1, expected)

        b0.prefetch_dit()

        with b0.dit_forward():
            out2 = p0.transformer(x)
        torch.testing.assert_close(out2, expected)


@pytest.mark.cpu
@pytest.mark.parametrize("tamper", ["compile", "remove", "replace"])
def test_dit_ring_checks_final_blocks_before_warmup(cpu_backend, coupled_offload_config, tamper):
    class ModifiedBackend(DistributedLayerwiseOffloadBackend):
        def bind_dit_ring(self, dit, ranks, guards):
            block = dit.blocks[0]
            if tamper == "compile":
                block.compile(backend="eager")
            else:
                registry = block._hook_registry
                name = self._all_hook_groups[0][0]._HOOK_NAME
                registry.remove_hook(name)
                if tamper == "replace":
                    registry.register_hook(name, self._all_hook_groups[0][0])
            return super().bind_dit_ring(dit, ranks, guards)

    pipeline = RequestOnlyDLOPipeline(dim=8, num_blocks=4, with_text_embedder=False, with_encoder=False)
    with pytest.raises(ValueError, match="eager|hook"):
        cpu_backend(pipeline, coupled_offload_config, backend_cls=ModifiedBackend)


@pytest.mark.cpu
def test_real_pass_deviation_detection_fails_closed(cpu_backend, coupled_offload_config) -> None:
    torch.manual_seed(31)
    pipeline = RequestOnlyDLOPipeline(dim=8, num_blocks=4, with_text_embedder=False, with_encoder=False)
    backend = cpu_backend(pipeline, coupled_offload_config)

    x = torch.randn(2, 8)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="Unregistered entry to shared child"):
            pipeline.transformer(x)

        with pytest.raises(RuntimeError, match="Forward visited"), backend.dit_forward():
            pipeline.transformer(x, indices=[])

        with pytest.raises(RuntimeError, match="Unexpected .* at position"), backend.dit_forward():
            pipeline.transformer(x, indices=[1, 2, 3])

        with pytest.raises(RuntimeError, match="Unexpected .* at position"), backend.dit_forward():
            pipeline.transformer(x, indices=[0, 2, 3])

        with pytest.raises(RuntimeError, match="Forward visited"), backend.dit_forward():
            pipeline.transformer(x, indices=[0, 1, 2])
        backend._dit_rings[0][0][0].offload_layer()

        with pytest.raises(RuntimeError, match="Unexpected .* at position"), backend.dit_forward():
            pipeline.transformer(x, indices=[0, 1, 2, 3, 0])


@pytest.mark.cpu
@pytest.mark.parametrize("recursive", [True, False])
def test_recursive_sibling_and_duplicate_parameterless_final_block_rejected(
    cpu_backend, coupled_offload_config, recursive
):
    class _ParameterlessBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    class _RecursiveBlock0(nn.Module):
        def __init__(self, sibling: nn.Module) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)
            self._unregistered_sibling = [sibling]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._unregistered_sibling[0](self.proj(x))

    class _TwoBlockDiT(nn.Module):
        _layerwise_offload_blocks_attrs = ["blocks"]

        def __init__(self, recursive: bool) -> None:
            super().__init__()
            b1 = _ParameterlessBlock()
            b0: nn.Module = _RecursiveBlock0(b1) if recursive else TinyBlock(4, seed_offset=1.0)
            self.blocks = nn.ModuleList([b0, b1])

        def forward(self, x: torch.Tensor, *, repeat_last: bool = False) -> torch.Tensor:
            x = self.blocks[0](x)
            x = self.blocks[1](x)
            if repeat_last:
                x = self.blocks[1](x)
            return x

    pipeline = nn.Module()
    pipeline._dit_modules = ["transformer"]
    pipeline.transformer = _TwoBlockDiT(recursive=recursive)
    backend = cpu_backend(pipeline, coupled_offload_config)
    with torch.no_grad(), pytest.raises(RuntimeError, match="Unexpected .* at position"), backend.dit_forward():
        pipeline.transformer(torch.ones(1, 4), repeat_last=not recursive)


@pytest.mark.cpu
@pytest.mark.parametrize("scoped", [True, False])
def test_offload_waits_for_loaded_current_and_copy_streams(monkeypatch, scoped):
    patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
    loaded, current, copy_stream, device_sync = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(current_omni_platform, "synchronize", device_sync)
    monkeypatch.setattr(current_omni_platform, "current_stream", lambda: loaded)
    module = nn.Linear(4, 4)
    weights = PinnedResidentLayerGroup(
        [module],
        torch.device("cpu"),
        copy_stream=copy_stream,
        pin_memory=False,
        stream_scoped_offload=scoped,
    )
    weights.load()
    monkeypatch.setattr(current_omni_platform, "current_stream", lambda: current)
    weights.offload()
    for stream in (loaded, current, copy_stream):
        assert stream.synchronize.call_count == int(scoped)
    assert device_sync.call_count == int(not scoped)


@pytest.mark.cpu
def test_config_wiring_and_encoder_allgather_guards(cpu_backend) -> None:
    assert not OffloadConfig.from_od_config(dlo_config("wave")).independent_requests
    offload_cfg = OffloadConfig.from_od_config(dlo_config())
    assert offload_cfg.independent_requests

    pipeline = RequestOnlyDLOPipeline(dim=8, num_blocks=2, with_text_embedder=False, with_encoder=False)
    backend = cpu_backend(pipeline, offload_cfg)
    assert backend._dit_rings[0][0] is not None and len(backend._dit_rings[0][0]) == 2
    backend.shutdown()
    with pytest.raises(RuntimeError, match="Unbound"):
        backend.prefetch_dit()

    multi_pipe = RequestOnlyDLOPipeline(num_blocks=2)
    multi_pipe.text_encoder.vision = TinyTextEmbedder(dim=8)
    multi_pipe._offload_plan = OffloadPlan(
        block_attrs={"transformer": ("blocks",)},
        encoder_component_types={"text_encoder": TEXT_ENCODER_COMPONENT},
        encoder_block_attrs={"text_encoder": ("vision.blocks", "language_model.layers")},
        encoder_dlo_weight_replication=frozenset({"text_encoder"}),
    )
    multi_cfg = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        pin_cpu_memory=False,
        dp_size=2,
        dlo_use_allgather=True,
        chunk_size_bytes=256,
        components=frozenset({DIT_COMPONENT, TEXT_ENCODER_COMPONENT}),
        dlo_transfers={DIT_COMPONENT: DLOTransfer.ALLGATHER, TEXT_ENCODER_COMPONENT: DLOTransfer.ALLGATHER},
        independent_requests=True,
    )
    for pipe in (multi_pipe, RequestOnlyDLOPipeline(with_encoder=True)):
        with pytest.raises(ValueError, match="rank-local text_encoder"):
            cpu_backend(pipe, multi_cfg)


@pytest.mark.cpu
def test_reject_second_dit_without_streamed_blocks(cpu_backend, coupled_offload_config):
    pipe = RequestOnlyDLOPipeline()
    pipe.transformer_2 = copy.deepcopy(pipe.transformer)
    pipe._dit_modules = ["transformer", "transformer_2"]
    pipe._offload_plan = replace(pipe._offload_plan, block_attrs={name: ("blocks",) for name in pipe._dit_modules})
    pipe.transformer_2.blocks = nn.ModuleList([pipe.transformer_2.blocks[0]])
    with pytest.raises(ValueError, match="at least two streaming blocks"):
        cpu_backend(pipe, coupled_offload_config)
    assert all(not block._forward_pre_hooks for block in pipe.transformer.blocks)


@pytest.mark.cpu
def test_subclass_must_opt_in_to_independent_forwards() -> None:
    class Integrated(nn.Module):
        independent_dp_backends = frozenset({"dlo"})

    class CustomPipeline(Integrated):
        pass

    runner = object.__new__(DiffusionModelRunner)
    runner.od_config = dlo_config()
    runner.pipeline = CustomPipeline()
    runner.pipeline.transformer = nn.Identity()
    with pytest.raises(ValueError, match="does not declare support"):
        runner.bind_dp_forward(Mock(), 0, None)
    runner.pipeline = Integrated()
    runner.pipeline.transformer = nn.Identity()
    runner.offload_backend = None
    with pytest.raises(RuntimeError, match="enabled offload backend"):
        runner.bind_dp_forward(Mock(), 0, None)


@pytest.mark.cpu
def test_reject_nested_dlo_targets(cpu_backend, coupled_offload_config) -> None:
    pipe = nn.Module()
    pipe._dit_modules = ["transformer.language_model", "transformer"]
    pipe._encoder_modules = []
    pipe._vae_modules = []
    pipe._resident_modules = []
    pipe.transformer = TinyTransformer(num_blocks=2)
    pipe.transformer.language_model = TinyTransformer(num_blocks=2)
    with pytest.raises(ValueError, match="disjoint DiT roots"):
        cpu_backend(pipe, coupled_offload_config)
    assert all(not module._forward_pre_hooks for module in pipe.modules())


@pytest.mark.cpu
def test_gather_count_changes_schedule_fingerprint(cpu_backend, coupled_offload_config):
    def digest(count):
        pipeline = RequestOnlyDLOPipeline(dim=8, num_blocks=count, with_text_embedder=False, with_encoder=False)
        return cpu_backend(pipeline, coupled_offload_config, layout_only=True)

    assert digest(3) != digest(4)


@pytest.mark.cpu
def test_stack_order_changes_schedule_fingerprint(cpu_backend, coupled_offload_config):
    def digest(*order):
        pipeline = nn.Module()
        pipeline.transformer = nn.Module()
        pipeline.transformer.blocks_a = nn.ModuleList([TinyBlock(8, 1.0), TinyBlock(8, 2.0)])
        pipeline.transformer.blocks_b = nn.ModuleList([TinyBlock(8, 3.0), TinyBlock(8, 4.0)])
        pipeline._offload_plan = OffloadPlan(block_attrs={"transformer": order})
        return cpu_backend(pipeline, coupled_offload_config, layout_only=True)

    assert digest("blocks_a", "blocks_b") != digest("blocks_b", "blocks_a")


@pytest.mark.cpu
def test_startup_rejects_unsupported_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = replace(BOOTSTRAP, generation=0)
    od_ok = dlo_config()
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    with pytest.raises(NotImplementedError, match="NPU"):
        validate_cohort_capabilities(od_ok, spec)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)

    with pytest.raises(NotImplementedError, match="device type 'meta'"):
        worker = object.__new__(DiffusionWorker)
        worker.device = torch.device("meta")
        worker.bootstrap_spec = spec
        worker._start_dp()
