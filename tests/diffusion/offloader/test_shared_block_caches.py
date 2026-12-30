# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared non-persistent caches must survive the complete offload lifecycle."""

from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.model_loader.host_weight_plan import build_checkpoint_mmap_plan
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadBackend
from vllm_omni.diffusion.offloader.layerwise_backend import LayerWiseOffloadBackend
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.offloader.plan_resolver import resolve_offload_plan
from vllm_omni.diffusion.offloader.submodule_offload_backend import SubmoduleOffloadBackend
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

BACKENDS = [
    (OffloadStrategy.LAYER_WISE, LayerWiseOffloadBackend),
    (OffloadStrategy.DISTRIBUTED_LAYER_WISE, DistributedLayerwiseOffloadBackend),
    (OffloadStrategy.SUBMODULE, SubmoduleOffloadBackend),
]


class _CacheLinear(nn.Linear):
    def __init__(self, cache):
        super().__init__(4, 4)
        self.cache = cache

    def forward(self, x):
        cache = getattr(self, "other_cache", self.cache)
        return super().forward(x) + cache.table


class _Block(nn.Module):
    def __init__(self, cache):
        super().__init__()
        self.adaln_proj = nn.Linear(4, 4)
        self.attn = _CacheLinear(cache)
        self.mlp = nn.Linear(4, 4)

    def forward(self, x):
        return self.mlp(self.attn(self.adaln_proj(x)))


class _Pipeline(nn.Module):
    _dit_modules = ["transformer"]
    _encoder_modules: list[str] = []
    _vae_modules: list[str] = []
    _resident_modules: list[str] = []

    def __init__(self):
        super().__init__()
        cache = nn.Module()
        cache.register_buffer("table", torch.arange(4, dtype=torch.float32), persistent=False)
        self.transformer = nn.Module()
        self.transformer.blocks = nn.ModuleList([_Block(cache) for _ in range(3)])
        self._offload_plan = OffloadPlan(
            block_attrs={"transformer": ("blocks",)},
            shared_block_caches={"transformer": ("attn.cache",)},
        )

    def forward(self, x):
        for block in self.transformer.blocks:
            x = block(x)
        return x

    @staticmethod
    def _remap_ckpt_key(key):
        return key


@pytest.fixture
def pipeline(monkeypatch):
    patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
    return _Pipeline()


@pytest.mark.parametrize("strategy,backend_type", BACKENDS)
@torch.inference_mode()
def test_shared_cache_survives_multiple_forwards_and_reenable(pipeline, strategy, backend_type):
    backend = backend_type(OffloadConfig(strategy=strategy, pin_cpu_memory=False), torch.device("cpu"))
    blocks = pipeline.transformer.blocks
    table = blocks[0].attn.cache.table
    pointer = table.data_ptr()
    x = torch.zeros(1, 4)
    expected = pipeline(x)
    for _ in range(2):
        backend.enable(pipeline)
        if strategy == OffloadStrategy.SUBMODULE:
            assert len(backend._all_hook_groups[0]) == 3 * len(blocks)
        for _ in range(2):
            torch.testing.assert_close(pipeline(x), expected)
            assert all(block.attn.cache.table is table for block in blocks)
        backend.disable()
        assert table.data_ptr() == pointer
        torch.testing.assert_close(pipeline(x), expected)


def test_only_repeated_instances_are_excluded_from_streaming(pipeline):
    blocks = pipeline.transformer.blocks
    blocks[2].attn.cache = nn.Module()
    blocks[2].attn.cache.register_buffer("table", torch.ones(4), persistent=False)
    config = OffloadConfig(strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE)
    inventory = resolve_offload_plan(pipeline, config).tensor_inventory
    assert len(inventory.shared_buffers) == 1
    assert not inventory.owned(blocks[0]).buffers
    assert not inventory.owned(blocks[1]).buffers
    assert inventory.owned(blocks[2]).buffers["attn.cache.table"] is blocks[2].attn.cache.table


@pytest.mark.parametrize("strategy,backend_type", BACKENDS)
@pytest.mark.parametrize("nested", [False, True])
@torch.inference_mode()
def test_alias_path_to_declared_cache_or_its_child(pipeline, strategy, backend_type, nested):
    blocks = pipeline.transformer.blocks
    for block in blocks[1:]:
        block.attn.cache = nn.Module()
        block.attn.cache.register_buffer("table", torch.ones(4), persistent=False)
    shared = blocks[0].attn.cache
    if nested:
        shared.inner = nn.Module()
        shared = shared.inner
        shared.register_buffer("table", torch.arange(4, dtype=torch.float32), persistent=False)
    # Only block 0 uses the declared path for this cache. The same-block alias
    # in block 2 must not turn its private buffer into a shared one.
    blocks[1].attn.other_cache = shared
    blocks[2].attn.other_cache = blocks[2].attn.cache
    table = shared.table
    original = table.clone()
    x = torch.ones(1, 4)
    expected = pipeline(x)
    config = OffloadConfig(strategy=strategy, pin_cpu_memory=False, dlo_use_allgather=False)
    inventory = resolve_offload_plan(pipeline, config).tensor_inventory
    assert len(inventory.shared_buffers) == 1
    assert inventory.shared_buffers[0].target is table
    assert inventory.owned(blocks[2]).buffers["attn.cache.table"] is blocks[2].attn.cache.table

    backend = backend_type(config, torch.device("cpu"))
    backend.enable(pipeline)
    torch.testing.assert_close(pipeline(x), expected)
    backend.disable()
    assert shared.table is table
    torch.testing.assert_close(table, original)
    torch.testing.assert_close(pipeline(x), expected)


@pytest.mark.parametrize("strategy,backend_type", BACKENDS)
@torch.inference_mode()
def test_cache_shared_by_two_units_or_a_non_block_reader(pipeline, strategy, backend_type):
    transformer = pipeline.transformer
    owner = pipeline if strategy == OffloadStrategy.LAYER_WISE else transformer
    first = transformer.blocks[0]
    cache = nn.Module()
    cache.register_buffer("table", torch.arange(4, dtype=torch.float32), persistent=False)
    first.attn.cache = cache
    if strategy == OffloadStrategy.SUBMODULE:
        first.mlp = _CacheLinear(cache)
    else:
        owner.side = nn.Module()
        owner.side.cache = cache

    def run(x):
        x = first(x)
        return x if strategy == OffloadStrategy.SUBMODULE else x + owner.side.cache.table

    x = torch.ones(1, 4)
    expected = run(x)
    original = cache.table.clone()
    config = OffloadConfig(strategy=strategy, pin_cpu_memory=False, dlo_use_allgather=False)
    backend = backend_type(config, torch.device("cpu"))
    backend.enable(pipeline)
    if strategy == OffloadStrategy.SUBMODULE:
        assert len(backend._all_hook_groups[0]) == 3 * len(transformer.blocks)
    torch.testing.assert_close(run(x), expected)
    backend.disable()
    torch.testing.assert_close(cache.table, original)


def test_shared_cache_cannot_also_be_independently_staged(pipeline):
    pipeline._offload_plan = replace(
        pipeline._offload_plan, independently_managed_submodules=frozenset({"transformer.blocks.0.attn.cache"})
    )
    config = OffloadConfig(strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE, dlo_use_allgather=False)
    with pytest.raises(ValueError, match="aliases"):
        resolve_offload_plan(pipeline, config)


@pytest.mark.parametrize(
    "failure", ["parameter", "persistent", "view", "object_alias", "storage_alias", "other_component", "unknown_path"]
)
def test_unsafe_shared_cache_fails_before_any_hook_or_placement(pipeline, failure):
    blocks = pipeline.transformer.blocks
    cache = blocks[0].attn.cache
    table = cache.table
    if failure == "parameter":
        cache.weight = nn.Parameter(torch.ones(2))
    elif failure == "persistent":
        cache.register_buffer("state", torch.ones(2))
    elif failure == "view":
        cache.register_buffer("partial", torch.ones(4)[1:].detach(), persistent=False)
    elif failure == "object_alias":
        blocks[0].register_buffer("alias", table)
    elif failure == "storage_alias":
        blocks[0].register_buffer("alias", table[1:])
    elif failure == "other_component":
        pipeline._encoder_modules = ["encoder"]
        pipeline.encoder = cache
    else:
        pipeline._offload_plan = replace(pipeline._offload_plan, shared_block_caches={"transformer": ("missing",)})
    config = OffloadConfig(strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE, pin_cpu_memory=False)
    backend = DistributedLayerwiseOffloadBackend(config, torch.device("cpu"))
    with pytest.raises(ValueError, match="(?i)shared|aliases|storage"):
        backend.enable(pipeline)
    assert not backend.enabled
    assert cache.table is table
    assert all(not hasattr(block, "_hook_registry") for block in blocks)
    assert all(block.attn.weight.numel() == 16 for block in blocks)


def test_shared_cache_ownership_excludes_resident_and_streamed_blocks(pipeline):
    pipeline._offload_plan = replace(pipeline._offload_plan, resident_dit_paths=frozenset({"transformer"}))
    config = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        pin_cpu_memory=False,
        dlo_use_allgather=False,
        dlo_resident_layers=1,
    )
    backend = DistributedLayerwiseOffloadBackend(config, torch.device("cpu"))
    cache = pipeline.transformer.blocks[0].attn.cache
    expected = cache.table.clone()
    backend.enable(pipeline)
    torch.testing.assert_close(cache.table, expected)
    backend.disable()
    torch.testing.assert_close(cache.table, expected)


@pytest.mark.parametrize("failure", [None, "post_load_weights", "_install_hook_group"])
def test_shared_cache_restored_after_mmap_or_partial_startup(pipeline, tmp_path, monkeypatch, failure):
    save_file(pipeline.state_dict(), str(tmp_path / "model.safetensors"))
    plan = build_checkpoint_mmap_plan(
        pipeline,
        dit_modules=(("transformer", pipeline.transformer),),
        sources=(),
        model_path=str(tmp_path),
        tensor_parallel_size=1,
        use_hsdp=False,
        online_quantization=False,
    )
    assert plan.plan is not None
    config = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE, pin_cpu_memory=False, dlo_use_allgather=False
    )
    backend = DistributedLayerwiseOffloadBackend(config, torch.device("cpu"), host_weight_plan=plan.plan)
    cache = pipeline.transformer.blocks[0].attn.cache
    table = cache.table
    pointer = table.data_ptr()
    if failure:

        def fail(*args, **kwargs):
            raise RuntimeError("injected startup failure")

        target = pipeline.transformer if failure == "post_load_weights" else backend
        monkeypatch.setattr(target, failure, fail, raising=False)
        with pytest.raises(RuntimeError, match="injected startup failure"):
            backend.enable(pipeline)
    else:
        x = torch.ones(1, 4)
        expected = pipeline(x)
        backend.enable(pipeline)
        torch.testing.assert_close(pipeline(x), expected)
        backend.shutdown()
    assert cache.table is table
    assert table.data_ptr() == pointer
    torch.testing.assert_close(table, torch.arange(4, dtype=torch.float32))
