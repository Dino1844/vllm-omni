# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Compare Qwen-Image and Wan checkpoint packing with their ordinary TP1 loaders."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.linear import QKVParallelLinear

from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.host_weight_plan import FusedTensorBinding, build_checkpoint_mmap_plan
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
from vllm_omni.diffusion.models.qwen_image.qwen_image_transformer import QwenImageTransformer2DModel
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformer3DModel
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadBackend
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture(autouse=True)
def _cpu_tp1(monkeypatch):
    patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
    for module in ("vllm.model_executor.parameter", "vllm_omni.diffusion.models.wan2_2.wan2_2_transformer"):
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_world_size", lambda: 1)


def _empty(cls):
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


def _projection():
    return QKVParallelLinear(
        hidden_size=8,
        head_size=4,
        total_num_heads=2,
        bias=True,
        params_dtype=torch.bfloat16,
        disable_tp=True,
    )


def _pipeline(qwen):
    pipe = _empty(QwenImagePipeline if qwen else Wan22Pipeline)
    pipe.od_config = SimpleNamespace(
        quantization_config=None, parallel_config=SimpleNamespace(pipeline_parallel_size=1)
    )
    for name in ("transformer",) if qwen else ("transformer", "transformer_2"):
        dit = _empty(QwenImageTransformer2DModel if qwen else WanTransformer3DModel)
        blocks = nn.ModuleList()
        for _ in range(2):
            block = nn.Module()
            attention = nn.Module()
            attention.to_qkv = _projection()
            attention.to_out = nn.Linear(8, 8, dtype=torch.bfloat16)
            if qwen:
                attention.add_kv_proj = _projection()
                block.attn = attention
            else:
                block.attn1 = attention
                block.attn2 = nn.Module()
                block.attn2.to_q = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
                block.ffn = nn.Module()
                block.ffn.net_0 = nn.Module()
                block.ffn.net_0.proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
                block.ffn.net_2 = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
            blocks.append(block)
        if qwen:
            dit.transformer_blocks = blocks
        else:
            dit.blocks = blocks
            dit._w4a8_fallback_layers = ()
            dit.output_scale_shift_prepare = nn.Module()
            dit.output_scale_shift_prepare.scale_shift_table = nn.Parameter(torch.empty(1, 2, 8, dtype=torch.bfloat16))
        setattr(pipe, name, dit)
    return pipe


def _checkpoint(pipe, path):
    generator = torch.Generator().manual_seed(42)
    for component, dit in pipe.named_children():
        tensors = {}
        for name, param in dit.named_parameters():
            weight = torch.randn(
                param.shape,
                generator=generator,
                dtype=(torch.bfloat16 if isinstance(pipe, QwenImagePipeline) else torch.float32),
            )
            if ".to_qkv." in name or ".add_kv_proj." in name:
                packed = name.split(".")[-2]
                for src, value in zip(dit.packed_modules_mapping[packed], weight.chunk(3), strict=True):
                    tensors[name.replace(packed, src)] = value.clone()
            else:
                key = name.replace(".to_out.", ".to_out.0.").removeprefix("output_scale_shift_prepare.")
                tensors[key.replace("net_0", "net.0").replace("net_2", "net.2")] = weight
        (path / component).mkdir()
        save_file(tensors, str(path / component / "model.safetensors"))
        dit.load_weights(tensors.items())


def _plan(pipe, path, *, collective=True):
    loader = DiffusersPipelineLoader(LoadConfig(), pipe.od_config)
    pipe.weights_sources = [
        loader.ComponentSource(model_or_path=str(path), subfolder=root, revision=None, prefix=root + ".")
        for root, _ in pipe.named_children()
    ]
    return build_checkpoint_mmap_plan(
        pipe,
        dit_modules=tuple(pipe.named_children()),
        sources=pipe.weights_sources,
        model_path=str(path),
        tensor_parallel_size=1,
        use_hsdp=False,
        online_quantization=False,
        collective_dit_files=loader._collective_dit_files if collective else None,
    )


@pytest.mark.parametrize("qwen", [True, False], ids=["qwen", "wan"])
def test_rank_local_keeps_ordinary_materialization(tmp_path, qwen):
    pipe = _pipeline(qwen)
    _checkpoint(pipe, tmp_path)
    assert _plan(pipe, tmp_path, collective=False).plan is None


def test_dense_checkpoint_obeys_pt_index_precedence(tmp_path):
    pipe = _pipeline(True)
    _checkpoint(pipe, tmp_path)
    folder = tmp_path / "transformer"
    (folder / "diffusion_pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"weight": "indexed.bin"}})
    )
    torch.save({"weight": torch.tensor([9.0])}, folder / "indexed.bin")
    result = _plan(pipe, tmp_path)
    assert result.plan is None
    assert "indexed.bin" in result.fallback_reason


@pytest.mark.parametrize("extra", ["duplicate", "vsa"])
def test_dense_checkpoint_checks_all_entries_of_selected_shard(tmp_path, extra):
    from safetensors.torch import load_file

    pipe = _pipeline(False)
    _checkpoint(pipe, tmp_path)
    folder = tmp_path / "transformer_2"
    tensor_file = folder / "model.safetensors"
    weights = load_file(tensor_file)
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, tensor_file.name)})
    )
    (folder / "obsolete.safetensors").write_bytes(b"unused")
    assert _plan(pipe, tmp_path).plan is not None
    name = "blocks.0.attn1.to_out.weight" if extra == "duplicate" else "blocks.0.attn1.to_gate_compress.weight"
    weights[name] = weights["blocks.0.attn1.to_out.0.weight"].clone()
    save_file(weights, tensor_file)
    assert _plan(pipe, tmp_path).plan is None


@pytest.mark.parametrize("qwen", [True, False], ids=["qwen", "wan"])
@pytest.mark.parametrize("rank", [0, 1])
def test_collective_chunks_match_ordinary_loader(tmp_path, qwen, rank):
    oracle = _pipeline(qwen)
    _checkpoint(oracle, tmp_path)
    pipe = _pipeline(qwen)
    result = _plan(pipe, tmp_path)
    assert result.plan is not None, result.fallback_reason
    assert sum(isinstance(b, FusedTensorBinding) for b in result.plan.bindings.values()) == 8
    config = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        dp_size=2,
        pin_cpu_memory=False,
        chunk_size_bytes=64,
        independent_requests=True,
    )
    for model, plan in ((oracle, None), (pipe, result.plan)):
        backend = DistributedLayerwiseOffloadBackend(config, torch.device("cpu"), host_weight_plan=plan)
        backend.dp_group = object()
        backend.rank = rank
        backend.enable(model)
        try:
            shards = [hook.cpu_shards[torch.bfloat16] for group in backend._all_hook_groups for hook in group]
            assert not hasattr(backend, "_mmap_file_cache")
            if plan is None:
                expected = shards
            else:
                assert len(shards) == (2 if qwen else 4)
                for actual, reference in zip(shards, expected, strict=True):
                    assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
                if not qwen:
                    for name, dit in pipe.named_children():
                        table = dit.output_scale_shift_prepare.scale_shift_table
                        assert table.dtype == torch.bfloat16
                        assert torch.equal(table, getattr(oracle, name).output_scale_shift_prepare.scale_shift_table)
        finally:
            backend.shutdown()


@pytest.mark.parametrize("reason", ["gate", "lora", "quantized", "pp", "bad-split", "integer"])
def test_dense_checkpoint_unsupported_layout_keeps_ordinary_loader(tmp_path, reason):
    from safetensors.torch import load_file

    pipe = _pipeline(False)
    _checkpoint(pipe, tmp_path)
    attn = pipe.transformer.blocks[0].attn1
    if reason == "gate":
        attn.to_gate_compress = nn.Linear(8, 8)
    elif reason == "lora":
        pipe.od_config.lora_path = "adapter"
    elif reason == "quantized":
        attn.to_qkv.quant_method = object()
    elif reason == "pp":
        pipe.od_config.parallel_config.pipeline_parallel_size = 2
    else:
        file = str(tmp_path / "transformer_2" / "model.safetensors")
        tensors = load_file(file)
        if reason == "bad-split":
            q, k = "blocks.0.attn1.to_q.weight", "blocks.0.attn1.to_k.weight"
            tensors[q], tensors[k] = torch.cat([tensors[q], tensors[k][:1]]), tensors[k][1:].clone()
        else:
            tensors["scale_shift_table"] = tensors["scale_shift_table"].int()
        save_file(tensors, file)
    assert _plan(pipe, tmp_path).plan is None


@pytest.mark.parametrize("omit", [None, "transformer", "transformer_2"])
def test_loader_admits_only_the_selected_rank_shards(tmp_path, monkeypatch, omit):
    from vllm_omni.diffusion import startup_memory_guard as guard
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.model_loader.diffusers_loader import _admit_host_weight_plan

    _checkpoint(_pipeline(False), tmp_path)
    (tmp_path / "model_index.json").write_text('{"_class_name":"WanPipeline"}')
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae" / "model.safetensors").write_bytes(b"v" * 64)
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        parallel_config=DiffusionParallelConfig(data_parallel_size=2, diffusion_dp_mode="cross_engine"),
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        },
    )
    pipe = _pipeline(False)
    pipe.od_config = config
    if omit is not None:
        setattr(pipe, omit, None)
    pipe.weights_sources = [
        DiffusersPipelineLoader.ComponentSource(str(tmp_path), name, None, name + ".")
        for name, _ in pipe.named_children()
    ]
    loader = DiffusersPipelineLoader(LoadConfig(), config)
    monkeypatch.setattr(loader, "_init_from_load_format", lambda *args, **kwargs: pipe)
    monkeypatch.setattr(loader, "load_weights", lambda *args, **kwargs: pytest.fail("ordinary load must not start"))
    # Each 960-byte block has two 512-byte aligned shards. Per expert,
    # two blocks and a private 32-byte modulation table. VAE costs 64
    # bytes per worker. Only two block temporaries can coexist.
    per_worker = 64 + len(pipe.weights_sources) * (2 * 512 + 32) + 2 * 960
    limit = 2**30 + 2 * per_worker
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH", str(tmp_path / "guard.lock"))
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_MULTIPLIER", "1")
    monkeypatch.setenv("VLLM_OMNI_HOST_MEMORY_GUARD_RESERVE_GIB", "1")
    monkeypatch.setattr(guard, "_read_available_memory_bytes", lambda: limit)
    with guard.host_memory_guard(tmp_path, 2, config=config) as budget:
        assert budget is not None
        config._host_memory_budget = budget
        assert loader.load_model(load_device="cpu") is pipe
        plan = loader.take_host_weight_plan()
        assert plan is not None and plan.planned_source_prefixes == {s.prefix for s in pipe.weights_sources}
        with pytest.raises(MemoryError, match="ordinary loading"):
            _admit_host_weight_plan(budget, pipe, config, None)
        # Fallback charges only active experts, each at the full source size.
        full = 64 + sum(budget.dit_bytes[s.subfolder] for s in pipe.weights_sources)
        exact = replace(budget, available_bytes=2**30 + 2 * full)
        _admit_host_weight_plan(exact, pipe, config, None)
        with pytest.raises(MemoryError, match="ordinary loading"):
            _admit_host_weight_plan(replace(exact, available_bytes=exact.available_bytes - 1), pipe, config, None)
        # Padded and private costs are required even when every binding succeeds.
        limit -= 1
    with guard.host_memory_guard(tmp_path, 2, config=config) as budget:
        config._host_memory_budget = budget
        with pytest.raises(MemoryError, match="verified DLO"):
            loader.load_model(load_device="cpu")
        # The fallback check runs inside the loader before touching any weights.
        pipe.weights_sources[0].weight_name_patterns = ("*.ignored",)
        with pytest.raises(MemoryError, match="ordinary loading"):
            loader.load_model(load_device="cpu")
