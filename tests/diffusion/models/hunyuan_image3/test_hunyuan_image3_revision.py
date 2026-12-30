# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pipeline initialization preserves checkpoint revision and CUDA VAE policy."""

import pytest
import torch
from transformers import PretrainedConfig

from vllm_omni.diffusion.data import DiffusionKVCacheMode, OmniDiffusionConfig
from vllm_omni.diffusion.models.hunyuan_image3 import pipeline_hunyuan_image3 as pipeline
from vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_tokenizer import TokenizerWrapper

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(params=[("org/model", "commit-a"), ("org/model", None), ("/local/checkpoint", None)])
def checkpoint(request, mocker):
    model, revision = request.param
    config = mocker.Mock(spec=OmniDiffusionConfig)
    config.model = model
    config.revision = revision
    config.weight_sharing = None
    config.diffusion_kv_mode = DiffusionKVCacheMode.PAGED_SCHEDULER
    # Pipeline startup resolves the default attention schedule (subscripts its
    # entries); an unset optional config must be None, not an auto-created Mock.
    config.diffusion_attention_schedule = None
    config.additional_config = {}
    hf_config = PretrainedConfig(vae_downsample_factor=[8, 8], patch_size=2, vae={})
    get_config = mocker.patch.object(pipeline, "get_config", return_value=hf_config)
    generation = mocker.patch.object(pipeline.GenerationConfig, "from_pretrained")
    tokenizer = mocker.patch(
        "vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_tokenizer.AutoTokenizer.from_pretrained"
    )
    return config, get_config, generation, tokenizer


def assert_checkpoint_reads(config, get_config, generation, tokenizer):
    get_config.assert_called_once_with(config.model, trust_remote_code=True, revision=config.revision)
    generation.assert_called_once_with(config.model, revision=config.revision)
    tokenizer.assert_called_once_with(config.model, revision=config.revision)


def test_preprocessor_uses_checkpoint_revision(checkpoint, mocker):
    config, get_config, generation, tokenizer = checkpoint
    mocker.patch.object(pipeline, "HunyuanImage3ImageProcessor")
    assert callable(pipeline.get_hunyuan_image_3_pre_process_func(config))
    assert_checkpoint_reads(config, get_config, generation, tokenizer)


@pytest.mark.parametrize("additional_config", [{}, {"vae_cudnn_benchmark": False}, {"vae_cudnn_benchmark": True}])
@pytest.mark.parametrize("is_cuda", [False, True])
def test_pipeline_uses_checkpoint_revision(checkpoint, mocker, additional_config, is_cuda):
    from vllm_omni.diffusion.models.hunyuan_image3.layers.nvidia.autoencoder_blocks import ResnetBlock

    config, get_config, generation, tokenizer = checkpoint
    config.additional_config = additional_config
    block = ResnetBlock(32, 32)
    block.cudnn_benchmark = True
    vae = torch.nn.Sequential(block, torch.nn.Identity())
    mocker.patch.object(pipeline.current_omni_platform, "is_cuda", return_value=is_cuda)

    # Stop after all checkpoint reads; no GPU model or VAE is constructed.
    class CheckpointReadsCompleteError(Exception):
        pass

    mocker.patch.object(
        pipeline.HunyuanImage3PreTrainedModel,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    mocker.patch.object(pipeline, "HunyuanImage3Model", return_value=torch.nn.Identity())
    mocker.patch(
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan."
        "DistributedAutoencoderKLHunyuan.from_config",
        return_value=vae,
    )
    mocker.patch.object(pipeline, "HunyuanImage3ImageProcessor", side_effect=CheckpointReadsCompleteError)
    model = pipeline.HunyuanImage3Pipeline.__new__(pipeline.HunyuanImage3Pipeline)
    with pytest.raises(CheckpointReadsCompleteError):
        model.__init__(config)
    assert model.weights_sources[0].revision == config.revision
    assert block.cudnn_benchmark is (additional_config.get("vae_cudnn_benchmark", False) if is_cuda else True)
    assert_checkpoint_reads(config, get_config, generation, tokenizer)


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true", [], {}])
def test_pipeline_rejects_invalid_vae_benchmark_before_checkpoint_load(checkpoint, value):
    config, get_config, generation, tokenizer = checkpoint
    config.additional_config = {"vae_cudnn_benchmark": value}
    model = pipeline.HunyuanImage3Pipeline.__new__(pipeline.HunyuanImage3Pipeline)
    with pytest.raises(ValueError, match="vae_cudnn_benchmark must be a boolean"):
        model.__init__(config)
    get_config.assert_not_called()
    generation.assert_not_called()
    tokenizer.assert_not_called()


def test_tokenizer_object_does_not_reload(mocker):
    load = mocker.patch(
        "vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_tokenizer.AutoTokenizer.from_pretrained"
    )
    tokenizer = mocker.Mock()
    assert TokenizerWrapper(tokenizer).tokenizer is tokenizer
    load.assert_not_called()


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_effective_cudnn_benchmark_respects_batch_invariant(monkeypatch, requested, batch_invariant):
    from vllm import envs

    from vllm_omni.diffusion.models.hunyuan_image3.layers.nvidia._cudnn import effective_cudnn_benchmark

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)

    assert effective_cudnn_benchmark(requested) is (requested and not batch_invariant)


def test_cudnn_settings_restores_flags_after_failure():
    from vllm_omni.diffusion.models.hunyuan_image3.layers.nvidia._cudnn import cudnn_settings

    before = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    with pytest.raises(RuntimeError, match="stop inside cuDNN scope"):
        with cudnn_settings(benchmark=not before[0], deterministic=not before[1]):
            raise RuntimeError("stop inside cuDNN scope")

    assert (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) == before


def test_hunyuan_blocks_disable_autotune_in_batch_invariant_mode(monkeypatch):
    from vllm import envs

    from vllm_omni.diffusion.models.hunyuan_image3.layers.nvidia import autoencoder_blocks, transformer_blocks

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    observed: list[bool] = []

    def inspect_group_norm(*args, **kwargs):
        del args, kwargs
        observed.append(torch.backends.cudnn.benchmark)
        raise RuntimeError("stop before the CUDA kernel")

    monkeypatch.setattr(transformer_blocks, "fused_group_norm_silu", inspect_group_norm)
    transformer = transformer_blocks.ResBlock(32, 32, 32)
    with pytest.raises(RuntimeError, match="stop before the CUDA kernel"):
        transformer(torch.zeros(1, 32, 2, 2), torch.zeros(1, 32))

    monkeypatch.setattr(autoencoder_blocks, "fused_group_norm_silu", inspect_group_norm)
    vae = autoencoder_blocks.ResnetBlock(32, 32)
    vae.cudnn_benchmark = True
    with pytest.raises(RuntimeError, match="stop before the CUDA kernel"):
        vae(torch.zeros(1, 32, 2, 2, 2))

    assert observed == [False, False]


def test_hunyuan_declares_dlo_component_contract():
    from vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_transformer import HunyuanImage3Model
    from vllm_omni.diffusion.models.hunyuan_image3.pipeline_hunyuan_image3 import HunyuanImage3Pipeline

    assert HunyuanImage3Model._layerwise_offload_blocks_attrs == ["layers"]
    assert HunyuanImage3Pipeline._resident_modules == ["model.embed_tokens"]


def test_hunyuan_dlo_resident_embedding_is_not_nested_offload_child(tmp_path):
    from torch import nn

    from vllm_omni.diffusion.data import DiffusionParallelConfig
    from vllm_omni.diffusion.offloader.base import OffloadConfig
    from vllm_omni.diffusion.offloader.plan_resolver import resolve_offload_plan

    class Model(nn.Module):
        _layerwise_offload_blocks_attrs = ["layers"]

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])
            self.embed_tokens = nn.Embedding(290943, 4096, device="meta", dtype=torch.bfloat16)

    class Pipeline(nn.Module):
        _dit_modules = ["model"]
        _encoder_modules = ["vision_model"]
        _vae_modules = ["vae"]
        _resident_modules = ["model.embed_tokens"]

        def __init__(self):
            super().__init__()
            self.model = Model()
            self.vision_model = nn.Identity()
            self.vae = nn.Identity()

    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="HunyuanImage3Pipeline",
        enable_distributed_layerwise_offload=True,
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(data_parallel_size=2),
    )
    pipeline = Pipeline()
    plan = resolve_offload_plan(pipeline, OffloadConfig.from_od_config(config))

    assert plan.dits[0].stacks[0].streaming == tuple(pipeline.model.layers)
    assert [item.path for item in plan.residents] == ["model.embed_tokens"]
    assert plan.dits[0].children[0].selected is False


def test_hunyuan_keeps_shared_rope_registered_on_each_attention(monkeypatch):
    from types import SimpleNamespace

    from torch import nn

    from vllm_omni.diffusion.models.hunyuan_image3 import hunyuan_image3_transformer as transformer
    from vllm_omni.diffusion.models.hunyuan_image3.pipeline_hunyuan_image3 import HunyuanImage3Pipeline
    from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
    from vllm_omni.diffusion.offloader.plan_resolver import resolve_offload_plan

    rope = nn.Module()
    rope.register_buffer("cos_sin_cache", torch.ones(8), persistent=False)
    layers = nn.ModuleList([nn.Module() for _ in range(2)])
    for layer in layers:
        layer.self_attn = nn.Module()
        layer.self_attn.rotary_emb = rope

    monkeypatch.setattr(transformer, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        transformer,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(transformer, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(transformer, "make_layers", lambda *args, **kwargs: (0, len(layers), layers))
    config = SimpleNamespace(pad_token_id=0, vocab_size=8, hidden_size=8, num_hidden_layers=2, rms_norm_eps=1e-6)

    model = transformer.HunyuanImage3Model(config)

    assert all(layer.self_attn.rotary_emb is rope for layer in model.layers)
    registrations = {name for name, value in model.named_buffers(remove_duplicate=False) if value is rope.cos_sin_cache}
    assert registrations == {f"layers.{i}.self_attn.rotary_emb.cos_sin_cache" for i in range(len(model.layers))}

    pipeline = HunyuanImage3Pipeline.__new__(HunyuanImage3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.model = model
    pipeline.vision_model = nn.Identity()
    pipeline.vae = nn.Identity()
    plan = resolve_offload_plan(pipeline, OffloadConfig(strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE))

    assert len(plan.tensor_inventory.shared_buffers) == 1
    assert all(not plan.tensor_inventory.owned(layer).buffers for layer in model.layers)
    assert not any("cos_sin_cache" in key for key in model.state_dict())


@pytest.mark.parametrize("enable_ep", [False, True])
def test_hunyuan_moe_uses_replica_local_weights_without_ep(monkeypatch, enable_ep):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from torch import nn

    from vllm_omni.diffusion.models.hunyuan_image3 import hunyuan_image3_transformer as transformer

    monkeypatch.setattr(transformer, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        transformer,
        "get_current_vllm_config",
        lambda: SimpleNamespace(parallel_config=SimpleNamespace(enable_expert_parallel=enable_ep)),
    )
    monkeypatch.setattr(transformer, "ReplicatedLinear", lambda *args, **kwargs: nn.Identity())
    mock = Mock(return_value=nn.Identity())
    monkeypatch.setattr(transformer, "FusedMoE", mock)
    config = SimpleNamespace(
        num_experts=3,
        moe_topk=2,
        hidden_size=8,
        intermediate_size=5,
        moe_intermediate_size=None,
        use_mixed_mlp_moe=0,
    )
    transformer.HunYuanSparseMoeBlock(config)

    assert mock.call_args.kwargs["dp_size"] == (None if enable_ep else 1)
