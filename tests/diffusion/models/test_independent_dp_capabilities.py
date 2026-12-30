# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.forward_context import denoise_loop, get_forward_context, set_forward_context
from vllm_omni.diffusion.models.hunyuan_image3.pipeline_hunyuan_image3 import HunyuanImage3Pipeline
from vllm_omni.diffusion.models.qwen_image.cfg_parallel import QwenImageCFGParallelMixin
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("pipeline", "backends"),
    [
        (Wan22Pipeline, frozenset({"dlo"})),
        (QwenImagePipeline, frozenset({"dlo", "hsdp"})),
        (HunyuanImage3Pipeline, frozenset({"ep"})),
    ],
)
def test_model_adapters_declare_independent_dp_backends(pipeline, backends):
    assert pipeline.independent_dp_backends == backends


def test_denoise_loop_env_kill_switch(monkeypatch):
    with set_forward_context(vllm_config=None, omni_diffusion_config=None):
        ctx = get_forward_context()
        monkeypatch.setenv("VLLM_OMNI_DP_DENOISE_LOOP", "0")
        with denoise_loop():
            assert ctx.denoise_scope is None
        monkeypatch.setenv("VLLM_OMNI_DP_DENOISE_LOOP", "1")
        with denoise_loop():
            assert ctx.denoise_scope is not None
        assert ctx.denoise_scope is None


def test_qwen_diffuse_arms_denoise_loop():
    observed_scopes: list[object] = []

    class _DummyQwen(QwenImageCFGParallelMixin):
        def __init__(self):
            self.interrupt = False
            self.scheduler = SimpleNamespace(set_begin_index=lambda _: None)

        def progress_bar(self, total=None):
            del total
            return nullcontext(SimpleNamespace(update=lambda: None))

        def predict_noise_maybe_with_cfg(self, *args, **kwargs):
            del args, kwargs
            observed_scopes.append(get_forward_context().denoise_scope)
            return torch.zeros(1, 4, 4)

        def scheduler_step_maybe_with_cfg(self, noise_pred, t, latents, do_true_cfg):
            del noise_pred, t, do_true_cfg
            return latents

    pipe = _DummyQwen()
    latents = torch.zeros(1, 4, 4)
    timesteps = torch.tensor([1000.0, 500.0])
    with set_forward_context(vllm_config=None, omni_diffusion_config=None):
        pipe.diffuse(
            prompt_embeds=torch.zeros(1, 2, 4),
            prompt_embeds_mask=torch.ones(1, 2),
            negative_prompt_embeds=None,
            negative_prompt_embeds_mask=None,
            latents=latents,
            img_shapes=[[(1, 2, 2)]],
            txt_seq_lens=[2],
            negative_txt_seq_lens=None,
            timesteps=timesteps,
            do_true_cfg=False,
            guidance=None,
            true_cfg_scale=1.0,
        )
        assert get_forward_context().denoise_scope is None
    assert len(observed_scopes) == 2
    assert observed_scopes[0] is not None and observed_scopes[0] is observed_scopes[1]


def test_wan22_diffuse_arms_denoise_loop():
    observed_scopes: list[object] = []
    pipe = object.__new__(Wan22Pipeline)
    pipe.is_dmd = False
    pipe.expand_timesteps = False
    pipe.transformer = object()
    pipe.transformer_2 = None
    pipe.progress_bar = lambda total=None: nullcontext(SimpleNamespace(update=lambda: None))
    pipe.record_denoise_step = lambda *a, **k: None

    def _predict(*args, **kwargs):
        del args, kwargs
        observed_scopes.append(get_forward_context().denoise_scope)
        return torch.zeros(1, 4, 1, 2, 2)

    pipe.predict_noise_maybe_with_cfg = _predict
    pipe.scheduler_step_maybe_with_cfg = lambda noise_pred, t, latents, do_true_cfg: latents

    with set_forward_context(vllm_config=None, omni_diffusion_config=None):
        pipe.diffuse(
            latents=torch.zeros(1, 4, 1, 2, 2),
            timesteps=torch.tensor([900.0, 450.0]),
            prompt_embeds=torch.zeros(1, 2, 4),
            negative_prompt_embeds=None,
            guidance_low=1.0,
            guidance_high=1.0,
            boundary_timestep=None,
            dtype=torch.float32,
            attention_kwargs={},
        )
        assert get_forward_context().denoise_scope is None
    assert len(observed_scopes) == 2
    assert observed_scopes[0] is not None and observed_scopes[0] is observed_scopes[1]


@pytest.mark.parametrize("mode", ["continuous", "callback", "tea_cache"])
def test_hunyuan_denoise_scope_ends_before_decode(mode, monkeypatch):
    from diffusers import FlowMatchEulerDiscreteScheduler

    from vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_transformer import HunyuanImage3Text2ImagePipeline

    monkeypatch.setenv("VLLM_OMNI_DP_DENOISE_LOOP", "1")
    scopes = []
    callbacks = []

    class Decoder(torch.nn.Module):
        device = torch.device("cpu")
        config = SimpleNamespace(vae_downsample_factor=1, vae={"latent_channels": 1})
        generation_config = None

        def _prepare_attention_mask_for_generation(self, *args, **kwargs):
            return torch.ones(1, 1, 1, 1)

        def prepare_inputs_for_generation(self, input_ids, images, **kwargs):
            return {"images": images}

        def forward_call(self, images, first_step):
            scopes.append(get_forward_context().denoise_scope)
            return {"diffusion_prediction": torch.zeros_like(images)}

        def _update_model_kwargs_for_generation(self, output, model_kwargs):
            return model_kwargs

    class VAE(torch.nn.Module):
        config = SimpleNamespace()
        device = torch.device("cpu")

        def decode(self, latents, **kwargs):
            assert get_forward_context().denoise_scope is None
            return (latents,)

    def callback(pipeline, i, t, values):
        assert get_forward_context().denoise_scope is None
        callbacks.append(i)
        return values

    model = Decoder()
    if mode == "tea_cache":
        model._tea_cache_config = SimpleNamespace(coefficients=[0.0], rel_l1_thresh=1.0)
        model.time_embed = torch.nn.Identity()
    pipeline = HunyuanImage3Text2ImagePipeline(model, FlowMatchEulerDiscreteScheduler(), VAE())
    with set_forward_context(None, None):
        (image,) = pipeline(
            batch_size=1,
            image_size=[4, 4],
            num_inference_steps=3,
            guidance_scale=1.0,
            latents=torch.ones(1, 1, 4, 4),
            callback_on_step_end=callback if mode == "callback" else None,
            model_kwargs={"input_ids": torch.ones(1, 1, dtype=torch.long)},
            return_dict=False,
        )
        assert get_forward_context().denoise_scope is None
    assert torch.equal(image, torch.ones_like(image))
    assert callbacks == ([0, 1, 2] if mode == "callback" else [])
    if mode == "continuous":
        assert len(scopes) == 3 and scopes[0] is not None and all(scope is scopes[0] for scope in scopes)
    else:
        assert scopes == [None] * (1 if mode == "tea_cache" else 3)
