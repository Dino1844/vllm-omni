# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small, deterministic DLO pipelines for ring and distributed forward tests."""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import denoise_loop, set_forward_context
from vllm_omni.diffusion.offloader.config import (
    TEXT_ENCODER_COMPONENT,
)
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan


class TinyBlock(nn.Module):
    def __init__(self, dim: int, seed_offset: float) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        with torch.no_grad():
            self.proj.weight.mul_(0.1).add_(seed_offset * 0.01)
            self.proj.bias.fill_(seed_offset * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.proj(self.norm(x)))


class _TinySubmoduleBlock(nn.Module):
    def __init__(self, dim: int, index: int) -> None:
        super().__init__()
        self.adaln_proj = nn.Linear(dim, dim)
        self.attn = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.norm = nn.LayerNorm(dim)
        with torch.no_grad():
            for param in self.parameters():
                param.mul_(0.05).add_(index * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.attn(self.adaln_proj(self.norm(x))))


class TinyTextEmbedder(nn.Module):
    def __init__(self, dim: int, num_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock(dim, seed_offset=10.0 + i) for i in range(num_blocks)])

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            text = block(text)
        return text


class _TinyTextEncoder(nn.Module):
    def __init__(self, dim: int, num_layers: int = 3) -> None:
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([TinyBlock(dim, seed_offset=20.0 + i) for i in range(num_layers)])
        self.final_proj = nn.Linear(dim, dim)

    def forward(self, prompt_vec: torch.Tensor) -> torch.Tensor:
        x = prompt_vec
        for layer in self.language_model.layers:
            x = layer(x)
        return self.final_proj(x)


class TinyTransformer(nn.Module):
    _layerwise_offload_blocks_attrs = ["blocks"]

    def __init__(self, dim: int = 8, num_blocks: int = 4, *, with_text_embedder: bool = False) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([TinyBlock(dim, seed_offset=float(i)) for i in range(num_blocks)])
        self.out_proj = nn.Linear(dim, dim)
        self.text_embedder = TinyTextEmbedder(dim, num_blocks=2) if with_text_embedder else None

    def forward(
        self,
        x: torch.Tensor,
        *,
        text_cond: torch.Tensor | None = None,
        cond_cache: dict[str, torch.Tensor] | None = None,
        indices: list[int] | None = None,
    ) -> torch.Tensor:
        h = self.in_proj(x)
        if self.text_embedder is not None and text_cond is not None:
            if cond_cache is not None and "text" in cond_cache:
                refined = cond_cache["text"]
            else:
                refined = self.text_embedder(text_cond)
                if cond_cache is not None:
                    cond_cache["text"] = refined
            h = h + 0.25 * refined
        elif text_cond is not None:
            h = h + 0.25 * text_cond
        order = range(len(self.blocks)) if indices is None else indices
        for idx in order:
            h = self.blocks[idx](h)
        return self.out_proj(h)


class TinySubmoduleDiT(nn.Module):
    _layerwise_offload_blocks_attrs = ["blocks"]

    def __init__(self, dim: int = 8, num_blocks: int = 3) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinySubmoduleBlock(dim, index=i) for i in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class RequestOnlyDLOPipeline(nn.Module):
    """Pure request-mode pipeline with zero step-execution methods."""

    independent_dp_backends = frozenset({"dlo"})

    _dit_modules = ["transformer"]
    _encoder_modules = ["text_encoder"]
    _vae_modules = ["vae"]

    def __init__(
        self,
        *,
        dim: int = 8,
        num_blocks: int = 4,
        with_text_embedder: bool = False,
        with_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.transformer = TinyTransformer(dim=dim, num_blocks=num_blocks, with_text_embedder=with_text_embedder)
        if with_encoder:
            self.text_encoder = _TinyTextEncoder(dim=dim, num_layers=3)
        self.vae = nn.Sequential(nn.Linear(dim, dim), nn.Tanh())
        self._offload_plan = OffloadPlan(
            block_attrs={"transformer": ("blocks",)},
            offload_submodules={"text_embedder": "blocks"} if with_text_embedder else {},
            encoder_component_types={"text_encoder": TEXT_ENCODER_COMPONENT} if with_encoder else {},
            encoder_block_attrs={"text_encoder": ("language_model.layers",)} if with_encoder else {},
            encoder_dlo_weight_replication=frozenset({"text_encoder"}) if with_encoder else frozenset(),
        )

    def run_request(
        self,
        prompt: torch.Tensor,
        latent: torch.Tensor,
        *,
        num_steps: int,
        encode_delay_s: float = 0.0,
        decode_delay_s: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "text_encoder"):
            if encode_delay_s > 0:
                time.sleep(encode_delay_s)
            cond = self.text_encoder(prompt)
        else:
            cond = prompt
        cond_cache: dict[str, torch.Tensor] = {}
        x = latent
        with set_forward_context(vllm_config=None, omni_diffusion_config=None), denoise_loop():
            for _ in range(num_steps):
                x = x + 0.1 * self.transformer(x, text_cond=cond, cond_cache=cond_cache)
        if decode_delay_s > 0:
            time.sleep(decode_delay_s)
        decoded = self.vae(x)
        return cond, decoded


def dlo_config(mode="cross_engine"):
    return OmniDiffusionConfig(
        enable_distributed_layerwise_offload=True,
        parallel_config=DiffusionParallelConfig(diffusion_dp_mode=mode, data_parallel_size=2),
        enforce_eager=True,
        max_num_seqs=1,
        step_execution=False,
        distributed_executor_backend="mp",
        dlo_chunk_size_mb=64,
        pin_cpu_memory=False,
    )
