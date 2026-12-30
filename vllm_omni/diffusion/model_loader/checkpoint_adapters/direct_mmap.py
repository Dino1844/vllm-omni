# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Loader-side adapters for proven direct-checkpoint mmap layouts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import regex as re
import torch
from torch import nn


@dataclass(frozen=True)
class DirectMmapTensorPolicy:
    """Loader-owned proof for one tensor's direct mmap behavior.

    ``transform`` maps one checkpoint tensor to one runtime tensor.
    ``fused_sources`` instead declares that the runtime tensor is fused from
    several checkpoint slices named by these checkpoint sub-suffixes, in the
    order ``fuse`` consumes them; the two are mutually exclusive.
    """

    allow_custom_loader: bool = False
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None
    fused_sources: tuple[str, ...] | None = None
    fuse: Callable[[Sequence[torch.Tensor]], torch.Tensor] | None = None
    # Per-source shapes, ordered like ``fused_sources``. When present, the plan
    # rejects a checkpoint whose slices individually have the wrong shape even
    # if their concatenation matches the runtime tensor (for example 3/3/2 rows
    # for a Q/K/V that expects 4/2/2).
    expected_shapes: tuple[tuple[int, ...], ...] | None = None


class DirectMmapAdapter(Protocol):
    def policy_for(
        self,
        runtime_name: str,
        target: torch.Tensor,
    ) -> DirectMmapTensorPolicy | None: ...


class _MiniMaxH3DirectMmapAdapter:
    """TP1 runtime-layout contract already enforced by MiniMax-H3's loader."""

    # The text encoder builds ``qkv_proj``/``gate_up_proj`` by concatenating
    # checkpoint slices along dim 0, so those runtime tensors are fused from
    # several entries instead of being an mmap view of one entry.
    _ENCODER_QKV = re.compile(r"^text_encoder\.text_model\.layers\.\d+\.self_attn\.qkv_proj\.weight$")
    _ENCODER_GATE_UP = re.compile(r"^text_encoder\.text_model\.layers\.\d+\.mlp\.gate_up_proj\.weight$")

    def __init__(self, pipeline: nn.Module) -> None:
        self.pipeline = pipeline

    def policy_for(
        self,
        runtime_name: str,
        target: torch.Tensor,
    ) -> DirectMmapTensorPolicy:
        if self._ENCODER_QKV.match(runtime_name):
            qkv_expected: tuple[tuple[int, ...], ...] | None = None
            try:
                attention = self.pipeline.get_submodule(runtime_name[: -len(".qkv_proj.weight")])
            except (AttributeError, KeyError):
                attention = None
            heads = getattr(attention, "num_heads", None)
            kv_heads = getattr(attention, "num_kv_heads", None)
            head_dim = getattr(attention, "head_dim", None)
            if heads is not None and kv_heads is not None and head_dim is not None and target.dim() >= 2:
                hidden = int(target.shape[1])
                qkv_expected = (
                    (int(heads) * int(head_dim), hidden),
                    (int(kv_heads) * int(head_dim), hidden),
                    (int(kv_heads) * int(head_dim), hidden),
                )
            return DirectMmapTensorPolicy(
                allow_custom_loader=True,
                fused_sources=("q_proj", "k_proj", "v_proj"),
                fuse=_fuse_rows,
                expected_shapes=qkv_expected,
            )
        if self._ENCODER_GATE_UP.match(runtime_name):
            rows = int(target.shape[0]) if target.dim() >= 1 else 0
            gate_expected: tuple[tuple[int, ...], ...] | None = None
            if rows % 2 == 0 and rows and target.dim() >= 2:
                half = rows // 2
                hidden = int(target.shape[1])
                gate_expected = ((half, hidden), (half, hidden))
            return DirectMmapTensorPolicy(
                allow_custom_loader=True,
                fused_sources=("gate_proj", "up_proj"),
                fuse=_fuse_rows,
                expected_shapes=gate_expected,
            )
        transform = None
        suffix = ".qkv_proj.weight"
        if runtime_name.endswith(suffix):
            from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
                MiniMaxH3Attention,
                _reorder_grouped_qkv_to_qkv,
            )

            attention_path = runtime_name[: -len(suffix)]
            attention = self.pipeline.get_submodule(attention_path)
            if not isinstance(attention, MiniMaxH3Attention):
                raise ValueError(
                    f"MiniMax-H3 direct-mmap adapter expected attention at {attention_path!r}, "
                    f"got {type(attention).__name__}"
                )
            transform = partial(
                _reorder_grouped_qkv_to_qkv,
                num_query_groups=attention.total_num_heads,
                heads_per_group=1,
                head_dim=attention.head_dim,
            )
        return DirectMmapTensorPolicy(
            allow_custom_loader=True,
            transform=transform,
        )


def _fuse_rows(slices: Sequence[torch.Tensor]) -> torch.Tensor:
    """Concatenate checkpoint slices in projection order."""
    return torch.cat(tuple(slices), dim=0)


def _cast_dense_weight(tensor: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    if tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"unsupported dense checkpoint dtype {tensor.dtype}")
    return tensor.to(dtype=dtype)


def _pack_dense_qkv(slices: Sequence[torch.Tensor], *, dtype: torch.dtype) -> torch.Tensor:
    return _fuse_rows([_cast_dense_weight(tensor, dtype=dtype) for tensor in slices])


class _DenseDiTAdapter:
    """TP1 copies and equal-width QKV projections in Qwen-Image and Wan."""

    def __init__(self, dits: dict[str, nn.Module]) -> None:
        self.dits = dits

    def policy_for(self, runtime_name: str, target: torch.Tensor) -> DirectMmapTensorPolicy | None:
        root, _, local_name = runtime_name.partition(".")
        dit = self.dits.get(root)
        if dit is None or target.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return None
        projection, _, field = local_name.rpartition(".")
        sources = dit.packed_modules_mapping.get(projection.rsplit(".", 1)[-1])
        if sources is not None and field in ("weight", "bias"):
            # Each source must have the right width. Checking the final
            # concatenation alone would accept a shifted Q/K boundary.
            rows, rest = divmod(target.shape[0], len(sources))
            if rest:
                raise ValueError(f"Invalid packed projection shape for {runtime_name}")
            return DirectMmapTensorPolicy(
                allow_custom_loader=True,
                fused_sources=tuple(sources),
                expected_shapes=((rows, *target.shape[1:]),) * len(sources),
                fuse=partial(_pack_dense_qkv, dtype=target.dtype),
            )
        return DirectMmapTensorPolicy(
            allow_custom_loader=True,
            transform=partial(_cast_dense_weight, dtype=target.dtype),
        )


def get_dense_dit_mmap_adapter(
    pipeline: nn.Module, dit_modules: Sequence[tuple[str, nn.Module]]
) -> DirectMmapAdapter | None:
    """Opt in only the dense pipelines whose ordinary loaders use these mappings."""
    if not dit_modules or not all(callable(getattr(dit, "map_checkpoint_weight_name", None)) for _, dit in dit_modules):
        return None

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
    from vllm_omni.diffusion.models.qwen_image.qwen_image_transformer import QwenImageTransformer2DModel
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformer3DModel

    expected = {QwenImagePipeline: QwenImageTransformer2DModel, Wan22Pipeline: WanTransformer3DModel}.get(
        type(pipeline)
    )
    if expected is None or any(type(dit) is not expected for _, dit in dit_modules):
        return None
    config = pipeline.od_config
    if (
        getattr(config, "quantization_config", None) is not None
        or getattr(config.parallel_config, "pipeline_parallel_size", 1) != 1
        or getattr(config, "lora_path", None)
    ):
        return None
    for _, dit in dit_modules:
        for module in dit.modules():
            # Wan's optional VSA gates require its ordinary loader to decide
            # which modules to keep. Offline quantizers also own post-load work.
            method = getattr(module, "quant_method", None)
            if getattr(module, "to_gate_compress", None) is not None or (
                method is not None and type(method) is not UnquantizedLinearMethod
            ):
                return None
    return _DenseDiTAdapter(dict(dit_modules))


class _Cosmos3DirectMmapAdapter:
    """Preserve Cosmos3's existing TP1 direct-mmap load contract."""

    def policy_for(
        self,
        runtime_name: str,
        target: torch.Tensor,
    ) -> DirectMmapTensorPolicy:
        del runtime_name, target
        # Cosmos3 has no packed module mapping or TP1 semantic transform after
        # its checkpoint-key remap. Its custom vLLM loaders reduce to exact
        # copies at TP1; topology and metadata are checked by plan preflight.
        return DirectMmapTensorPolicy(allow_custom_loader=True)


class _Magi2DirectMmapAdapter:
    """Apply MAGI-2's rank-local MoE-head slices during bounded staging."""

    def policy_for(
        self,
        runtime_name: str,
        target: torch.Tensor,
    ) -> DirectMmapTensorPolicy:
        del runtime_name
        transform = getattr(target, "mmap_weight_transform", None)
        return DirectMmapTensorPolicy(
            transform=transform if callable(transform) else None,
        )


def get_direct_mmap_adapter(pipeline: nn.Module) -> DirectMmapAdapter | None:
    """Return a loader-owned adapter without requiring a pipeline flag."""
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import (
        Magi2PreviewTransformer,
    )

    if any(isinstance(module, Magi2PreviewTransformer) for module in pipeline.modules()):
        return _Magi2DirectMmapAdapter()

    from vllm_omni.diffusion.models.minimax_h3.encoder import (
        MiniMaxH3Qwen3VLEncoder,
    )
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTModel,
    )

    if any(isinstance(module, (MiniMaxH3DiTModel, MiniMaxH3Qwen3VLEncoder)) for module in pipeline.modules()):
        return _MiniMaxH3DirectMmapAdapter(pipeline)

    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import (
        Cosmos3VFMTransformer,
    )

    if any(isinstance(module, Cosmos3VFMTransformer) for module in pipeline.modules()):
        return _Cosmos3DirectMmapAdapter()
    return None


__all__ = [
    "DirectMmapAdapter",
    "DirectMmapTensorPolicy",
    "get_direct_mmap_adapter",
]
