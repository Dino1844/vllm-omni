# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
import vllm.distributed.parallel_state as _vllm_ps
import vllm.forward_context as _vllm_fc
from torch import nn
from vllm.config import VllmConfig

from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.distributed.group_coordinator import DataParallelGroupCoordinator
    from vllm_omni.diffusion.hooks.component import ForwardOrder


def _set_forward_context_num_tokens(num_tokens: int) -> None:
    """Set num_tokens on the vLLM ForwardContext for MoE routing.

    After the rebase to vLLM 0.18.0, FusedMoE expects
    ForwardContext.num_tokens to be set. Without it, MoE expert
    routing may produce incorrect results (silent correctness bug).
    """
    if not _vllm_fc.is_forward_context_available():
        return
    forward_context = _vllm_fc.get_forward_context()
    forward_context.num_tokens = num_tokens
    if not hasattr(forward_context, "in_profile_run"):
        forward_context.in_profile_run = False


def _set_forward_context_dp_metadata(num_tokens: int) -> None:
    """Populate vLLM MoE DP token metadata for diffusion-only DP mappings."""
    if not _vllm_fc.is_forward_context_available():
        return
    forward_context = _vllm_fc.get_forward_context()
    if getattr(forward_context, "dp_metadata", None) is not None:
        return

    dp_group = getattr(_vllm_ps, "_DP", None)
    if dp_group is None or getattr(dp_group, "world_size", 1) <= 1:
        return

    with torch.inference_mode(False):
        local = torch.tensor([num_tokens], dtype=torch.int64, device="cpu")
        counts = torch.empty(dp_group.world_size, dtype=torch.int64, device="cpu")
        all_gather_single = getattr(torch.distributed, "all_gather_single", None)
        if all_gather_single is not None:
            all_gather_single(counts, local, group=dp_group.cpu_group)
        else:
            torch.distributed.all_gather_into_tensor(counts, local, group=dp_group.cpu_group)
    forward_context.dp_metadata = _vllm_fc.DPMetadata(counts)


class FusedMoE:
    """Build a platform diffusion MoE runner, falling back to the vLLM factory.

    Return the module directly so model weight loaders see routed expert parameters
    at the same paths on every platform. Native vLLM runners require context hooks.
    """

    def __new__(cls, *, prefix: str = "", **kwargs: Any) -> Any:
        runner = current_omni_platform.create_diffusion_fused_moe(prefix=prefix, **kwargs)
        if runner is not None:
            return runner
        current_omni_platform.prepare_diffusion_op_runtime("fused_moe")
        use_dp_metadata = kwargs.get("dp_size") != 1

        # Current vLLM FusedMoE handles output reduction internally.
        kwargs.pop("reduce_results", None)
        # FusedMoE is now a factory function; call it to get a MoERunner.
        from vllm.model_executor.layers.fused_moe import FusedMoEFactory as _FusedMoE

        moe_runner = _FusedMoE(prefix=prefix, **kwargs)

        # Set ForwardContext.num_tokens before each forward. After the rebase to
        # vLLM 0.18.0 FusedMoE requires this; without it MoE routing is silently
        # incorrect. Previously done in the wrapper's forward(); now a pre-hook
        # on the runner so we can return the runner directly.
        def _num_tokens_pre_hook(module: Any, args: Any, kwargs: Any) -> None:
            hidden_states = kwargs.get("hidden_states")
            if hidden_states is None and args:
                hidden_states = args[0]
            if hidden_states is not None:
                _set_forward_context_num_tokens(hidden_states.shape[0])
                if use_dp_metadata:
                    _set_forward_context_dp_metadata(hidden_states.shape[0])

        moe_runner.register_forward_pre_hook(_num_tokens_pre_hook, with_kwargs=True)
        current_omni_platform.register_additional_diffusion_fused_moe_hooks(moe_runner)

        return moe_runner

    @staticmethod
    def make_expert_params_mapping(
        model: Any,
        ckpt_gate_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_up_proj_name: str,
        num_experts: int,
        num_redundant_experts: int = 0,
    ) -> list[tuple[str, str, int, str]]:
        """Delegate to the upstream standalone function.

        Upstream vLLM refactored ``FusedMoE`` from a class (which had
        ``make_expert_params_mapping`` as a classmethod) to a factory
        function.  The method was moved to a standalone function
        ``fused_moe_make_expert_params_mapping`` in
        ``vllm.model_executor.layers.fused_moe``.
        """
        from vllm.model_executor.layers.fused_moe import (
            fused_moe_make_expert_params_mapping,
        )

        return fused_moe_make_expert_params_mapping(
            model,
            ckpt_gate_proj_name=ckpt_gate_proj_name,
            ckpt_down_proj_name=ckpt_down_proj_name,
            ckpt_up_proj_name=ckpt_up_proj_name,
            num_experts=num_experts,
            num_redundant_experts=num_redundant_experts,
        )


def prepare_expert_inputs(
    pipeline: nn.Module, decoder: nn.Module, group: "DataParallelGroupCoordinator"
) -> tuple[dict[nn.Module, tuple[torch.Tensor, torch.Tensor]], object]:
    """Validate the native EP layout and allocate zero-row inputs in decoder order."""
    from vllm.model_executor.layers.fused_moe.expert_map_manager import determine_expert_map
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    if getattr(decoder, "quant_config", None) is not None:
        raise ValueError("Independent EP currently requires an unquantized decoder")
    dp = _vllm_ps.get_dp_group()
    ep = _vllm_ps.get_ep_group()
    if dp.cpu_group is group.cpu_group:
        raise ValueError("MoE token counts and DP participation require distinct CPU groups")
    if list(dp.ranks) != list(ep.ranks) or list(dp.ranks) != list(group.ranks):
        raise ValueError("Independent EP requires identical Omni DP, vLLM DP and EP rank order")
    inputs: dict[nn.Module, tuple[torch.Tensor, torch.Tensor]] = {}
    if "get_expert_layers" in vars(type(pipeline)):
        layers = pipeline.get_expert_layers()
    else:
        layers = [
            (block.experts, block.gate.weight.dtype)
            for block in decoder.modules()
            if isinstance(getattr(block, "experts", None), MoERunner)
            and isinstance(getattr(getattr(block, "gate", None), "weight", None), torch.Tensor)
        ]
    paths = {module: name for name, module in decoder.named_modules()}
    installed = {m for m in pipeline.modules() if isinstance(m, MoERunner)}
    if (
        not installed
        or len(installed) != len(layers)
        or installed != {runner for runner, _ in layers}
        or not installed.issubset(paths)
    ):
        raise ValueError(
            f"Independent EP must cover each native MoE runner once inside the decoder "
            f"({len(layers)} declared, {len(installed)} installed)"
        )
    for runner, gate_dtype in layers:
        moe = runner.moe_config
        parallel = moe.moe_parallel_config
        if (
            not parallel.use_ep
            or parallel.is_sequence_parallel
            or parallel.enable_eplb
            or parallel.all2all_backend != "allgather_reducescatter"
            or parallel.dp_size != dp.world_size
            or parallel.ep_size != ep.world_size
            or parallel.dp_rank != dp.rank_in_group
            or parallel.ep_rank != ep.rank_in_group
            or moe.num_local_experts * ep.world_size != moe.num_experts
        ):
            raise ValueError("Independent EP requires static, even expert shards over the full AG/RS group")
        experts = runner.routed_experts
        _, expected_map, _ = determine_expert_map(
            ep.world_size, ep.rank_in_group, moe.num_experts, experts.expert_placement_strategy
        )
        installed_map = experts.expert_map
        if installed_map is None or expected_map is None or not torch.equal(installed_map.cpu(), expected_map.cpu()):
            raise ValueError("Installed expert placement differs from the vLLM EP group")
        hidden_size = moe.hidden_dim_unpadded or moe.hidden_dim
        device = next(runner.parameters()).device
        inputs[runner] = (
            torch.empty((0, hidden_size), device=device, dtype=moe.in_dtype),
            torch.empty((0, moe.num_experts), device=device, dtype=gate_dtype),
        )

    layout = [
        (
            paths[runner],
            hidden.shape[1],
            str(hidden.dtype),
            logits.shape[1],
            str(logits.dtype),
            runner.moe_config.experts_per_token,
            runner.moe_config.num_local_experts,
            runner.routed_experts.expert_placement_strategy,
        )
        for runner, (hidden, logits) in inputs.items()
    ]

    return inputs, layout


@contextmanager
def check_expert_forward(
    order: "ForwardOrder", inputs: dict[nn.Module, tuple[torch.Tensor, torch.Tensor]]
) -> Iterator[None]:
    rows = None

    def check_input(index: int, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        nonlocal rows
        hidden = args[0] if args else kwargs["hidden_states"]
        logits = args[1] if len(args) > 1 else kwargs["router_logits"]
        if rows is None:
            rows = hidden.shape[0]
        for tensor, spec in zip((hidden, logits), inputs[order.modules[index]], strict=True):
            if (
                rows is None
                or tensor.shape != (rows, spec.shape[1])
                or tensor.dtype != spec.dtype
                or tensor.device != spec.device
            ):
                raise RuntimeError(f"MoE input layout changed at layer {index}")

    with order.traverse(check_input):
        yield


def run_empty_experts(
    order: "ForwardOrder", inputs: dict[nn.Module, tuple[torch.Tensor, torch.Tensor]], config: VllmConfig
) -> None:
    """Dispatch peer tokens to local experts and combine results through vLLM."""
    # The independent-EP warmup deliberately sends zero rows to every rank.
    # Passing the token count still matters because vLLM's native MoE runner
    # requires DPMetadata before its all-to-all dispatch.  Without it the
    # startup warmup reaches ``all2all._get_sizes`` with no metadata and the
    # whole cohort is torn down before the first real request.
    with order.traverse(), _vllm_fc.set_forward_context(None, config, num_tokens=0):
        for runner, (hidden, logits) in inputs.items():
            runner(hidden_states=hidden, router_logits=logits)
