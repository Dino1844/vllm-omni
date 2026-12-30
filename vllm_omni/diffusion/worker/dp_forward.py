# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Install one complete set of request hooks and matching assistance operations."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial, wraps
from threading import get_ident
from typing import TYPE_CHECKING, Any

from vllm_omni.diffusion.data import shared_dp_backend
from vllm_omni.diffusion.distributed.cohort_control import validate_cohort_layout
from vllm_omni.diffusion.hooks.component import ForwardOrder, install_dp_forward_hooks
from vllm_omni.diffusion.models.interface import validate_independent_dp_backend
from vllm_omni.diffusion.offloader.module_collector import ModuleDiscovery

if TYPE_CHECKING:
    from torch import nn

    from vllm_omni.diffusion.distributed.group_coordinator import DataParallelGroupCoordinator
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

Claim = Callable[[], AbstractContextManager[None]]
Scope = Callable[[Claim], AbstractContextManager[None]]


@contextmanager
def _ep_request(pipeline: nn.Module, decoder_request: Scope, traverse: Claim, claim: Claim) -> Iterator[None]:
    """Claim the call before the pipeline installs vLLM's process-wide context."""
    forward_call = pipeline.forward_call
    owner = get_ident()

    @wraps(forward_call)
    def shared_call(*args: Any, **kwargs: Any) -> Any:
        if get_ident() != owner:
            raise RuntimeError("Unregistered entry to shared EP forward")
        # Require exactly one expert traversal per grant, including when the
        # pipeline skips the decoder or tries to call it twice.
        with claim(), traverse():
            return forward_call(*args, **kwargs)

    # Keep the decoder's ownership and stream hooks without a second vote.
    with decoder_request(nullcontext), ExitStack() as guards:
        if "forward_call" in vars(pipeline):
            guards.callback(setattr, pipeline, "forward_call", forward_call)
        else:
            guards.callback(delattr, pipeline, "forward_call")
        pipeline.forward_call = shared_call
        yield


@dataclass(frozen=True)
class DPForwardBinding:
    roots: tuple[tuple[Scope, Callable[[], None]], ...]
    _guards: ExitStack

    @contextmanager
    def request(self, participate: Callable[[int], AbstractContextManager[None]]) -> Iterator[None]:
        with ExitStack() as scopes:
            for index, (request, _) in enumerate(self.roots, start=1):
                scopes.enter_context(request(partial(participate, index)))
            yield

    def assist(self, index: int) -> None:
        self.roots[index - 1][1]()

    def close(self) -> None:
        self._guards.close()


def bind_dp_forward(
    runner: DiffusionModelRunner, group: DataParallelGroupCoordinator, generation: int, stream: Any | None
) -> DPForwardBinding:
    pipeline = runner.pipeline
    if pipeline is None:
        raise RuntimeError("Cannot bind DP forward before loading the pipeline")
    modules = ModuleDiscovery.discover(pipeline)
    kind = shared_dp_backend(runner.od_config)
    if not modules.dits or (kind != "dlo" and len(modules.dits) != 1):
        raise ValueError(f"cross_engine requires exactly one DiT or decoder for {kind}, found {modules.dit_names}")
    validate_independent_dp_backend(type(pipeline), kind)
    roots: list[tuple[Scope, Callable[[], None]]] = []
    layouts = []
    with ExitStack() as guards:
        runner._install_private_cancellation_hooks(modules.encoders, guards)
        for i, root in enumerate(modules.dits):
            if root in modules.encoders or root in modules.vaes:
                raise ValueError("cross_engine requires rank-local encoders and VAEs separate from the shared root")
            layout: object
            check_forward: Claim
            assist: Callable[[], None]
            if kind == "dlo":
                backend = runner.offload_backend
                if backend is None:
                    raise RuntimeError("Independent DLO requires an enabled offload backend")
                layout = backend.bind_dit_ring(root, group.ranks, guards)
                check_forward = partial(backend.dit_forward, i)
                assist = partial(backend.prefetch_dit, i)
            elif kind == "hsdp":
                from vllm_omni.diffusion.distributed.hsdp import register_hsdp_assist

                check_forward, layout = register_hsdp_assist(pipeline, root, group.ranks, guards)
                assist = root._hsdp_assist
            elif kind == "ep":
                from vllm_omni.diffusion.layers.fused_moe import (
                    check_expert_forward,
                    prepare_expert_inputs,
                    run_empty_experts,
                )

                inputs, layout = prepare_expert_inputs(pipeline, root, group)
                order = ForwardOrder(list(inputs))
                order.install(guards)
                check_forward = partial(check_expert_forward, order, inputs)
                assist = partial(run_empty_experts, order, inputs, runner.vllm_config)
            else:
                raise RuntimeError("No shared backend for this replica")
            if kind == "ep" and callable(getattr(pipeline, "forward_call", None)):
                decoder_request = install_dp_forward_hooks(root, guards, stream, nullcontext)
                request: Scope = partial(_ep_request, pipeline, decoder_request, check_forward)
            else:
                request = install_dp_forward_hooks(root, guards, stream, check_forward)
            roots.append((request, assist))
            layouts.append((modules.dit_names[i], layout))
        validate_cohort_layout(group.cpu_group, generation, (kind, layouts))
        return DPForwardBinding(tuple(roots), guards.pop_all())
