# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Install one complete set of request hooks and matching assistance operations."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm_omni.diffusion.data import shared_dp_backend
from vllm_omni.diffusion.distributed.cohort_control import validate_cohort_layout
from vllm_omni.diffusion.hooks.component import ForwardOrder, install_dp_forward_hooks
from vllm_omni.diffusion.offloader.module_collector import ModuleDiscovery

if TYPE_CHECKING:
    from vllm_omni.diffusion.distributed.group_coordinator import DataParallelGroupCoordinator
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

Claim = Callable[[], AbstractContextManager[None]]
Scope = Callable[[Claim], AbstractContextManager[None]]


@dataclass(frozen=True)
class BoundDPForward:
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
) -> BoundDPForward:
    pipeline = runner.pipeline
    if pipeline is None:
        raise RuntimeError("Cannot bind DP forward before loading the pipeline")
    modules = ModuleDiscovery.discover(pipeline)
    kind = shared_dp_backend(runner.od_config)
    if not modules.dits or (kind != "dlo" and len(modules.dits) != 1):
        raise ValueError(f"cross_engine requires exactly one DiT or decoder for {kind}, found {modules.dit_names}")
    if getattr(runner.od_config, "cache_backend", None) == "step_cache" and type(pipeline).__name__ != "Wan22Pipeline":
        raise ValueError("Independent step_cache requires a Wan22Pipeline")
    # Structural discovery cannot prove isolation of prompts, CFG branches or KV.
    # Subclasses must explicitly confirm that they keep all three request-local.
    if kind not in vars(type(pipeline)).get("independent_dp_backends", ()):
        raise ValueError(f"{type(pipeline).__name__} does not declare support for independent {kind} forwards")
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
            roots.append((install_dp_forward_hooks(root, guards, stream, check_forward), assist))
            layouts.append((modules.dit_names[i], layout))
        validate_cohort_layout(group.cpu_group, generation, (kind, layouts))
        return BoundDPForward(tuple(roots), guards.pop_all())
