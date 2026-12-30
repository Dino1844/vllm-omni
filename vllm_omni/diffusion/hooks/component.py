# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PyTorch hooks for a single DiT or decoder called from independent DP requests."""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from threading import get_ident
from typing import Any

import torch.nn as nn

from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available
from vllm_omni.diffusion.utils.torch_utils import record_tensors_on_stream
from vllm_omni.platforms import current_omni_platform

_NON_REQUEST_CONTEXT_FIELDS: frozenset[str] = frozenset(
    {
        "vllm_config",
        "omni_diffusion_config",
        "paged_kv_runtime",
        "paged_kv_adapter",
        "denoise_scope",
        "attention_schedule",
        "attention_sigma_schedule",
        "attention_schedule_trace",
    }
)


def _request_context_inputs(ctx: Any) -> tuple[Any, ...]:
    """Collect request-scoped fields from ForwardContext, excluding config/runtime handles."""
    if dataclasses.is_dataclass(ctx) and not isinstance(ctx, type):
        return tuple(
            getattr(ctx, field.name, None)
            for field in dataclasses.fields(ctx)
            if field.name not in _NON_REQUEST_CONTEXT_FIELDS
        )
    return (
        getattr(ctx, "attn_metadata", None),
        getattr(ctx, "ref_latent", None),
        getattr(ctx, "direct_condition", None),
    )


def _is_compiled_module(module: nn.Module) -> bool:
    if getattr(module, "_compiled_call_impl", None) is not None:
        return True
    if not hasattr(module, "_orig_mod"):
        return False
    from torch._dynamo.eval_frame import OptimizedModule

    return isinstance(module, OptimizedModule)


def install_dp_forward_hooks(
    root: nn.Module,
    guards: ExitStack,
    shared_stream: Any | None,
    check_forward: Callable[[], AbstractContextManager[None]],
) -> Callable[[Callable[[], AbstractContextManager[None]]], AbstractContextManager[None]]:
    """Bind the outermost native forward and return the model thread's request scope.

    HookRegistry wraps forward, which is too late for FSDP2's pre-hook.
    Bind after all model hooks. The ordinary post-hook signals success,
    including a valid None result. Hooks appended later run on the caller's
    stream, outside the collective, and may not perform shared work.
    """
    if _is_compiled_module(root):
        raise RuntimeError("Expected an eager call")
    owner: int | None = None
    claim: Callable[[], AbstractContextManager[None]] | None = None
    depth = 0
    call = ExitStack()
    caller_stream = None

    @contextmanager
    def request(participate: Callable[[], AbstractContextManager[None]]) -> Iterator[None]:
        nonlocal owner, claim, depth
        if owner is not None:
            raise RuntimeError("Only one active request is supported per DP worker")
        owner, claim = get_ident(), participate
        try:
            with call:
                yield
                if depth:
                    raise RuntimeError("Missing shared module exit")
        finally:
            owner = claim = None
            depth = 0

    def enter(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        nonlocal depth, caller_stream
        if owner != get_ident() or claim is None:
            raise RuntimeError("Unregistered entry to shared module outside its request")
        depth += 1
        if depth > 1:
            raise RuntimeError("Nested shared module call")
        forward = check_forward()
        call.enter_context(claim())
        if shared_stream is not None:
            caller_stream = current_omni_platform.current_stream()
            shared_stream.wait_stream(caller_stream)
            call.callback(caller_stream.wait_stream, shared_stream)
            call.enter_context(current_omni_platform.stream(shared_stream))
            context_inputs = None
            if is_forward_context_available():
                context_inputs = _request_context_inputs(get_forward_context())
            record_tensors_on_stream((args, kwargs, context_inputs), shared_stream)
        call.enter_context(forward)

    def finish(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
        nonlocal depth
        if depth != 1 or owner != get_ident():
            raise RuntimeError("Mismatched shared module exit")
        record_tensors_on_stream((output, args, kwargs), caller_stream)
        depth = 0
        call.close()

    def unwind(module: nn.Module, _: tuple[Any, ...], output: Any) -> None:
        nonlocal depth
        if depth and owner == get_ident():
            depth -= 1
            if not depth:
                call.__exit__(*sys.exc_info())

    guards.enter_context(root.register_forward_pre_hook(enter, prepend=True, with_kwargs=True))
    guards.enter_context(root.register_forward_hook(finish, with_kwargs=True))
    guards.enter_context(root.register_forward_hook(unwind, always_call=True))
    return request


class ForwardOrder:
    """Guard native collective-bearing children for their entire bound lifetime."""

    def __init__(self, modules: Sequence[nn.Module]):
        if any(_is_compiled_module(module) for module in modules):
            raise ValueError("Expected eager shared children")
        self.modules = tuple(modules)
        self._owner: int | None = None
        self._index = 0
        self._in_block = False
        self._check_input: Callable[[int, tuple[Any, ...], dict[str, Any]], None] | None = None

    def install(self, guards: ExitStack) -> None:
        for module in self.modules:
            guards.enter_context(module.register_forward_pre_hook(self._check, with_kwargs=True, prepend=True))

    def _expect(self, module: nn.Module) -> None:
        if self._owner != get_ident():
            raise RuntimeError(f"Unregistered entry to shared child {type(module).__name__}")
        if self._index >= len(self.modules) or module is not self.modules[self._index]:
            raise RuntimeError(f"Unexpected {type(module).__name__} at position {self._index}")

    def check_block(self, module: nn.Module, entering: bool) -> None:
        """A DLO slot remains in use through the block's native post-hook."""
        self._expect(module)
        if self._in_block == entering:
            raise RuntimeError(f"Unexpected DLO block transition at position {self._index}")
        self._in_block = entering
        if not entering:
            self._index += 1

    def _check(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self._expect(module)
        if self._check_input is not None:
            self._check_input(self._index, args, kwargs)
        self._index += 1

    @contextmanager
    def traverse(
        self, check_input: Callable[[int, tuple[Any, ...], dict[str, Any]], None] | None = None
    ) -> Iterator[None]:
        if self._owner is not None:
            raise RuntimeError("Nested shared forward")
        self._index = 0
        self._check_input = check_input
        self._owner = get_ident()
        try:
            yield
            if self._index != len(self.modules):
                raise RuntimeError(f"Forward visited {self._index} of {len(self.modules)} shared modules")
        finally:
            self._owner = None
            self._in_block = False
            self._check_input = None
