# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Boundaries of a shared call relative to existing PyTorch hooks."""

from contextlib import ExitStack, contextmanager, nullcontext

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.forward_context import denoise_loop, get_forward_context, set_forward_context
from vllm_omni.diffusion.hooks.component import install_dp_forward_hooks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_root_guard_rejects_both_torch_compile_entry_points():
    root = nn.Identity()
    root.compile(backend="eager")
    for compiled in (root, torch.compile(nn.Identity(), backend="eager")):
        with ExitStack() as guards, pytest.raises(RuntimeError, match="eager call"):
            install_dp_forward_hooks(compiled, guards, None, nullcontext)


@pytest.mark.parametrize("failure", [None, "pre", "forward", "post", "terminate"])
def test_native_hook_order_and_unwind(failure):
    history = []

    def visit(phase):
        history.append(phase)
        if phase == failure:
            raise ValueError(phase)
        if phase == "forward" and failure == "terminate":
            raise SystemExit

    class Root(nn.Module):
        def forward(self):
            visit("forward")

    @contextmanager
    def participate():
        history.append("claim")
        try:
            yield
        except BaseException:
            history.append("failed")
            raise
        else:
            history.append("launched")

    root = Root()
    root.register_forward_pre_hook(lambda *_: visit("pre"))
    root.register_forward_hook(lambda *_: visit("post"))
    with ExitStack() as guards:
        scope = install_dp_forward_hooks(root, guards, None, nullcontext)
        with pytest.raises(RuntimeError, match="outside its request"):
            root()
        assert not history
        if failure is not None:
            with pytest.raises(SystemExit if failure == "terminate" else ValueError), scope(participate):
                root()
            assert history[0] == "claim" and history[1] == "pre" and history[-1] == "failed"
            assert "launched" not in history
            return
        with scope(participate):
            assert root() is None
            assert root() is None
        assert history == ["claim", "pre", "forward", "post", "launched"] * 2
    history.clear()
    root()
    assert history == ["pre", "forward", "post"]


def test_denoise_loop_cleanup_precedes_decode_even_on_abort():
    released = []
    with set_forward_context(vllm_config=None, omni_diffusion_config=None):
        ctx = get_forward_context()
        with denoise_loop(enabled=False):
            assert ctx.denoise_scope is None
        with pytest.raises(SystemExit), denoise_loop():
            assert ctx.denoise_scope is not None
            ctx.denoise_scope.callback(released.append, "done")
            with pytest.raises(RuntimeError, match="another loop"), denoise_loop(enabled=False):
                pytest.fail("Nested private work would leave the outer loop waiting")
            raise SystemExit
        assert released == ["done"]
        assert ctx.denoise_scope is None


@pytest.mark.parametrize("caught", [False, True])
def test_nested_call_cannot_release_outer_forward(caught):
    history = []

    @contextmanager
    def claim():
        history.append("enter")
        try:
            yield
        finally:
            history.append("exit")

    class Root(nn.Module):
        def forward(self):
            if not caught:
                return self()
            with pytest.raises(RuntimeError, match="Nested shared module call"):
                self()
            history.append("continued")

    root = Root()
    with ExitStack() as guards:
        scope = install_dp_forward_hooks(root, guards, None, nullcontext)
        error = nullcontext() if caught else pytest.raises(RuntimeError, match="Nested shared module call")
        with error, scope(claim):
            root()
    assert history == (["enter", "continued", "exit"] if caught else ["enter", "exit"])


def test_stream_handoff_tracks_mutable_inputs_and_skips_other_devices(mocker):
    from vllm_omni.platforms import current_omni_platform

    caller, shared = (mocker.Mock(device=torch.device("cuda:0")) for _ in range(2))
    mocker.patch.object(current_omni_platform, "current_stream", return_value=caller)
    mocker.patch.object(current_omni_platform, "stream", return_value=nullcontext())
    source, cached, metadata, config, other, meta = [
        mocker.Mock(spec=torch.Tensor, device=torch.device(device))
        for device in ["cuda:0", "cuda:0", "cuda:0", "cuda:0", "cuda:1", "meta"]
    ]

    class Root(nn.Module):
        def forward(self, inputs, *, cache):
            cache.append(cached)
            return source

    root = Root()
    with set_forward_context(), ExitStack() as guards:
        ctx = get_forward_context()
        ctx.attn_metadata = {"test": metadata}
        ctx.vllm_config = {"not_request_data": config}
        scope = install_dp_forward_hooks(root, guards, shared, nullcontext)
        with scope(nullcontext):
            assert root([source, other, meta], cache=[]) is source
    shared.wait_stream.assert_called_once_with(caller)
    caller.wait_stream.assert_called_once_with(shared)
    assert source.record_stream.call_args_list == [mocker.call(shared), mocker.call(caller)]
    cached.record_stream.assert_called_once_with(caller)
    metadata.record_stream.assert_called_once_with(shared)
    for tensor in (config, other, meta):
        tensor.record_stream.assert_not_called()


def test_stream_handoff_records_all_request_context_dataclass_fields(mocker):
    from vllm_omni.diffusion.forward_context import MixFusionStep
    from vllm_omni.platforms import current_omni_platform

    caller, shared = (mocker.Mock(device=torch.device("cuda:0")) for _ in range(2))
    mocker.patch.object(current_omni_platform, "current_stream", return_value=caller)
    mocker.patch.object(current_omni_platform, "stream", return_value=nullcontext())
    ref_tensor, direct_tensor, packed_tensor, config_tensor, paged_tensor = [
        mocker.Mock(spec=torch.Tensor, device=torch.device("cuda:0")) for _ in range(5)
    ]

    root = nn.Identity()
    with set_forward_context(), ExitStack() as guards:
        ctx = get_forward_context()
        ctx.ref_latent = ref_tensor
        ctx.direct_condition = direct_tensor
        ctx.mixfusion_step = MixFusionStep(plan=None, packed={"x": packed_tensor})
        ctx.omni_diffusion_config = {"cfg": config_tensor}
        ctx.paged_kv_runtime = {"rt": paged_tensor}
        scope = install_dp_forward_hooks(root, guards, shared, nullcontext)
        with scope(nullcontext):
            root(None)

    for req_tensor in (ref_tensor, direct_tensor, packed_tensor):
        req_tensor.record_stream.assert_called_once_with(shared)
    for excluded in (config_tensor, paged_tensor):
        excluded.record_stream.assert_not_called()
