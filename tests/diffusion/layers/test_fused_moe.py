# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the diffusion FusedMoE adapter."""

import sys
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class TestSetForwardContextNumTokens:
    """Test _set_forward_context_num_tokens defensive fix for vLLM 0.18.0."""

    def test_sets_num_tokens_when_context_available(self, mocker):
        """num_tokens should be set on ForwardContext when available."""
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        mock_ctx = mocker.MagicMock()
        del mock_ctx.in_profile_run  # simulate missing attr
        mocker.patch.object(fused_moe._vllm_fc, "is_forward_context_available", return_value=True)
        mocker.patch.object(fused_moe._vllm_fc, "get_forward_context", return_value=mock_ctx)

        fused_moe._set_forward_context_num_tokens(1024)

        assert mock_ctx.num_tokens == 1024
        assert mock_ctx.in_profile_run is False

    def test_sets_in_profile_run_only_if_missing(self, mocker):
        """in_profile_run should not be overwritten if already set."""
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        mock_ctx = mocker.MagicMock()
        mock_ctx.in_profile_run = True  # already set
        mocker.patch.object(fused_moe._vllm_fc, "is_forward_context_available", return_value=True)
        mocker.patch.object(fused_moe._vllm_fc, "get_forward_context", return_value=mock_ctx)

        fused_moe._set_forward_context_num_tokens(512)

        assert mock_ctx.num_tokens == 512
        assert mock_ctx.in_profile_run is True  # not overwritten

    def test_noop_when_context_unavailable(self, mocker):
        """Should do nothing when ForwardContext is not available."""
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        mocker.patch.object(fused_moe._vllm_fc, "is_forward_context_available", return_value=False)
        mock_get = mocker.patch.object(fused_moe._vllm_fc, "get_forward_context")

        fused_moe._set_forward_context_num_tokens(256)

        mock_get.assert_not_called()


class TestSetForwardContextDPMetadata:
    """Test diffusion MoE DP metadata setup for vLLM 0.24 dispatch."""

    def test_sets_dp_metadata_from_vllm_dp_group(self, mocker):
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        mock_ctx = mocker.MagicMock()
        mock_ctx.dp_metadata = None
        fake_group = mocker.MagicMock()
        fake_group.world_size = 2
        fake_group.cpu_group = object()

        def _all_gather_single(output, local, group):
            assert group is fake_group.cpu_group
            assert local.device.type == output.device.type == "cpu"
            output[0], output[1] = local[0], local[0] + 1

        mocker.patch.object(fused_moe._vllm_fc, "is_forward_context_available", return_value=True)
        mocker.patch.object(fused_moe._vllm_fc, "get_forward_context", return_value=mock_ctx)
        mocker.patch.object(fused_moe._vllm_ps, "_DP", fake_group, create=True)
        mocker.patch.object(fused_moe.torch.distributed, "all_gather_single", side_effect=_all_gather_single)

        fused_moe._set_forward_context_dp_metadata(1024)

        assert mock_ctx.dp_metadata is not None
        assert mock_ctx.dp_metadata.num_tokens_across_dp_cpu.tolist() == [1024, 1025]

    def test_keeps_existing_dp_metadata(self, mocker):
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        existing_metadata = object()
        mock_ctx = mocker.MagicMock()
        mock_ctx.dp_metadata = existing_metadata
        mocker.patch.object(fused_moe._vllm_fc, "is_forward_context_available", return_value=True)
        mocker.patch.object(fused_moe._vllm_fc, "get_forward_context", return_value=mock_ctx)
        mock_all_gather = mocker.patch.object(fused_moe.torch.distributed, "all_gather_single")

        fused_moe._set_forward_context_dp_metadata(1024)

        assert mock_ctx.dp_metadata is existing_metadata
        mock_all_gather.assert_not_called()

    def test_uses_all_gather_into_tensor_when_single_is_unavailable(self, mocker, monkeypatch):
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        mock_ctx = mocker.MagicMock()
        mock_ctx.dp_metadata = None
        fake_group = mocker.MagicMock()
        fake_group.world_size = 2
        fake_group.cpu_group = object()

        def _all_gather_into_tensor(output, local, group):
            assert group is fake_group.cpu_group
            output[0], output[1] = local[0], local[0] + 1

        mocker.patch.object(fused_moe._vllm_fc, "is_forward_context_available", return_value=True)
        mocker.patch.object(fused_moe._vllm_fc, "get_forward_context", return_value=mock_ctx)
        mocker.patch.object(fused_moe._vllm_ps, "_DP", fake_group, create=True)
        monkeypatch.delattr(fused_moe.torch.distributed, "all_gather_single", raising=False)
        monkeypatch.setattr(
            fused_moe.torch.distributed,
            "all_gather_into_tensor",
            _all_gather_into_tensor,
            raising=False,
        )

        fused_moe._set_forward_context_dp_metadata(1024)

        assert mock_ctx.dp_metadata is not None
        assert mock_ctx.dp_metadata.num_tokens_across_dp_cpu.tolist() == [1024, 1025]


class TestFusedMoEFactory:
    """Test FusedMoE factory __new__ and mapping delegation."""

    def test_platform_runner_bypasses_native_context_hooks(self, mocker):
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        platform = mocker.patch.object(fused_moe, "current_omni_platform")
        result = fused_moe.FusedMoE(prefix="dit.moe")
        assert result is platform.create_diffusion_fused_moe.return_value
        platform.prepare_diffusion_op_runtime.assert_not_called()
        platform.register_additional_diffusion_fused_moe_hooks.assert_not_called()

    def test_new_returns_vllm_runner_and_registers_hooks(self, mocker, monkeypatch):
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        mock_platform = mocker.MagicMock()
        mock_platform.create_diffusion_fused_moe.return_value = None
        mocker.patch.object(fused_moe, "current_omni_platform", mock_platform)

        mock_runner = mocker.MagicMock()
        mock_vllm_fused_moe = mocker.MagicMock(return_value=mock_runner)
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.layers.fused_moe",
            SimpleNamespace(FusedMoEFactory=mock_vllm_fused_moe),
        )

        result = fused_moe.FusedMoE(prefix="test", a=1, reduce_results=True)

        assert result is mock_runner
        mock_platform.prepare_diffusion_op_runtime.assert_called_once_with("fused_moe")
        mock_vllm_fused_moe.assert_called_once_with(prefix="test", a=1)
        mock_runner.register_forward_pre_hook.assert_called_once_with(
            mocker.ANY,
            with_kwargs=True,
        )
        mock_platform.register_additional_diffusion_fused_moe_hooks.assert_called_once_with(mock_runner)

    def test_num_tokens_pre_hook_uses_kwargs_hidden_states(self, mocker, monkeypatch):
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        captured_hook = None

        class MockRunner:
            def register_forward_pre_hook(self, hook, *, with_kwargs):
                nonlocal captured_hook
                assert with_kwargs is True
                captured_hook = hook

        mock_runner = MockRunner()
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.layers.fused_moe",
            SimpleNamespace(FusedMoEFactory=mocker.MagicMock(return_value=mock_runner)),
        )
        platform = mocker.patch.object(fused_moe, "current_omni_platform")
        platform.create_diffusion_fused_moe.return_value = None
        mock_set_num_tokens = mocker.patch.object(fused_moe, "_set_forward_context_num_tokens")
        mock_set_dp_metadata = mocker.patch.object(fused_moe, "_set_forward_context_dp_metadata")

        fused_moe.FusedMoE(prefix="")
        assert captured_hook is not None

        hidden_states = torch.empty(17, 32)
        captured_hook(mock_runner, (), {"hidden_states": hidden_states})

        mock_set_num_tokens.assert_called_once_with(17)
        mock_set_dp_metadata.assert_called_once_with(17)

    def test_num_tokens_pre_hook_uses_positional_hidden_states(self, mocker, monkeypatch):
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        captured_hook = None

        class MockRunner:
            def register_forward_pre_hook(self, hook, *, with_kwargs):
                nonlocal captured_hook
                assert with_kwargs is True
                captured_hook = hook

        mock_runner = MockRunner()
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.layers.fused_moe",
            SimpleNamespace(FusedMoEFactory=mocker.MagicMock(return_value=mock_runner)),
        )
        platform = mocker.patch.object(fused_moe, "current_omni_platform")
        platform.create_diffusion_fused_moe.return_value = None
        mock_set_num_tokens = mocker.patch.object(fused_moe, "_set_forward_context_num_tokens")
        mock_set_dp_metadata = mocker.patch.object(fused_moe, "_set_forward_context_dp_metadata")

        fused_moe.FusedMoE(prefix="")
        assert captured_hook is not None

        hidden_states = torch.empty(23, 32)
        captured_hook(mock_runner, (hidden_states,), {})

        mock_set_num_tokens.assert_called_once_with(23)
        mock_set_dp_metadata.assert_called_once_with(23)

    def test_make_expert_params_mapping_delegates_to_vllm_function(self, mocker, monkeypatch):
        import vllm_omni.diffusion.layers.fused_moe as fused_moe

        expected_mapping = [("a", "b", 0, "c")]
        mock_mapping_fn = mocker.MagicMock(return_value=expected_mapping)
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.layers.fused_moe",
            SimpleNamespace(fused_moe_make_expert_params_mapping=mock_mapping_fn),
        )

        result = fused_moe.FusedMoE.make_expert_params_mapping(
            model=None,
            ckpt_gate_proj_name="gate",
            ckpt_down_proj_name="down",
            ckpt_up_proj_name="up",
            num_experts=4,
            num_redundant_experts=0,
        )

        assert result == expected_mapping
        mock_mapping_fn.assert_called_once_with(
            None,
            ckpt_gate_proj_name="gate",
            ckpt_down_proj_name="down",
            ckpt_up_proj_name="up",
            num_experts=4,
            num_redundant_experts=0,
        )


@pytest.mark.parametrize("is_moe_model", [True, None, False])
def test_independent_ep_gathers_real_and_empty_rows_once_per_forward(mocker, is_moe_model):
    import vllm.forward_context as fc

    import vllm_omni.diffusion.layers.fused_moe as moe
    from vllm_omni.diffusion.hooks.component import ForwardOrder

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=2, is_moe_model=is_moe_model),
        compilation_config=SimpleNamespace(fast_moe_cold_start=False, static_forward_context={}),
    )
    dp = SimpleNamespace(world_size=2, cpu_group=object())
    mocker.patch.object(moe._vllm_ps, "_DP", dp)
    mocker.patch.object(fc, "coordinate_batch_across_dp", side_effect=AssertionError("unexpected DP padding reduction"))
    counts = []

    def gather(output, local, group):
        assert group is dp.cpu_group and local.shape == (1,) and local.dtype == torch.int64
        counts.append(local.item())
        output[:] = torch.tensor([7, 0])

    mocker.patch.object(torch.distributed, "all_gather_single", gather, create=True)

    class Runner(nn.Module):
        def forward(self, hidden_states, router_logits):
            ctx = fc.get_forward_context()
            assert ctx.num_tokens == hidden_states.shape[0] == router_logits.shape[0]
            assert ctx.dp_metadata.num_tokens_across_dp_cpu.tolist() == [7, 0]

    platform = mocker.patch.object(moe, "current_omni_platform")
    platform.create_diffusion_fused_moe.return_value = None
    mocker.patch("vllm.model_executor.layers.fused_moe.FusedMoEFactory", side_effect=lambda **_: Runner())
    inputs = {moe.FusedMoE(): (torch.empty(0, 8), torch.empty(0, 4)) for _ in range(2)}
    order = ForwardOrder(list(inputs))
    with ExitStack() as guards:
        order.install(guards)
        with fc.set_forward_context(None, config), moe.check_expert_forward(order, inputs):
            for runner in inputs:
                runner(torch.empty(7, 8), torch.empty(7, 4))
        moe.run_empty_experts(order, inputs, config)
    assert counts == [7, 0]


def test_independent_ep_preserves_gate_dtype_and_rejects_changed_collectives(monkeypatch):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    import vllm_omni.diffusion.layers.fused_moe as moe
    from vllm_omni.diffusion.hooks.component import ForwardOrder

    group = SimpleNamespace(ranks=[0, 1], world_size=2, rank_in_group=1, cpu_group=object())
    monkeypatch.setattr(moe._vllm_ps, "get_dp_group", lambda: group)
    monkeypatch.setattr(moe._vllm_ps, "get_ep_group", lambda: group)
    omni = SimpleNamespace(cpu_group=object(), ranks=[0, 1])
    monkeypatch.setattr(moe._vllm_fc, "set_forward_context", lambda *args, **kwargs: nullcontext())
    calls = []

    class Runner(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))
            self.moe_config = FusedMoEConfig(
                activation=MoEActivation.SILU,
                device="cpu",
                routing_method=RoutingMethodType.TopK,
                intermediate_size=16,
                num_logical_experts=4,
                moe_parallel_config=FusedMoEParallelConfig(
                    tp_size=1,
                    tp_rank=0,
                    pcp_size=1,
                    pcp_rank=0,
                    sp_size=1,
                    use_ep=True,
                    enable_eplb=False,
                    all2all_backend="allgather_reducescatter",
                    dp_size=2,
                    ep_size=2,
                    dp_rank=1,
                    ep_rank=1,
                ),
                in_dtype=torch.bfloat16,
                hidden_dim=16,
                hidden_dim_unpadded=8,
                num_experts=4,
                num_local_experts=2,
                experts_per_token=1,
            )
            self.routed_experts = SimpleNamespace(
                expert_placement_strategy="linear", expert_map=torch.tensor([-1, -1, 0, 1])
            )

        def forward(self, hidden_states, router_logits):
            calls.append((hidden_states.shape, hidden_states.dtype, router_logits.shape, router_logits.dtype))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(8, 4, bias=False, dtype=torch.float32)
            self.experts = Runner()

    monkeypatch.setattr(moe_runner, "MoERunner", Runner)
    pipe = nn.Module()
    pipe.decoder = nn.ModuleList([Block(), Block()])
    first, last = (block.experts for block in pipe.decoder)
    empty, layout = moe.prepare_expert_inputs(pipe, pipe.decoder, omni)
    assert [layer[0] for layer in layout] == ["0.experts", "1.experts"]
    order = ForwardOrder(list(empty))
    inputs = {"hidden_states": torch.zeros(2, 8, dtype=torch.bfloat16), "router_logits": torch.zeros(2, 4)}
    with ExitStack() as guards:
        order.install(guards)
        moe.run_empty_experts(order, empty, object())
        assert calls == [((0, 8), torch.bfloat16, (0, 4), torch.float32)] * 2
        with pytest.raises(RuntimeError, match="Unregistered entry"):
            first(**inputs)
        with pytest.raises(RuntimeError, match="position 0"), moe.check_expert_forward(order, empty):
            last(**inputs)
        with pytest.raises(RuntimeError, match="layout changed"), moe.check_expert_forward(order, empty):
            first(**inputs)
            last(**{key: value[:1] for key, value in inputs.items()})
        with moe.check_expert_forward(order, empty):
            first(inputs["hidden_states"], inputs["router_logits"])
            last(inputs["hidden_states"], router_logits=inputs["router_logits"])
        assert len(calls) == 5
        with moe.check_expert_forward(order, empty):
            first(empty[first][0], empty[first][1])
            last(empty[last][0], empty[last][1])
        assert len(calls) == 7
    pipe.other = Runner()
    with pytest.raises(ValueError, match="each native MoE runner once"):
        moe.prepare_expert_inputs(pipe, pipe.decoder, omni)
    del pipe.other
    pipe.decoder[0].gate.bfloat16()
    changed, _ = moe.prepare_expert_inputs(pipe, pipe.decoder, omni)
    assert changed[first][1].dtype == torch.bfloat16
    assert changed[last][1].dtype == torch.float32
    del pipe.decoder[0].gate
    with pytest.raises(ValueError, match="each native MoE runner once"):
        moe.prepare_expert_inputs(pipe, pipe.decoder, omni)
    pipe.decoder[0].gate = nn.Linear(8, 4, bias=False, dtype=torch.float32)
    with pytest.raises(ValueError, match="rank order"):
        moe.prepare_expert_inputs(pipe, pipe.decoder, SimpleNamespace(cpu_group=object(), ranks=[1, 0]))
    first.routed_experts.expert_map[2] = -1
    with pytest.raises(ValueError, match="expert placement"):
        moe.prepare_expert_inputs(pipe, pipe.decoder, omni)
    with pytest.raises(ValueError, match="distinct CPU groups"):
        moe.prepare_expert_inputs(pipe, pipe.decoder, group)
