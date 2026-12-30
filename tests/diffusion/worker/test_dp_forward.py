# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from threading import Event
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_bind_dp_forward_uses_pipeline_capability_for_step_cache(mocker):
    from vllm_omni.diffusion.worker import dp_forward

    class OtherPipeline(nn.Module):
        independent_dp_backends = frozenset({"dlo"})

    pipeline = OtherPipeline()
    root = nn.Linear(2, 2)
    modules = SimpleNamespace(dits=[root], dit_names=["dit"], encoders=[], vaes=[])
    backend = SimpleNamespace(
        bind_dit_ring=mocker.Mock(return_value="layout"),
        dit_forward=mocker.Mock(),
        prefetch_dit=mocker.Mock(),
    )
    runner = SimpleNamespace(
        pipeline=pipeline,
        od_config=SimpleNamespace(cache_backend="step_cache"),
        offload_backend=backend,
        _install_private_cancellation_hooks=mocker.Mock(),
    )
    group = SimpleNamespace(ranks=[0, 1], cpu_group=object())
    mocker.patch.object(dp_forward.ModuleDiscovery, "discover", return_value=modules)
    mocker.patch.object(dp_forward, "shared_dp_backend", return_value="dlo")
    mocker.patch.object(dp_forward, "validate_cohort_layout")
    mocker.patch.object(dp_forward, "install_dp_forward_hooks", return_value=lambda _: nullcontext())

    binding = dp_forward.bind_dp_forward(runner, group, generation=1, stream=None)

    assert isinstance(binding, dp_forward.DPForwardBinding)
    assert len(binding.roots) == 1
    backend.bind_dit_ring.assert_called_once_with(root, group.ranks, mocker.ANY)
    binding.close()


@pytest.mark.parametrize(("calls", "error"), [(1, None), (0, "Forward visited 0"), (2, "Unexpected Expert")])
def test_ep_request_cannot_replace_an_inflight_assist_context(mocker, calls, error):
    import vllm.forward_context as fc

    from vllm_omni.diffusion.layers import fused_moe
    from vllm_omni.diffusion.worker import dp_forward

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1, use_sequence_parallel_moe=False),
        compilation_config=SimpleNamespace(fast_moe_cold_start=False, static_forward_context={}),
    )
    assisting, published = Event(), Event()
    events = []

    class Expert(nn.Module):
        def forward(self, hidden_states, router_logits):
            ctx = fc.get_forward_context()
            if not hidden_states.shape[0]:
                assisting.set()
                assert published.wait(5)
                assert fc.get_forward_context() is ctx
                events.append("assisted")
            else:
                events.append("real")
                return hidden_states

    class Decoder(nn.Module):
        def forward(self, x):
            return self.expert(x, x)

    class Pipeline(nn.Module):
        independent_dp_backends = {"ep"}
        _dit_modules = ["model"]

        def forward_call(self, x, repeats=1):
            # The model enters vLLM before any decoder pre-hook runs.
            with fc.set_forward_context(None, config):
                events.append("context")
                for _ in range(repeats):
                    x = self.model(x)
                return x

    pipe = Pipeline()
    pipe.model = Decoder()
    pipe.model.expert = Expert()
    runner = SimpleNamespace(
        pipeline=pipe, vllm_config=config, od_config=object(), _install_private_cancellation_hooks=mocker.Mock()
    )
    empty = {pipe.model.expert: (torch.empty(0, 4), torch.empty(0, 4))}
    mocker.patch.object(fused_moe, "prepare_expert_inputs", return_value=(empty, ()))
    mocker.patch.object(dp_forward, "shared_dp_backend", return_value="ep")
    mocker.patch.object(dp_forward, "validate_cohort_layout")

    @contextmanager
    def participate(index):
        assert index == 1
        published.set()
        assist.result(timeout=5)
        assert not fc.is_forward_context_available()
        events.append("granted")
        try:
            yield
        finally:
            assert not fc.is_forward_context_available()
            events.append("released")

    group = SimpleNamespace(cpu_group=object())
    x = torch.ones(2, 4)
    with fc.override_forward_context(None), closing(dp_forward.bind_dp_forward(runner, group, 0, None)) as binding:
        expected = pytest.raises(RuntimeError, match=error) if error else nullcontext()
        with ThreadPoolExecutor(max_workers=1) as pool, expected, binding.request(participate):
            assist = pool.submit(binding.assist, 1)
            assert assisting.wait(5)
            assert pipe.forward_call(x, repeats=calls) is x
            with pytest.raises(RuntimeError, match="Unregistered entry"):
                pool.submit(pipe.forward_call, x).result(timeout=5)
        assert events[:3] == ["assisted", "granted", "context"]
        assert events[3:-1] == ["real"] * min(calls, 1)
        assert events[-1] == "released"
        assert "forward_call" not in vars(pipe)
        assert not fc.is_forward_context_available()
    assert "forward_call" not in vars(pipe)
    assert pipe.forward_call(x) is x
