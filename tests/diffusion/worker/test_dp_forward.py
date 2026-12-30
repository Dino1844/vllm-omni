# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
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

    bound = dp_forward.bind_dp_forward(runner, group, generation=1, stream=None)

    assert len(bound.roots) == 1
    backend.bind_dit_ring.assert_called_once_with(root, group.ranks, mocker.ANY)
    bound.close()
