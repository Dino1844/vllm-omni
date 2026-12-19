# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-thread diffusion context and replica-local cancellation."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
import torch.distributed as dist

from vllm_omni.diffusion import forward_context as fc
from vllm_omni.diffusion.cancellation import (
    RequestCancellationRegistry,
    check_request_cancellation,
    is_local_request_cancelled,
    request_cancellation_scope,
)
from vllm_omni.diffusion.data import DiffusionRequestAbortedError
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


def test_forward_context_isolated_across_threads_and_nested_scopes():
    barrier = threading.Barrier(2)

    def worker(step: int, timestep: float, *, raise_inside: bool = False) -> tuple[int | None, float | None, bool]:
        assert not fc.is_forward_context_available()
        outer = fc.ForwardContext()
        inner = fc.ForwardContext()
        with fc.override_forward_context(outer):
            fc.set_forward_context_denoise_step_idx(step)
            fc.set_forward_context_denoise_timestep(timestep)
            try:
                with fc.override_forward_context(inner):
                    fc.set_forward_context_denoise_step_idx(step + 100)
                    assert fc.get_forward_context() is inner
                    if raise_inside:
                        raise RuntimeError("inner failure")
            except RuntimeError:
                assert raise_inside
            assert fc.get_forward_context() is outer
            barrier.wait(timeout=5)
            active = fc.get_forward_context()
            result = (active.denoise_step_idx, active.denoise_timestep, active is outer)
            barrier.wait(timeout=5)
        assert not fc.is_forward_context_available()
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(worker, 3, 0.25)
        f2 = pool.submit(worker, 9, 0.75, raise_inside=True)
        assert f1.result(timeout=10) == (3, 0.25, True)
        assert f2.result(timeout=10) == (9, 0.75, True)
    assert not fc.is_forward_context_available()


def test_cancellation_scope_without_device_sync_and_local_query(monkeypatch):
    synchronize = Mock()
    all_reduce = Mock()
    monkeypatch.setattr(current_omni_platform, "synchronize", synchronize)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)

    registry = RequestCancellationRegistry()
    try:
        sig_a = registry.create("req-a")
        sig_b = registry.create("req-b")
        assert not is_local_request_cancelled()

        with request_cancellation_scope([sig_a, sig_b], independent_dp=True):
            registry.cancel(["req-a"])
            assert not is_local_request_cancelled()
            all_reduce.assert_not_called()

        monkeypatch.setattr(dist, "is_initialized", lambda: False)
        with request_cancellation_scope([sig_a], independent_dp=True):
            assert is_local_request_cancelled()
            with pytest.raises(DiffusionRequestAbortedError):
                check_request_cancellation(synchronize=True)
        assert not is_local_request_cancelled()
        synchronize.assert_not_called()
    finally:
        registry.close()
