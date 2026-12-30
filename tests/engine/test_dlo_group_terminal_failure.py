# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Terminal local-cohort faults do not replace replicas or stop sibling stages."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from vllm.entrypoints.serve import create_error_response
from vllm.exceptions import GracefulHTTPError
from vllm.v1.engine.exceptions import EngineDeadError

from tests.helpers.stage_metadata import make_stage_metadata
from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.engine.cohort_controller import DiffusionCohortController
from vllm_omni.engine.diffusion_cohort import DiffusionCohort
from vllm_omni.engine.messages import (
    CollectiveRPCRequestMessage,
    EngineQueueMessage,
    ErrorMessage,
    ShutdownRequestMessage,
    StageSubmissionMessage,
)
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
from vllm_omni.engine.stage_pool import StagePool, StageUnavailableError
from vllm_omni.entrypoints.omni_base import OmniBase
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_stage_unavailable_error_preserves_service_unavailable_for_the_frontend():
    frontend = object.__new__(OmniBase)
    with pytest.raises(GracefulHTTPError) as error:
        frontend._raise_nonfatal_error_message(
            ErrorMessage(error="coupled worker exited", status_code=503, error_type="StageUnavailableError")
        )
    response = create_error_response(error.value)
    assert response.error.code == 503 and response.error.message == "coupled worker exited"


def _metadata(stage_id: int):
    return make_stage_metadata(
        stage_id=stage_id,
        stage_type="diffusion",
        final_output=True,
        final_output_type="image",
        default_sampling_params=OmniDiffusionSamplingParams(),
    )


def _client(replica_id: int = 0):
    return Mock(
        spec=StageDiffusionClient,
        stage_type="diffusion",
        final_output=True,
        request_address=f"ipc:///tmp/diff-replica-{replica_id}",
        shutdown_async=AsyncMock(),
        collective_rpc_async=AsyncMock(),
    )


def _submission(request_id: str, requested_replica_id: int | None = None) -> StageSubmissionMessage:
    return StageSubmissionMessage(
        type="add_request",
        request_id=request_id,
        prompt="a prompt",
        original_prompt="a prompt",
        output_prompt_text=None,
        sampling_params_list=[OmniDiffusionSamplingParams()],
        final_stage_id=0,
        preprocess_ms=0.0,
        request_timestamp=1.0,
        enqueue_ts=1.0,
        requested_replica_id=requested_replica_id,
    )


def _coupled_pool(*clients, stage_id=0):
    cohort = DiffusionCohort(stage_id)
    cohort._peers.update(enumerate(clients))
    pool = StagePool(stage_id, clients, prefer_idle_replica=True)
    controller = DiffusionCohortController([pool], {stage_id: [cohort]})
    return pool, controller


@pytest.mark.asyncio
async def test_failed_diffusion_stage_skips_multimodal_cache_preflight():
    engine = object.__new__(AsyncOmniEngine)
    pool, controller = _coupled_pool(_client())
    engine.stage_pools = [pool]
    await controller.shutdown_async("worker exited")
    prompt = {"multi_modal_data": {"image": object()}}
    assert engine._scope_stage0_multimodal_cache_to_replica("req", prompt, requested_replica_id=0) == (None, prompt)


@pytest.mark.asyncio
@pytest.mark.parametrize("requested_replica_id", [None, 0])
async def test_coupled_failure_closes_every_peer_and_leaves_other_stage_routable(requested_replica_id):
    peers = [_client(0), _client(1)]
    sibling = _client()
    pool0, controller = _coupled_pool(*peers)
    pools = [pool0, StagePool(1, [sibling])]
    output: asyncio.Queue[Any] = asyncio.Queue()
    rpc: asyncio.Queue[Any] = asyncio.Queue()
    orchestrator = Orchestrator(
        asyncio.Queue(),
        output,
        rpc,
        pools,
        stage_metadata=[_metadata(0), _metadata(1)],
        cohort_controller=controller,
    )
    for request_id, times, finished in [
        ("active", {0: 1.0}, set()),
        ("queued", {0: 1.0}, set()),
        ("downstream", {0: 1.0, 1: 2.0}, {0}),
        ("sibling", {1: 2.0}, set()),
    ]:
        orchestrator.request_states[request_id] = OrchestratorRequestState(
            request_id=request_id, stage_submit_ts=times, finished_stage_ids=finished
        )
    pools[0]._request_bindings.update(active=0, queued=1)

    failure = EngineDeadError("peer failed")
    await asyncio.gather(
        orchestrator._handle_dead_replica(0, 0, failure, failed_request_id="active"),
        orchestrator._handle_dead_replica(0, 1, failure, failed_request_id="queued"),
    )
    await asyncio.wait_for(controller.shutdown_async(), timeout=5)

    for peer in peers:
        peer.shutdown_async.assert_awaited_once_with()
    sibling.shutdown_async.assert_not_awaited()
    assert pools[0].live_replica_ids() == []
    with pytest.raises(StageUnavailableError):
        pools[0].select_replica_id("new")
    assert pools[1].select_replica_id("new") == 0
    errors = [output.get_nowait() for _ in range(output.qsize())]
    assert len(errors) == 2
    assert {error.request_id for error in errors} == {"active", "queued"}
    assert all(error.error_type == "StageUnavailableError" and error.status_code == 503 for error in errors)
    assert set(orchestrator.request_states) == {"downstream", "sibling"}

    await orchestrator._handle_add_request(_submission("after-fault", requested_replica_id))
    rejected = output.get_nowait()
    assert rejected.request_id == "after-fault" and rejected.status_code == 503
    assert rejected.error_type == "StageUnavailableError" and not rejected.fatal
    assert "after-fault" not in orchestrator.request_states

    await orchestrator._handle_collective_rpc(
        CollectiveRPCRequestMessage(rpc_id="health", method="check_health", args=(), kwargs={}, stage_ids=[0])
    )
    status = rpc.get_nowait()
    assert status.stage_ids == [0] and status.results[0]["supported"] is False


@pytest.mark.asyncio
async def test_coupled_failure_notifies_and_cleans_every_request_when_another_peer_is_dead():
    dead = _client()
    dead.abort_requests_async = AsyncMock(side_effect=EngineDeadError("sibling already down"))
    healthy = _client()
    healthy.abort_requests_async = AsyncMock()
    pool0, controller = _coupled_pool(_client())
    pools = [pool0, StagePool(1, [dead, healthy])]
    output: asyncio.Queue[Any] = asyncio.Queue()
    orchestrator = Orchestrator(
        asyncio.Queue(),
        output,
        asyncio.Queue(),
        pools,
        stage_metadata=[_metadata(0), _metadata(1)],
        cohort_controller=controller,
    )
    for request_id in ("first", "second"):
        orchestrator.request_states[request_id] = OrchestratorRequestState(
            request_id=request_id, stage_submit_ts={0: 1.0, 1: 1.0}
        )
    pools[1]._request_bindings.update(first=0, second=1)

    await orchestrator._fail_coupled_stage(0, "coupled peer down", "first", replica_id=0)
    await controller.shutdown_async()

    assert [output.get_nowait().request_id for _ in range(output.qsize())] == ["first", "second"]
    healthy.abort_requests_async.assert_awaited_once_with(["second"])
    assert not pools[1]._request_bindings and not orchestrator.request_states


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["reload_weights", "reset_weights", "check_health"])
async def test_ordinary_stage_control_precedes_admission_with_unrelated_cohort(monkeypatch, method):
    inbox: asyncio.Queue[EngineQueueMessage] = asyncio.Queue()
    calls: list[str] = []

    async def control(*, method, args, timeout, kwargs):
        if method == "prepare_first_frame_weight_change":
            assert args == (False,)
        if not calls:
            inbox.put_nowait(_submission("next"))
            await asyncio.sleep(0)
        calls.append(method)
        return [True]

    async def admit(msg):
        calls.append(msg.request_id)
        inbox.put_nowait(ShutdownRequestMessage())

    talker = Mock(stage_type="llm", collective_rpc_async=control)
    codec = Mock(stage_type="llm", collective_rpc_async=control)
    pool2, controller = _coupled_pool(_client(), stage_id=2)
    pools = [
        StagePool(0, [talker], first_frame_codec_stage_id=1),
        StagePool(1, [codec]),
        pool2,
    ]
    metadata = [make_stage_metadata(stage_id=i, stage_type="llm") for i in (0, 1)]
    orchestrator = Orchestrator(
        inbox,
        asyncio.Queue(),
        asyncio.Queue(),
        pools,
        stage_metadata=[*metadata, _metadata(2)],
        cohort_controller=controller,
    )
    monkeypatch.setattr(orchestrator, "_handle_add_request", admit)
    inbox.put_nowait(CollectiveRPCRequestMessage(rpc_id="rpc", method=method, args=(), kwargs={}, stage_ids=[1]))

    await asyncio.wait_for(orchestrator._request_handler(), timeout=2)
    expected = [] if method == "check_health" else ["prepare_first_frame_weight_change"]
    assert calls == [*expected, method, "next"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["sleep", "get_dit_load_async"])
async def test_mixed_stage_control_is_rejected_before_invoking_any_worker(method):
    ordinary = _client()
    coupled = _client()
    pool1, controller = _coupled_pool(coupled, stage_id=1)
    rpc: asyncio.Queue[Any] = asyncio.Queue()
    orchestrator = Orchestrator(
        asyncio.Queue(),
        asyncio.Queue(),
        rpc,
        [StagePool(0, [ordinary]), pool1],
        stage_metadata=[_metadata(0), _metadata(1)],
        cohort_controller=controller,
    )

    await orchestrator._handle_collective_rpc(
        CollectiveRPCRequestMessage(rpc_id=method, method=method, args=(), kwargs={}, stage_ids=[0, 1])
    )
    result = rpc.get_nowait()
    assert result.stage_ids == [0, 1]
    assert all(
        entry["supported"] is False and "control RPC" in entry["error"] and method in entry["error"]
        for entry in result.results
    )
    ordinary.collective_rpc_async.assert_not_awaited()
    coupled.collective_rpc_async.assert_not_awaited()


def test_runtime_keeps_rendezvous_and_client_if_process_exit_is_unconfirmed():
    cohort = DiffusionCohort(0)
    rendezvous = Mock()
    unconfirmed = Mock(spec=StageDiffusionClient)
    unconfirmed.shutdown.side_effect = [RuntimeError("still alive"), None]
    confirmed = Mock(spec=StageDiffusionClient)
    cohort._store = rendezvous
    cohort._peers.update(enumerate([unconfirmed, confirmed]))
    cohort.shutdown()
    assert cohort._store is rendezvous
    assert cohort._peers == {0: unconfirmed}

    cohort.shutdown()
    assert cohort._store is None
    assert not cohort._peers
    confirmed.shutdown.assert_called_once_with()
    assert unconfirmed.shutdown.call_count == 2


def test_coupled_cohort_refills_idle_replica():
    pool, _ = _coupled_pool(_client(0), _client(1))

    assert not pool.is_distributed

    r0 = pool.select_replica_id("req-long")
    r1 = pool.select_replica_id("req-short")
    assert {r0, r1} == {0, 1}

    assert pool.select_replica_id("req-long") == r0
    assert pool.select_replica_id("req-short") == r1

    for refill_idx in range(5):
        prev_short = "req-short" if refill_idx == 0 else f"req-refill-{refill_idx - 1}"
        pool.release_binding(prev_short)
        refill_replica = pool.select_replica_id(f"req-refill-{refill_idx}")
        assert refill_replica == r1


@pytest.mark.asyncio
async def test_two_cohorts_only_retire_members_and_unfinished_requests_of_failed_group():
    clients = [_client(i) for i in range(4)]
    groups = [DiffusionCohort(0, group_id=f"dp{i}") for i in range(2)]
    for i, client in enumerate(clients):
        groups[i // 2]._peers[i] = client
    pool = StagePool(0, clients, prefer_idle_replica=True)
    controller = DiffusionCohortController([pool], {0: groups})
    outputs: asyncio.Queue[Any] = asyncio.Queue()
    orch = Orchestrator(
        asyncio.Queue(), outputs, asyncio.Queue(), [pool], stage_metadata=[_metadata(0)], cohort_controller=controller
    )
    for req, member in (("A", 0), ("B", 1), ("C", 2), ("done", 0)):
        pool.bind_request_to_replica(req, member)
        orch.request_states[req] = OrchestratorRequestState(
            request_id=req,
            stage_submit_ts={} if req == "B" else {0: 1.0},
            finished_stage_ids={0} if req == "done" else set(),
        )
    await asyncio.gather(*(orch._handle_dead_replica(0, i, EngineDeadError("peer died")) for i in (0, 1)))
    assert pool.live_replica_ids() == [2, 3]
    assert not pool.is_stage_unavailable
    assert sorted((e.request_id, e.status_code) for e in [outputs.get_nowait() for _ in range(outputs.qsize())]) == [
        ("A", 503),
        ("B", 503),
    ]
    assert pool.get_bound_replica_id("C") == 2
    assert pool.select_replica_id("new") == 3
    assert set(orch.request_states) == {"C", "done"}
    for client in clients[2:]:
        client.shutdown_async.assert_not_called()
    await orch._handle_dead_replica(0, 3, EngineDeadError("last group"))
    await controller.shutdown_async()
    assert pool.is_stage_unavailable
    assert outputs.get_nowait().request_id == "C" and outputs.empty()
    for client in clients:
        client.shutdown_async.assert_awaited_once()
