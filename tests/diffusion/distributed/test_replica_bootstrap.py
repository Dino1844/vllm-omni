# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import runpy
import threading
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP, require_loopback, run_ranks
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed import bootstrap, parallel_state
from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, WorkerProc, WorkerWrapperBase
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


def _spec(dp_rank=0, *, port=12345):
    return replace(
        BOOTSTRAP,
        master_port=port,
        dp_rank=dp_rank,
        startup_timeout_s=10,
        store_prefix="test_workers",
    )


def test_bootstrap_spec_validates_rank_assignment():
    spec = _spec(1)
    with pytest.raises(FrozenInstanceError):
        spec.master_port = 9
    for changes, field in [
        ({"dp_size": 0}, "dp_size"),
        ({"dp_size": 1}, "dp_size"),
        ({"dp_rank": 2}, "dp_rank"),
    ]:
        with pytest.raises(ValueError, match=field):
            replace(spec, **changes)


def test_bootstrap_does_not_read_execution_timeout(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "invalid")
    # Exercise module initialization without replacing shared BootstrapSpec identities.
    spec_class = runpy.run_path(bootstrap.__file__)["BootstrapSpec"]
    spec = spec_class(generation=0, master_addr="localhost", master_port=0, dp_rank=0, dp_size=2)
    assert spec.startup_timeout_s == 300.0


@pytest.mark.parametrize("value", ["invalid", "", "0", "-1", "nan", "inf"])
def test_mp_rejects_invalid_execution_timeout_before_launch(monkeypatch, value):
    monkeypatch.setenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", value)
    config = OmniDiffusionConfig()
    launch = Mock()
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_executor", launch)
    with pytest.raises(ValueError, match="VLLM_OMNI_DLO_DP_WAVE_TIMEOUT"):
        MultiprocDiffusionExecutor(config, bootstrap_spec=_spec())
    launch.assert_not_called()


def test_mp_freezes_execution_timeout_per_config(monkeypatch):
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_executor", lambda self: None)
    monkeypatch.delenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", raising=False)
    assert MultiprocDiffusionExecutor(OmniDiffusionConfig())._dp_wave_timeout_s == 600
    config = OmniDiffusionConfig()
    monkeypatch.setenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "17.5")
    executor = MultiprocDiffusionExecutor(config, bootstrap_spec=_spec())
    monkeypatch.setenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "42")
    assert config.dp_wave_timeout_s == executor._dp_wave_timeout_s == 17.5
    assert executor.bootstrap_spec.startup_timeout_s == 10
    assert MultiprocDiffusionExecutor(OmniDiffusionConfig())._dp_wave_timeout_s == 42


def test_bootstrap_scopes_rendezvous_keys_to_the_stage():
    server = dist.TCPStore("127.0.0.1", 0, is_master=True, timeout=timedelta(seconds=5))
    spec = _spec(port=server.port)
    for prefix in ("", "s0", "s1"):
        replace(spec, store_prefix=prefix).connect_store().set("ready", prefix or "root")
    assert server.get("ready") == b"root"
    for prefix in ("s0", "s1"):
        assert replace(spec, store_prefix=prefix).connect_store().get("ready") == prefix.encode()


def test_bootstrap_executors_use_local_worker_indexes(monkeypatch):
    config = OmniDiffusionConfig(
        parallel_config=DiffusionParallelConfig(data_parallel_size=2, diffusion_dp_mode="cross_engine"),
        num_gpus=2,
    )
    worker_ctor = Mock()
    spec = _spec(1)
    with pytest.raises(ValueError, match="local rank zero"):
        WorkerWrapperBase(gpu_id=1, od_config=config, base_worker_class=worker_ctor, bootstrap_spec=spec)
    WorkerWrapperBase(gpu_id=0, od_config=config, base_worker_class=worker_ctor, bootstrap_spec=spec)
    assert worker_ctor.call_args.kwargs["local_rank"] == 0
    assert worker_ctor.call_args.kwargs["rank"] == 1
    assert worker_ctor.call_args.kwargs["bootstrap_spec"] == spec

    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = config
    executor.bootstrap_spec = spec
    executor._closed = False
    executor._is_failed = False
    executor._result_mq = Mock()
    executor._result_mqs = [executor._result_mq]
    executor._broadcast_mq = Mock()
    executor._broadcast_mq_lock = threading.Lock()
    monkeypatch.setattr(executor, "_dequeue_one_with_failure_polling", Mock(return_value="reply"))
    assert executor.local_world_size == 1
    assert executor.collective_rpc("probe") == ["reply"]
    assert executor.collective_rpc("probe", exec_all_ranks=True) == ["reply"]

    executor.bootstrap_spec = None
    executor.od_config = OmniDiffusionConfig(parallel_config=DiffusionParallelConfig(data_parallel_size=2), num_gpus=2)
    executor._result_mqs.append(Mock())
    assert executor.local_world_size == 2
    assert executor.collective_rpc("probe") == ["reply"]
    assert executor.collective_rpc("probe", exec_all_ranks=True) == ["reply", "reply"]


def _external_bootstrap_gloo_worker(rank: int, spec: BootstrapSpec, config: OmniDiffusionConfig) -> None:
    assert config.dp_wave_timeout_s == 17.5
    torch.set_num_threads(1)
    timeout = timedelta(seconds=30)
    spec = replace(spec, dp_rank=rank)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(current_omni_platform, "get_torch_device", lambda ordinal: torch.device("cpu"))
        patch.setattr(current_omni_platform, "get_device_count", lambda: 1)
        patch.setattr(current_omni_platform, "set_device", lambda device: None)
        patch.setattr(dist, "new_group", partial(dist.new_group, timeout=timeout))
        try:
            parallel_state.init_distributed_environment(
                world_size=spec.dp_size,
                rank=rank,
                local_rank=0,
                backend="gloo",
                store=spec.connect_store(),
                timeout=timeout,
            )
            parallel_state.initialize_model_parallel(data_parallel_size=spec.dp_size, backend="gloo")
            assert dist.get_rank() == rank
            assert parallel_state.get_world_group().local_rank == 0
            assert parallel_state.get_dp_group().ranks == [0, 1]

            worker = object.__new__(DiffusionWorker)
            worker.bootstrap_spec = spec
            worker.model_runner = SimpleNamespace(get_kv_cache_spec=lambda: {"rank": rank})
            proc = object.__new__(WorkerProc)
            proc.gpu_id = 0
            proc.bootstrap_spec = spec
            proc.result_mq = object()
            proc.worker = SimpleNamespace(execute_method=lambda method: getattr(worker, method)())

            for _ in range(spec.dp_rank + 1):
                result, replied = proc._execute_rpc(
                    {
                        "method": "get_kv_cache_specs",
                        "output_rank": 0,
                        "exec_all_ranks": True,
                        "collect_rank_status": True,
                    }
                )
                assert replied
                assert result["result"] == [{"rank": rank}]
                assert [status["rank"] for status in result["rank_statuses"]] == [0]
            dist.barrier()
        finally:
            parallel_state.destroy_distributed_env()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_external_bootstrap_gloo(monkeypatch):
    require_loopback()
    store = dist.TCPStore("127.0.0.1", 0, world_size=None, is_master=True, wait_for_workers=False)
    spec = replace(_spec(port=store.port), startup_timeout_s=45)
    # A spawned worker must inherit the resolved execution budget even if its environment changes.
    monkeypatch.setenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "17.5")
    config = OmniDiffusionConfig()
    assert config.dp_wave_timeout_s == 17.5
    monkeypatch.setenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "42")
    run_ranks(_external_bootstrap_gloo_worker, spec, config, nprocs=spec.dp_size)
