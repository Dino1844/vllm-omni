# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Bootstrap and process helpers for independent diffusion ranks."""

import socket
import time
from unittest.mock import MagicMock, patch

import pytest
import torch.multiprocessing as mp

from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec

BOOTSTRAP = BootstrapSpec(
    generation=12,
    master_addr="127.0.0.1",
    master_port=12345,
    dp_rank=0,
    dp_size=2,
)


def make_mp_executor(*, num_gpus: int = 1, step_execution: bool = False, bootstrap_spec: BootstrapSpec | None = None):
    """Initialize real executor state without launching workers or a background reader."""
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor

    if bootstrap_spec is None:
        config = OmniDiffusionConfig(num_gpus=num_gpus, step_execution=step_execution)
    else:
        config = OmniDiffusionConfig(
            parallel_config=DiffusionParallelConfig(
                data_parallel_size=bootstrap_spec.dp_size, diffusion_dp_mode="cross_engine"
            ),
            step_execution=step_execution,
        )
    handles = [MagicMock() for _ in range(num_gpus if bootstrap_spec is None else 1)]
    control = MagicMock() if bootstrap_spec is not None else None
    for reader in handles:
        reader.dequeue.side_effect = TimeoutError
    cls = MultiprocDiffusionExecutor
    with (
        patch.object(cls, "_init_broadcast_queue"),
        patch.object(cls, "_launch_workers", return_value=([], handles, control)),
        patch.object(cls, "_init_result_queue", side_effect=lambda reader: reader),
        patch.object(cls, "_start_result_pump"),
        patch.object(cls, "_control_pump"),
    ):
        return cls(config, bootstrap_spec=bootstrap_spec)


def require_loopback() -> None:
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
    except PermissionError:
        pytest.skip("Loopback sockets are unavailable")


def run_ranks(worker, *args, nprocs=2, timeout=90):
    """Propagate child tracebacks and reap every rank even on a stalled collective."""
    require_loopback()
    ctx = mp.spawn(worker, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + timeout
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail(f"Timed out running {worker.__name__}")
        assert all(proc.exitcode == 0 for proc in ctx.processes)
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=5)
