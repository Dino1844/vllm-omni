# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Bootstrap and process helpers for independent diffusion ranks."""

import socket
import time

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
