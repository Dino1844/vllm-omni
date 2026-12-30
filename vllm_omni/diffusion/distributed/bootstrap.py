# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from threading import Event

    from torch.distributed import Store


def remaining_startup_time(deadline: float | None, cancelled: Event | None, phase: str) -> float:
    """Check cancellation and return the time left on a monotonic diffusion startup deadline."""
    if cancelled is not None and cancelled.is_set():
        raise RuntimeError(f"Diffusion initialization was cancelled {phase}")
    remaining = math.inf if deadline is None else deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"Diffusion startup deadline expired {phase}")
    return remaining


@dataclass(frozen=True, slots=True)
class BootstrapSpec:
    """Rendezvous for one diffusion engine with a single local worker at dp_rank.

    A local stage launcher can request a new shared store with port zero.
    Executors receive the resolved port and connect as store clients.
    """

    generation: int
    master_addr: str
    master_port: int
    dp_rank: int
    dp_size: int
    startup_timeout_s: float = 300.0
    visible_device: str | None = None
    store_prefix: str = ""

    def __post_init__(self) -> None:
        if self.dp_size <= 1:
            raise ValueError(f"Coupled DP requires dp_size > 1, got {self.dp_size}")
        if not 0 <= self.dp_rank < self.dp_size:
            raise ValueError("dp_rank must be in [0, dp_size)")
        if not self.master_addr or not 0 <= self.master_port <= 65535:
            raise ValueError("bootstrap requires a master address and a valid port")
        if not math.isfinite(self.startup_timeout_s) or self.startup_timeout_s <= 0:
            raise ValueError("startup_timeout_s must be finite and positive")

    def connect_store(self) -> Store:
        from torch.distributed import PrefixStore, TCPStore

        if self.master_port == 0:
            raise ValueError("bootstrap master_port must be allocated before workers start")
        store = TCPStore(
            self.master_addr,
            self.master_port,
            world_size=None,
            is_master=False,
            timeout=timedelta(seconds=self.startup_timeout_s),
        )
        return PrefixStore(self.store_prefix, store) if self.store_prefix else store
