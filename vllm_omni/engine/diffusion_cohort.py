# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Process and rendezvous ownership for one local diffusion DP stage."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING, cast

from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from threading import Event

    from torch.distributed import TCPStore

    from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec
    from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
    from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProcManager
    from vllm_omni.engine.stage_client import StagePoolClient
    from vllm_omni.engine.stage_init_utils import ReplicaInitPlan

logger = init_logger(__name__)


class DiffusionCohort:
    """Own every spawned rank until its exit is confirmed, even before publication."""

    def __init__(self, stage_id: int) -> None:
        self.stage_id = stage_id
        self._store: TCPStore | None = None
        self._peers: dict[int, StageDiffusionProcManager | StageDiffusionClient] = {}

    @property
    def replica_ids(self) -> tuple[int, ...]:
        """Pool slots owned by the group at publication, before any exits."""
        return tuple(self._peers)

    def _allocate(self, plans: Sequence[ReplicaInitPlan], deadline: float) -> list[BootstrapSpec]:
        from torch.distributed import TCPStore

        first = plans[0].bootstrap_spec
        if first is None or len(plans) != first.dp_size:
            raise ValueError("Diffusion cohort startup requires every configured DP rank")
        specs: list[BootstrapSpec] = []
        devices: set[str] = set()
        for rank, plan in enumerate(plans):
            spec = plan.bootstrap_spec
            if (
                spec is None
                or spec.dp_size != len(plans)
                or spec.dp_rank != rank
                or plan.replica_id != plans[0].replica_id + rank
            ):
                raise ValueError("Diffusion cohort startup requires one bootstrap assignment per DP rank")
            if replace(spec, dp_rank=0, visible_device=first.visible_device) != first:
                raise ValueError("Diffusion cohort peers must share one rendezvous and generation")
            runtime_cfg = plan.metadata.runtime_cfg
            requested = (
                runtime_cfg.get("devices") if hasattr(runtime_cfg, "get") else getattr(runtime_cfg, "devices", None)
            )
            device = spec.visible_device
            if device is None and (requested == "cpu" or not current_omni_platform.device_control_env_var):
                specs.append(spec)
                continue
            if not device or "," in device or device in devices:
                raise ValueError(f"Diffusion stage {self.stage_id} needs one distinct device per DP rank")
            devices.add(device)
            specs.append(spec)

        if first.master_port == 0:
            self._store = TCPStore(
                first.master_addr,
                0,
                world_size=None,
                is_master=True,
                timeout=timedelta(seconds=max(0.001, deadline - time.monotonic())),
                wait_for_workers=False,
            )
            specs = [replace(spec, master_port=self._store.port) for spec in specs]
        return specs

    def start(
        self,
        plans: Sequence[ReplicaInitPlan],
        spawn: Callable[[ReplicaInitPlan, BootstrapSpec], StageDiffusionProcManager],
        cancelled: Event,
        stage_init_timeout: float,
    ) -> list[StagePoolClient | None]:
        from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
        from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProcManager

        timeouts = [plan.bootstrap_spec.startup_timeout_s for plan in plans if plan.bootstrap_spec is not None]
        if stage_init_timeout > 0:
            timeouts.append(stage_init_timeout)
        deadline = time.monotonic() + min(timeouts)
        specs = self._allocate(plans, deadline)
        started: list[StageDiffusionProcManager] = []
        clients: list[StagePoolClient | None] = []
        try:
            for plan, spec in zip(plans, specs, strict=True):
                if cancelled.is_set():
                    raise RuntimeError("Diffusion cohort initialization was cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Diffusion cohort startup deadline expired before spawn")
                manager = spawn(plan, replace(spec, startup_timeout_s=remaining))
                self._peers[plan.replica_id] = manager
                started.append(manager)

            StageDiffusionProcManager.wait_for_cohort_startup(started, deadline, cancelled)
            for plan, manager in zip(plans, started, strict=True):
                client = StageDiffusionClient.from_addresses(
                    plan.metadata, manager.addresses.inputs[0], manager.addresses.outputs[0], proc_manager=manager
                )
                self._peers[plan.replica_id] = client
                clients.append(cast("StagePoolClient", client))
            if cancelled.is_set():
                raise RuntimeError("Diffusion cohort initialization was cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError("Diffusion cohort startup deadline expired before publication")
        except BaseException:
            self.shutdown()
            raise
        return clients

    def _confirm_exit(self, rank: int) -> None:
        self._peers.pop(rank, None)
        if not self._peers:
            self._store = None

    async def shutdown_async(self) -> None:
        """Run ZMQ cleanup on its owning loop. A cancelled task leaves its peer registered."""

        async def stop(rank: int, client: StageDiffusionClient) -> None:
            try:
                await client.shutdown_async()
            except Exception:
                logger.exception("Could not stop diffusion stage %d rank %d", self.stage_id, rank)
            else:
                self._confirm_exit(rank)

        await asyncio.gather(
            *(stop(rank, cast("StageDiffusionClient", client)) for rank, client in list(self._peers.items()))
        )

    def shutdown(self) -> None:
        """Roll back startup or retry unconfirmed exits after the loop stops."""
        if not self._peers:
            self._store = None
            return
        peers = list(self._peers.items())
        with ThreadPoolExecutor(max_workers=len(peers)) as reaper:
            futures = {rank: reaper.submit(peer.shutdown) for rank, peer in peers}
            for rank, future in futures.items():
                try:
                    future.result()
                except Exception:
                    logger.exception("Could not stop diffusion stage %d rank %d", self.stage_id, rank)
                else:
                    self._confirm_exit(rank)
