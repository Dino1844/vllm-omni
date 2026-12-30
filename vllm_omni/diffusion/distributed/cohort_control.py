# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Terminal errors and layout agreement on the diffusion CPU group."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


class GenerationFault(RuntimeError):  # noqa: N818
    """Terminal fault for a coupled diffusion generation requiring full teardown."""

    def __init__(self, generation: int, reason: str) -> None:
        self.generation = generation
        self.reason = reason
        super().__init__(f"Coupled DP generation {generation} fault: {reason}")

    def __reduce__(self) -> tuple[type[GenerationFault], tuple[int, str]]:
        return (GenerationFault, (self.generation, self.reason))


def validate_cohort_layout(group: ProcessGroup, generation: int, layout: object) -> None:
    """Check the final bindings before progress takes exclusive ownership of the CPU group."""
    import torch
    import torch.distributed as dist

    digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).digest()
    local = torch.tensor(list(digest), dtype=torch.uint8, device="cpu")
    peers = [torch.empty_like(local) for _ in range(group.size())]
    dist.all_gather(peers, local, group=group)
    if any(not torch.equal(local, peer) for peer in peers):
        raise GenerationFault(generation, "DP forward layout mismatch")
