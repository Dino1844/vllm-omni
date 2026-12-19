# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared tensor operations and stream lifetime helpers for diffusion."""

import dataclasses
from collections import deque
from collections.abc import Iterator
from typing import Any

import torch


def add_stored_gemm_outputs(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Add GEMM outputs after each result has been stored.

    Inductor rewrites ``gemm + gemm`` as ``addmm`` and adds in the accumulator,
    skipping the bf16 store eager inserts between the GEMM and the add.
    Promoting the compiled add restores that store-then-add rounding.
    """
    if torch.compiler.is_compiling():
        return (left.float() + right.float()).to(dtype=left.dtype)
    return left + right


def walk_tensors(obj: Any, *, max_depth: int = 16) -> Iterator[torch.Tensor]:
    """Yield every ``torch.Tensor`` reachable within ``max_depth`` via breadth-first traversal.

    Traverses ``tuple``, ``list``, ``set``, ``frozenset``, ``dict`` (including
    ``ModelOutput`` subclasses), and dataclass instances. Opaque mutable caches
    without dataclass/container structure are not introspected; callers owning
    opaque caches must add an explicit stream fence.

    Breadth-first traversal guarantees every aliased container is first visited
    at its minimum depth so a deep alias cannot hide tensors reachable along a
    shallower path.
    """
    seen_containers: set[int] = set()
    seen_tensors: set[int] = set()
    queue: deque[tuple[Any, int]] = deque([(obj, 0)])

    while queue:
        item, depth = queue.popleft()
        if item is None or depth > max_depth:
            continue
        if isinstance(item, torch.Tensor):
            tid = id(item)
            if tid not in seen_tensors:
                seen_tensors.add(tid)
                yield item
            continue
        if isinstance(item, (str, bytes, bytearray, int, float, bool)):
            continue
        cid = id(item)
        if cid in seen_containers:
            continue
        seen_containers.add(cid)
        next_depth = depth + 1
        if next_depth > max_depth:
            continue
        if isinstance(item, (tuple, list, set, frozenset)):
            for elem in item:
                queue.append((elem, next_depth))
        elif isinstance(item, dict):
            for val in item.values():
                queue.append((val, next_depth))
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            for f in dataclasses.fields(item):
                queue.append((getattr(item, f.name, None), next_depth))


def record_tensors_on_stream(obj: Any, stream: Any | None) -> None:
    """Record only storage owned by the device running this stream."""
    if stream is None:
        return
    for tensor in walk_tensors(obj):
        if tensor.device.type not in ("cpu", "meta") and tensor.device == stream.device:
            tensor.record_stream(stream)
