# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""RPC policy shared by stage routing, stage processes and direct engine calls."""

HOST_LOCAL_METHODS = frozenset({"update_streaming_playback", "track_streaming_interaction", "release_streaming_output"})


def ensure_cohort_control_supported(method: str) -> None:
    """Reject generic worker controls that have no safe coupled-DP implementation."""
    if method != "check_health" and method not in HOST_LOCAL_METHODS:
        raise NotImplementedError(f"Independent diffusion DP does not support the control RPC {method!r}")
