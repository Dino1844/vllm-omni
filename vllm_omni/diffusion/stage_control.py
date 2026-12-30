# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Control and shutdown policy shared by diffusion stages and the engine."""

# A cohort shuts its peers down in parallel. The outer engine must allow
# all three phases to finish before its ordinary stage teardown budget.
MP_SHUTDOWN_GRACE_S = 30.0
COHORT_TERMINATE_GRACE_S = 5.0
STAGE_PROCESS_JOIN_TIMEOUT_S = 2.0
COHORT_SHUTDOWN_TIMEOUT_S = MP_SHUTDOWN_GRACE_S + COHORT_TERMINATE_GRACE_S + STAGE_PROCESS_JOIN_TIMEOUT_S

HOST_LOCAL_METHODS = frozenset({"update_streaming_playback", "track_streaming_interaction", "release_streaming_output"})


def ensure_cohort_control_supported(method: str) -> None:
    """Reject generic worker controls that have no safe coupled-DP implementation."""
    if method != "check_health" and method not in HOST_LOCAL_METHODS:
        raise NotImplementedError(f"Independent diffusion DP does not support the control RPC {method!r}")
