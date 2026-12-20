# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request-time checks shared by the engine and worker entry points."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_omni.errors import OmniClientError

if TYPE_CHECKING:
    from vllm_omni.diffusion.request import OmniDiffusionRequest


def validate_cohort_request(request: OmniDiffusionRequest) -> None:
    """Reject dynamic adapters and block skipping before dispatch."""
    sampling = request.sampling_params
    if sampling.lora_request is not None:
        raise OmniClientError("Independent diffusion DP currently rejects request-time dynamic LoRA (lora_request)")
    from vllm_omni.diffusion.guidance.skip_layer_guidance import SkipLayerGuidanceConfig

    try:
        slg = SkipLayerGuidanceConfig.from_extra_args(sampling.extra_args)
    except (ValueError, OverflowError) as exc:
        raise OmniClientError(str(exc)) from exc
    if slg.enabled:
        raise OmniClientError(
            "Independent diffusion DP currently rejects request-time SLG (sampling_params.extra_args)"
        )
