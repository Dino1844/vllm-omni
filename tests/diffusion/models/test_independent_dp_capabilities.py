# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("pipeline", "backends"),
    [
        (Wan22Pipeline, frozenset({"dlo"})),
        (QwenImagePipeline, frozenset({"dlo", "hsdp"})),
    ],
)
def test_model_adapters_declare_independent_dp_backends(pipeline, backends):
    assert pipeline.independent_dp_backends == backends
