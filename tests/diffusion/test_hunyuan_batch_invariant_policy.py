# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.data import requires_hunyuan_batch_invariance


@pytest.mark.parametrize(
    ("model_class_name", "diffusion_dp_mode", "expected"),
    [
        ("HunyuanImage3Pipeline", "cross_engine", True),
        ("HunyuanImage3Pipeline", "wave", False),
        ("Wan2_2Pipeline", "cross_engine", False),
        (None, "cross_engine", False),
    ],
)
def test_hunyuan_batch_invariance_is_limited_to_cross_engine_hunyuan(
    model_class_name, diffusion_dp_mode, expected
):
    config = SimpleNamespace(
        model_class_name=model_class_name,
        parallel_config=SimpleNamespace(diffusion_dp_mode=diffusion_dp_mode),
    )
    assert requires_hunyuan_batch_invariance(config) is expected
