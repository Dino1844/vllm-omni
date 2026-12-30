# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage planning must stay independent of worker imports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


def test_stage_planning_does_not_load_cohort_workers():
    script = """
import sys
from vllm_omni.diffusion.data import shared_dp_backend

prefix = "vllm_omni.diffusion."
assert shared_dp_backend(object()) is None
assert prefix + "offloader.distributed_layerwise_backend" not in sys.modules

from vllm_omni.engine.stage_init_utils import independent_diffusion_dp_size
from vllm_omni.diffusion.distributed.cohort_control import GenerationFault
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

assert prefix + "hooks.component" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[3], check=True, timeout=120)
