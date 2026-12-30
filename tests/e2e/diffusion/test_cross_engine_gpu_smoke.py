# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in GPU smoke tests for cross-engine diffusion lifecycle coverage.

These tests intentionally run each model in a fresh subprocess.  A model
process owns CUDA allocations that a pytest worker cannot reliably reclaim, so
the parent checks ``nvidia-smi`` after the child exits.  The suite is opt-in
because the three model tests load large local checkpoints and are unsuitable
for the normal CPU or unit-test jobs.

Run the complete local smoke with::

    VLLM_OMNI_RUN_GPU_SMOKE=1 \
    VLLM_OMNI_QWEN_MODEL=/path/to/Qwen-Image \
    VLLM_OMNI_WAN_MODEL=/path/to/Wan2.2-T2V-A14B-Diffusers \
    VLLM_OMNI_HUNYUAN_MODEL=/path/to/HunyuanImage-3.0-Instruct \
    pytest -s tests/e2e/diffusion/test_cross_engine_gpu_smoke.py

The Hunyuan case uses four visible GPUs by default.  Override per-model device
sets with ``VLLM_OMNI_{QWEN,WAN,HUNYUAN}_DEVICES``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.diffusion, pytest.mark.slow]

_RUN_ENV = "VLLM_OMNI_RUN_GPU_SMOKE"
_MEMORY_TOLERANCE_MIB = int(os.environ.get("VLLM_OMNI_GPU_RELEASE_TOLERANCE_MIB", "64"))
_RELEASE_TIMEOUT_S = float(os.environ.get("VLLM_OMNI_GPU_RELEASE_TIMEOUT_S", "45"))


def _require_opt_in() -> None:
    if os.environ.get(_RUN_ENV, "0").strip().lower() not in {"1", "true", "yes", "on"}:
        pytest.skip(f"set {_RUN_ENV}=1 to run local GPU smoke tests")


def _device_ids(value: str) -> list[int]:
    result = []
    for item in value.split(","):
        item = item.strip()
        if item:
            result.append(int(item))
    if not result:
        raise ValueError(f"GPU device list is empty: {value!r}")
    return result


def _gpu_memory_used(device: int) -> int:
    if shutil.which("nvidia-smi") is None:
        pytest.skip("nvidia-smi is required for GPU release assertions")
    completed = subprocess.run(
        [
            "nvidia-smi",
            f"--id={device}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(completed.stdout.strip().splitlines()[0])


def _assert_gpu_release(devices: list[int], before: dict[int, int]) -> None:
    deadline = time.monotonic() + _RELEASE_TIMEOUT_S
    last: dict[int, int] = {}
    while time.monotonic() < deadline:
        last = {device: _gpu_memory_used(device) for device in devices}
        if all(last[device] <= before[device] + _MEMORY_TOLERANCE_MIB for device in devices):
            return
        time.sleep(1.0)
    pytest.fail(
        "GPU memory was not released after the child process exited: "
        f"before={before}, after={last}, tolerance_mib={_MEMORY_TOLERANCE_MIB}"
    )


def _run_child(command: list[str], devices: str, artifact_dir: Path, timeout_s: float) -> None:
    visible_devices = _device_ids(devices)
    before = {device: _gpu_memory_used(device) for device in visible_devices}
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_path = artifact_dir / "stdout.log"
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": devices,
            # The test must exercise this checkout instead of an installed
            # vLLM-Omni package that may have a different vLLM minor version.
            "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[3]), os.environ.get("PYTHONPATH", "")]),
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_OMNI_HOST_MEMORY_GUARD": "1",
            "VLLM_OMNI_HOST_LOAD_SERIALIZE": "1",
            # Keep the test's host-side policy aligned with the production
            # startup guard used by StageRuntime.
            "VLLM_OMNI_HOST_MEMORY_GUARD_LOCK_PATH": str(artifact_dir / "memory_guard.lock"),
            "VLLM_OMNI_HOST_LOAD_LOCK_PATH": str(artifact_dir / "ordinary_load.lock"),
        }
    )
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            env=env,
            cwd=Path(__file__).resolve().parents[3],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
        )
    if completed.returncode:
        pytest.fail(f"GPU smoke child failed with exit code {completed.returncode}. See {log_path}")
    _assert_gpu_release(visible_devices, before)


def test_small_gpu_component_releases_memory(tmp_path: Path) -> None:
    """A fresh worker allocation must disappear after process teardown."""

    _require_opt_in()
    devices = os.environ.get("VLLM_OMNI_COMPONENT_DEVICES", "0")
    script = (
        "import torch; "
        "x=torch.empty((64,1024,1024),dtype=torch.float16,device='cuda'); "
        "x.fill_(1); torch.cuda.synchronize(); "
        "print(int(x.numel()), flush=True)"
    )
    _run_child([sys.executable, "-c", script], devices, tmp_path / "component", timeout_s=120)


@pytest.mark.parametrize(
    ("name", "model_env", "default_devices", "command_builder"),
    [
        (
            "qwen_image",
            "VLLM_OMNI_QWEN_MODEL",
            "0",
            lambda model, output: [
                sys.executable,
                "examples/offline_inference/text_to_image/text_to_image.py",
                "--model",
                model,
                "--enable-layerwise-offload",
                "--enforce-eager",
                "--height",
                "256",
                "--width",
                "256",
                "--num-inference-steps",
                "2",
                "--seed",
                "42",
                "--output",
                str(output),
            ],
        ),
        (
            "wan22",
            "VLLM_OMNI_WAN_MODEL",
            "0",
            lambda model, output: [
                sys.executable,
                "examples/offline_inference/text_to_video/text_to_video.py",
                "--model",
                model,
                "--enable-layerwise-offload",
                "--enforce-eager",
                "--height",
                "256",
                "--width",
                "256",
                "--num-frames",
                "5",
                "--fps",
                "8",
                "--num-inference-steps",
                "2",
                "--guidance-scale",
                "1",
                "--seed",
                "42",
                "--output",
                str(output),
            ],
        ),
        (
            "hunyuan_image3",
            "VLLM_OMNI_HUNYUAN_MODEL",
            "0,1,2,3",
            lambda model, output: [
                sys.executable,
                "examples/offline_inference/text_to_image/text_to_image.py",
                "--model",
                model,
                "--deploy-config",
                "vllm_omni/deploy/hunyuan_image3_dit.yaml",
                "--trust-remote-code",
                "--enable-expert-parallel",
                "--enforce-eager",
                "--height",
                "256",
                "--width",
                "256",
                "--num-inference-steps",
                "2",
                "--guidance-scale",
                "4",
                "--seed",
                "42",
                "--output",
                str(output),
            ],
        ),
    ],
    ids=["qwen-image", "wan22", "hunyuan-image3"],
)
def test_model_e2e_releases_gpu_memory(
    name: str,
    model_env: str,
    default_devices: str,
    command_builder,
    tmp_path: Path,
) -> None:
    """Run the smallest useful model path in isolation and verify teardown."""

    _require_opt_in()
    model = os.environ.get(model_env)
    if not model:
        pytest.skip(f"set {model_env} to a local checkpoint path")
    devices = os.environ.get(f"{model_env[:-6]}_DEVICES", default_devices)
    output_suffix = ".mp4" if name == "wan22" else ".png"
    output = tmp_path / f"{name}{output_suffix}"
    _run_child(command_builder(model, output), devices, tmp_path / name, timeout_s=1200)
    assert output.is_file() and output.stat().st_size > 0
