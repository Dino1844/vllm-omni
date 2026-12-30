# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in GPU smoke tests for cross-engine diffusion lifecycle coverage.

These tests intentionally run each model in a fresh subprocess.  A model
process owns CUDA allocations that a pytest worker cannot reliably reclaim, so
the parent checks ``nvidia-smi`` after the child exits.  The suite is opt-in
because the model tests load large local checkpoints and are unsuitable
for the normal CPU or unit-test jobs.

Use node-local checkpoints where available. Qwen recovery starts a new
pair of workers that read the same checkpoint again. For example, with
the models on a local drive under ``$HOME/models``, run::

    VLLM_OMNI_RUN_GPU_SMOKE=1 \
    VLLM_OMNI_QWEN_MODEL="$HOME/models/Qwen-Image" \
    VLLM_OMNI_WAN_MODEL="$HOME/models/Wan2.2-T2V-A14B-Diffusers" \
    VLLM_OMNI_HUNYUAN_MODEL="$HOME/models/HunyuanImage-3.0-Instruct" \
    pytest -s tests/e2e/diffusion/test_cross_engine_gpu_smoke.py

The Hunyuan case uses four visible GPUs by default.  Override per-model device
sets with ``VLLM_OMNI_{QWEN,WAN,HUNYUAN}_DEVICES``. The Qwen HSDP recovery
case uses ``VLLM_OMNI_QWEN_DP_DEVICES`` and the dual-DiT warmup case uses
``VLLM_OMNI_WAN_DP_DEVICES`` (both default to ``0,1``).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.helpers.mark import hardware_marks, hardware_test

pytestmark = [pytest.mark.diffusion, pytest.mark.slow]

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


@hardware_test(res={"cuda": "L4"})
def test_small_gpu_component_releases_memory(tmp_path: Path) -> None:
    """A fresh worker allocation must disappear after process teardown."""

    _require_opt_in()
    devices = os.environ.get("VLLM_OMNI_COMPONENT_DEVICES", "0")
    script = (
        "import torch; "
        "x=torch.empty((64,1024,1024),dtype=torch.float16,device='cuda'); "
        "x.fill_(1); torch.accelerator.synchronize(); "
        "print(int(x.numel()), flush=True)"
    )
    _run_child([sys.executable, "-c", script], devices, tmp_path / "component", timeout_s=120)


@hardware_test(res={"cuda": "H100"}, num_cards=2)
def test_micro_benchmark_uses_real_worker_progress(tmp_path: Path) -> None:
    _require_opt_in()
    devices = os.environ.get("VLLM_OMNI_QWEN_DP_DEVICES", "0,1")
    output = tmp_path / "micro.json"
    command = [
        sys.executable,
        "-m",
        "tools.bench_cross_engine_dp",
        "--mode",
        "micro",
        "--num-blocks",
        "4",
        "--hidden-dim",
        "512",
        "--steps",
        "7,5",
        "--trials",
        "5",
        "--output",
        str(output),
    ]
    _run_child(command, devices, tmp_path / "micro", timeout_s=360)
    report = json.loads(output.read_text())
    assert report["passed"]
    assert report["collective_unit"] == "shared_forward_round"
    # A staggered 7/5-step workload should need fewer assists with the loop.
    # Wall time depends on the host and is deliberately not a pass criterion.
    assert (
        report["denoise_loop_on"]["total_collectives_median"] < report["denoise_loop_off"]["total_collectives_median"]
    )
    assert set(report["rank_results"]) == {"0", "1"}
    for rank, records in report["rank_results"].items():
        assert [r["denoise_loop"] for r in records] == [False, True] * 5
        for r in records:
            assert r["real_calls"] == (7 if rank == "0" else 5)
            assert r["total_collectives"] == r["real_calls"] + r["assist_calls"]
            assert 7 <= r["total_collectives"] <= 12
            assert r["max_abs_err"] < 1e-2


@pytest.mark.parametrize(
    ("name", "model_env", "default_devices", "command_builder"),
    [
        pytest.param(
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
                "--num-inference-steps",
                "2",
                "--seed",
                "42",
                "--output",
                str(output),
            ],
            marks=hardware_marks(res={"cuda": "H100"}, num_cards=1),
        ),
        pytest.param(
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
            marks=hardware_marks(res={"cuda": "H100"}, num_cards=1),
        ),
        pytest.param(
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
                "--num-inference-steps",
                "2",
                "--guidance-scale",
                "4",
                "--seed",
                "42",
                "--output",
                str(output),
            ],
            marks=hardware_marks(res={"cuda": "H100"}, num_cards=4),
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
    # Hunyuan maps smaller square requests to its 512x512 training bucket.
    side = 512 if name == "hunyuan_image3" else 256
    command = [*command_builder(model, output), "--height", str(side), "--width", str(side)]
    _run_child(command, devices, tmp_path / name, timeout_s=1200)
    if output_suffix == ".mp4":
        import av

        with av.open(str(output)) as video:
            assert [(frame.width, frame.height) for frame in video.decode(video=0)] == [(side, side)] * 5
    else:
        from PIL import Image

        with Image.open(output) as image:
            image.load()
            assert image.size == (side, side)


@hardware_test(res={"cuda": "H100"}, num_cards=2)
def test_wan_dual_dit_cross_engine_warmup(tmp_path: Path) -> None:
    """At shift 12 the old two-step startup only reached the high-noise DiT."""
    _require_opt_in()
    if not os.environ.get("VLLM_OMNI_WAN_MODEL"):
        pytest.skip("set VLLM_OMNI_WAN_MODEL to a local dual-DiT Wan checkpoint")
    devices = os.environ.get("VLLM_OMNI_WAN_DP_DEVICES", "0,1")
    script = (
        "import asyncio; "
        "from tests.e2e.diffusion.test_cross_engine_gpu_smoke import _run_wan_dual_dit; "
        "asyncio.run(_run_wan_dual_dit())"
    )
    _run_child([sys.executable, "-c", script], devices, tmp_path / "wan_dual_dit", timeout_s=1800)


async def _run_wan_dual_dit() -> None:
    import numpy as np

    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    service = AsyncOmni(
        model=os.environ["VLLM_OMNI_WAN_MODEL"],
        enforce_eager=True,
        step_execution=False,
        max_num_seqs=1,
        data_parallel_size=2,
        flow_shift=12.0,
        diffusion_dp_mode="cross_engine",
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        },
        init_timeout=1500,
        stage_init_timeout=1500,
    )

    async def generate(request_id: str, steps: int) -> np.ndarray:
        params = OmniDiffusionSamplingParams(
            height=256,
            width=256,
            num_frames=5,
            num_inference_steps=steps,
            seed=42,
            guidance_scale=1.0,
            guidance_scale_2=1.0,
            extra_args={"flow_shift": 3.0},
        )
        prompt = {"prompt": "Soft wind rippling across a blue mountain lake at sunrise.", "modalities": ["video"]}
        outputs = [out async for out in service.generate(prompt, request_id=request_id, sampling_params_list=[params])]
        frames = np.asarray(outputs[-1].images[0])
        assert frames.shape[-4:] == (5, 256, 256, 3) and np.isfinite(frames).all()
        return frames

    try:
        assert len(service.engine.stage_pools[0].clients) == 2
        solo = await generate("solo", 3)
        short, long = await asyncio.gather(generate("short", 3), generate("long", 6))
        np.testing.assert_array_equal(short, solo)
        np.testing.assert_array_equal(long, await generate("solo-long", 6))
    finally:
        service.shutdown()


@hardware_test(res={"cuda": "H100"}, num_cards=4)
def test_hunyuan_cross_engine_ep(tmp_path: Path) -> None:
    """Exercise real and assisting MoE forwards on the same four ranks."""
    _require_opt_in()
    if not os.environ.get("VLLM_OMNI_HUNYUAN_MODEL"):
        pytest.skip("set VLLM_OMNI_HUNYUAN_MODEL to a local checkpoint path")
    devices = os.environ.get("VLLM_OMNI_HUNYUAN_DEVICES", "0,1,2,3")
    script = (
        "import asyncio; "
        "from tests.e2e.diffusion.test_cross_engine_gpu_smoke import _run_hunyuan_ep; "
        "asyncio.run(_run_hunyuan_ep())"
    )
    _run_child([sys.executable, "-c", script], devices, tmp_path / "hunyuan_ep", timeout_s=1200)


async def _run_hunyuan_ep() -> None:
    from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    service = AsyncOmni(
        model=os.environ["VLLM_OMNI_HUNYUAN_MODEL"],
        deploy_config="vllm_omni/deploy/hunyuan_image3_dit.yaml",
        trust_remote_code=True,
        enforce_eager=True,
        step_execution=False,
        max_num_seqs=1,
        tensor_parallel_size=1,
        data_parallel_size=4,
        enable_expert_parallel=True,
        diffusion_dp_mode="cross_engine",
    )

    async def generate(index: int) -> None:
        params = OmniDiffusionSamplingParams(
            height=512, width=512, seed=index, num_inference_steps=2, guidance_scale=4.0
        )
        prompt = {"prompt": "A blue boat on a lake", "modalities": ["image"]}
        outputs = [
            out async for out in service.generate(prompt, request_id=f"ep-{index}", sampling_params_list=[params])
        ]
        images = extract_images_from_outputs(outputs)
        assert len(images) == 1 and images[0].size == (512, 512)

    try:
        assert service.engine.cohort_controller is not None
        assert len(service.engine.stage_pools[0].clients) == 4
        await generate(0)
        await asyncio.gather(generate(1), generate(2))
    finally:
        service.shutdown()


@hardware_test(res={"cuda": "H100"}, num_cards=2)
def test_qwen_hsdp_cohort_recovery(tmp_path: Path) -> None:
    """Exercise failure detection, 503 admission, real restart and GPU release."""
    _require_opt_in()
    model = os.environ.get("VLLM_OMNI_QWEN_MODEL")
    if not model:
        pytest.skip("set VLLM_OMNI_QWEN_MODEL to a local checkpoint path")
    devices = os.environ.get("VLLM_OMNI_QWEN_DP_DEVICES", "0,1")
    device_ids = _device_ids(devices)
    if len(device_ids) != 2 or device_ids[0] == device_ids[1]:
        pytest.skip("Qwen HSDP recovery requires two distinct devices")
    print(f"Qwen HSDP will load {model} at startup and again during recovery.", flush=True)
    script = (
        "import asyncio; "
        "from tests.e2e.diffusion.test_cross_engine_gpu_smoke import _run_qwen_recovery; "
        "asyncio.run(_run_qwen_recovery())"
    )
    _run_child([sys.executable, "-c", script], devices, tmp_path / "qwen_recovery", timeout_s=3900)


async def _run_qwen_recovery() -> None:
    from vllm.exceptions import GracefulHTTPError

    from vllm_omni.diffusion.data import DiffusionParallelConfig
    from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
    from vllm_omni.engine.cohort_controller import CohortState
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    os.environ["VLLM_OMNI_COHORT_MAX_RESTARTS"] = "1"
    os.environ["VLLM_OMNI_COHORT_RECOVERY_BACKOFF_S"] = "1"
    service = AsyncOmni(
        model=os.environ["VLLM_OMNI_QWEN_MODEL"],
        enforce_eager=True,
        step_execution=False,
        max_num_seqs=1,
        parallel_config=DiffusionParallelConfig(
            data_parallel_size=2,
            diffusion_dp_mode="cross_engine",
            use_hsdp=True,
            hsdp_data_parallel=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=2,
        ),
        init_timeout=1800,
        stage_init_timeout=1800,
    )

    async def generate(request_id: str):
        params = OmniDiffusionSamplingParams(
            height=256, width=256, seed=42, num_inference_steps=3, guidance_scale=1.0, true_cfg_scale=1.0
        )
        prompt = {"prompt": "a blue boat on the water under a cloudless sky", "modalities": ["image"]}
        outputs = [out async for out in service.generate(prompt, request_id=request_id, sampling_params_list=[params])]
        images = extract_images_from_outputs(outputs)
        assert len(images) == 1 and images[0].size == (256, 256)
        return images[0]

    try:
        engine = service.engine
        controller = engine.cohort_controller
        assert controller is not None
        pool = engine.stage_pools[0]
        (original,) = controller.cohorts_for_stage(0)
        old_procs = [client._proc_manager.proc for client in pool.clients]
        before = await generate("before")

        # Only stop this child's first local stage process. Its monitor must
        # detect the exit and the controller must retire the surviving peer.
        assert len(old_procs) == 2 and all(proc.is_alive() for proc in old_procs)
        old_procs[0].terminate()

        async def wait_for_state(expected: CohortState) -> None:
            while True:
                state = controller.cohort_states(0)[original.group_id]
                assert state is not CohortState.FAILED, pool.stage_unavailable_reason
                if state is expected:
                    return
                await asyncio.sleep(0.05)

        await asyncio.wait_for(wait_for_state(CohortState.RECOVERING), timeout=90)
        assert not original.has_pending_exits and original._store is None
        assert all(not proc.is_alive() for proc in old_procs)
        assert not pool.live_replica_ids() and pool.is_stage_unavailable
        with pytest.raises(GracefulHTTPError) as exc:
            await asyncio.wait_for(generate("during"), timeout=10)
        assert exc.value.http_status == 503
        await asyncio.wait_for(wait_for_state(CohortState.ACTIVE), timeout=1850)
        (replacement,) = controller.cohorts_for_stage(0)
        assert replacement.generation == original.generation + 1
        assert pool.live_replica_ids() == [0, 1] and not pool.is_stage_unavailable
        new_procs = [client._proc_manager.proc for client in pool.clients]
        assert all(proc.is_alive() for proc in new_procs)
        assert {proc.pid for proc in old_procs}.isdisjoint(proc.pid for proc in new_procs)
        after = await generate("after")
        assert before.tobytes() == after.tobytes(), "fixed-seed Qwen output changed after recovery"
        print(f"Recovered generation {replacement.generation} with identical pixels")
    finally:
        service.shutdown()
    assert not replacement.has_pending_exits and replacement._store is None
