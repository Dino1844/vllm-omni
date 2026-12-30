#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Quantitative GPU benchmarks for Cross-Engine diffusion DP.

Supports two reproducible benchmark modes:
1. ``micro``: Real multi-GPU NCCL + DLO AllGather + ``DPProgress`` benchmark
   comparing ``denoise_loop=False`` vs ``denoise_loop=True`` across alternating
   runs. Each reported collective counts a shared forward round. A round
   can issue many layer collectives.
2. ``qwen``: Run one ``Qwen-Image`` variant with HSDP or DLO. Supply a workload
   via ``--cases`` and use ``--baseline-dir`` for image verification. Without a
   baseline the report records timings and leaves verification pending.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
import queue
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

if __package__:
    from .compare_cross_engine import _compare_images
else:
    from compare_cross_engine import _compare_images


# ---------------------------------------------------------------------------
# Mode 1: Real Multi-GPU NCCL + DLO AllGather + DPProgress micro-benchmark
# ---------------------------------------------------------------------------


def _micro_worker(
    rank: int,
    world_size: int,
    port: int,
    *,
    num_blocks: int,
    hidden_dim: int,
    steps_per_rank: list[int],
    sampler_sleep_ms: float,
    stagger_ms: float,
    trials: int,
    result_queue: Any,
) -> None:
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec
    from vllm_omni.diffusion.distributed.parallel_state import get_world_group
    from vllm_omni.diffusion.forward_context import denoise_loop, set_forward_context
    from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery
    from vllm_omni.diffusion.offloader import enable_offload_backend
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    class _Block(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.fc1 = torch.nn.Linear(dim, dim, bias=False)
            self.fc2 = torch.nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(torch.nn.functional.gelu(self.fc1(x))) * 0.01

    class _DiT(torch.nn.Module):
        _layerwise_offload_blocks_attrs = ["blocks"]

        def __init__(self, dim: int, blocks: int) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Block(dim) for _ in range(blocks)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for block in self.blocks:
                x = block(x)
            return x

    class _BenchPipeline(torch.nn.Module, SupportsComponentDiscovery):
        independent_dp_backends = frozenset({"dlo"})
        _dit_modules: ClassVar[list[str]] = ["transformer"]
        _encoder_modules: ClassVar[list[str]] = []
        _vae_modules: ClassVar[list[str]] = []

        def __init__(self, dim: int, blocks: int) -> None:
            super().__init__()
            self.transformer = _DiT(dim, blocks)

    od_config = OmniDiffusionConfig(
        enforce_eager=True,
        step_execution=False,
        max_num_seqs=1,
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        },
        parallel_config=DiffusionParallelConfig(data_parallel_size=world_size, diffusion_dp_mode="cross_engine"),
    )
    worker = DiffusionWorker(
        local_rank=rank,
        rank=rank,
        od_config=od_config,
        skip_load_model=True,
        set_proc_title=False,
        bootstrap_spec=BootstrapSpec(
            generation=0,
            master_addr="127.0.0.1",
            master_port=port,
            dp_rank=rank,
            dp_size=world_size,
            startup_timeout_s=60.0,
        ),
    )
    try:
        device = worker.device
        runner = worker.model_runner
        assert runner is not None and device is not None
        torch.manual_seed(1234)
        pipeline = _BenchPipeline(hidden_dim, num_blocks).to(dtype=torch.bfloat16)
        golden = copy.deepcopy(pipeline).to(device=device)

        runner.pipeline, runner.offload_backend = enable_offload_backend(od_config, pipeline, device=device)
        pipeline = runner.pipeline
        worker._start_dp()
        progress = worker._dp
        assert progress is not None

        x_init = torch.randn((4, 128, hidden_dim), device=device, dtype=torch.bfloat16)

        def _warmup() -> None:
            with torch.no_grad(), progress.request(), set_forward_context(worker.vllm_config, od_config):
                _ = pipeline.transformer(x_init)

        progress.warmup(_warmup, timeout_s=60.0)
        (metrics,) = progress.metrics
        # A short rank can still assist its peer on the shared device group
        # while its request thread waits at a trial boundary. Use CPU barriers.
        control_group = get_world_group()

        # Reference uses the same weights, without sharding.
        my_steps = steps_per_rank[rank]
        with torch.no_grad():
            expected = x_init.clone()
            for _ in range(my_steps):
                expected = golden.transformer(expected)
            torch.accelerator.synchronize(device)

        records: list[dict[str, Any]] = []
        # Alternating A/B order across trials: (False, True, False, True, ...)
        schedule = [mode for _ in range(trials) for mode in (False, True)]
        for run_idx, use_denoise_loop in enumerate(schedule):
            control_group.barrier()
            torch.accelerator.synchronize(device)
            real_before, assist_before = metrics.real_steps, metrics.assist_steps
            control_group.barrier()

            t0 = time.perf_counter()
            if rank > 0 and stagger_ms > 0:
                time.sleep((stagger_ms * rank) / 1000.0)

            with torch.no_grad(), progress.request(), set_forward_context(worker.vllm_config, od_config):
                x = x_init.clone()
                with denoise_loop(enabled=use_denoise_loop):
                    for step in range(my_steps):
                        x = pipeline.transformer(x)
                        if step + 1 < my_steps and sampler_sleep_ms > 0:
                            # Simulate rank-local scheduler/CFG host work between denoise calls.
                            time.sleep(sampler_sleep_ms / 1000.0)
            torch.accelerator.synchronize(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            max_abs_err = float((x - expected).abs().max().item())
            control_group.barrier()
            makespan_ms = (time.perf_counter() - t0) * 1000.0

            # The same counters drive worker telemetry. A round is one real
            # or assisting forward, independent of the number of sharded blocks.
            real_rounds = metrics.real_steps - real_before
            assist_rounds = metrics.assist_steps - assist_before
            if real_rounds != my_steps or not math.isfinite(max_abs_err):
                raise RuntimeError(f"Invalid result on rank {rank}: {real_rounds=} expected {my_steps}, {max_abs_err=}")
            records.append(
                {
                    "run_idx": run_idx,
                    "denoise_loop": use_denoise_loop,
                    "rank": rank,
                    "steps": my_steps,
                    "real_calls": real_rounds,
                    "assist_calls": assist_rounds,
                    "total_collectives": real_rounds + assist_rounds,
                    "rank_elapsed_ms": round(elapsed_ms, 2),
                    "makespan_ms": round(makespan_ms, 2),
                    "max_abs_err": max_abs_err,
                }
            )

        worker.wait_for_shutdown(timeout_s=30.0)
        result_queue.put((rank, records))
    finally:
        worker.shutdown()


def run_micro_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    world_size = args.dp_size
    steps = [int(x) for x in args.steps.split(",")]
    if len(steps) != world_size:
        raise ValueError(f"--steps must have {world_size} comma-separated entries, got {steps}")
    if world_size < 2 or min(*steps, args.trials, args.num_blocks, args.hidden_dim) <= 0:
        raise ValueError("micro requires at least two ranks and positive steps, trials, blocks and hidden size")
    if not all(math.isfinite(ms) and ms >= 0 for ms in (args.stagger_ms, args.sampler_sleep_ms)):
        raise ValueError("stagger and sampler sleep must be finite, nonnegative durations")
    if os.environ.get("VLLM_OMNI_DP_DENOISE_LOOP", "1").strip().lower() in {"0", "false", "off", "no"}:
        raise ValueError("micro requires VLLM_OMNI_DP_DENOISE_LOOP enabled to compare both modes")
    # Own the rendezvous for the whole run, as the stage launcher does.
    store = dist.TCPStore("127.0.0.1", 0, world_size=None, is_master=True, wait_for_workers=False)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_micro_worker,
            args=(rank, world_size, store.port),
            kwargs={
                "num_blocks": args.num_blocks,
                "hidden_dim": args.hidden_dim,
                "steps_per_rank": steps,
                "sampler_sleep_ms": args.sampler_sleep_ms,
                "stagger_ms": args.stagger_ms,
                "trials": args.trials,
                "result_queue": q,
            },
        )
        for rank in range(world_size)
    ]
    per_rank: dict[int, list[dict[str, Any]]] = {}
    deadline = time.monotonic() + 300.0
    try:
        for p in procs:
            p.start()
        while len(per_rank) < world_size:
            try:
                rank, records = q.get(timeout=0.5)
            except queue.Empty:
                for p in procs:
                    if p.exitcode not in (0, None):
                        raise RuntimeError(f"Micro worker exited early with code {p.exitcode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Micro benchmark timed out waiting for workers")
                continue
            if rank not in range(world_size) or rank in per_rank or len(records) != 2 * args.trials:
                raise RuntimeError(f"Invalid micro benchmark results from rank {rank}")
            per_rank[rank] = records
        for p in procs:
            p.join(timeout=60)
            if p.exitcode != 0:
                raise RuntimeError(f"Micro worker exited with code {p.exitcode}")
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.pid is not None:
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join()
        q.close()

    for trial in zip(*(per_rank[rank] for rank in range(world_size))):
        if len({r["total_collectives"] for r in trial}) != 1:
            raise RuntimeError(f"Ranks disagree on shared forward counts: {trial}")

    def _summarize(enabled: bool) -> dict[str, Any]:
        runs_r0 = [r for r in per_rank[0] if r["denoise_loop"] is enabled]
        makespans = [r["makespan_ms"] for r in runs_r0]
        total_collectives = [r["total_collectives"] for r in runs_r0]
        assists_r0 = [r["assist_calls"] for r in runs_r0]
        assists_by_rank = {
            f"rank{rank}": [r["assist_calls"] for r in per_rank[rank] if r["denoise_loop"] is enabled]
            for rank in range(world_size)
        }
        max_err = max(
            r["max_abs_err"] for rank in range(world_size) for r in per_rank[rank] if r["denoise_loop"] is enabled
        )
        ideal_collectives = max(steps)
        return {
            "runs": len(runs_r0),
            "ideal_collectives": ideal_collectives,
            "total_collectives_median": statistics.median(total_collectives),
            "total_collectives_range": [min(total_collectives), max(total_collectives)],
            "amplification_ratio": round(statistics.median(total_collectives) / ideal_collectives, 3),
            "rank0_assists_median": statistics.median(assists_r0),
            "assists_by_rank": assists_by_rank,
            "makespan_ms_median": round(statistics.median(makespans), 2),
            "makespan_ms_range": [round(min(makespans), 2), round(max(makespans), 2)],
            "max_abs_err": max_err,
            "errors": 0 if max_err < 1e-2 else 1,
        }

    off_summary = _summarize(False)
    on_summary = _summarize(True)
    speedup = off_summary["makespan_ms_median"] / on_summary["makespan_ms_median"]
    collective_reduction = 1.0 - (on_summary["total_collectives_median"] / off_summary["total_collectives_median"])
    return {
        "mode": "micro_nccl_dlo_dp_progress",
        "collective_unit": "shared_forward_round",
        "config": {
            "dp_size": world_size,
            "num_blocks": args.num_blocks,
            "hidden_dim": args.hidden_dim,
            "steps_per_rank": steps,
            "sampler_sleep_ms": args.sampler_sleep_ms,
            "stagger_ms": args.stagger_ms,
            "trials_per_side": args.trials,
        },
        "rank_results": per_rank,
        "denoise_loop_off": off_summary,
        "denoise_loop_on": on_summary,
        "makespan_speedup": round(speedup, 3),
        "collective_reduction_pct": round(collective_reduction * 100.0, 2),
    }


# ---------------------------------------------------------------------------
# Mode 2: Real Qwen-Image 2-GPU End-to-End Benchmark
# ---------------------------------------------------------------------------


def _sample_gpu_memory_mib(gpu_indices: list[int], stop_evt: threading.Event, peak_out: dict[int, int]) -> None:
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            )
            for line in out.strip().splitlines():
                idx_s, mem_s = [p.strip() for p in line.split(",")]
                idx, mem = int(idx_s), int(mem_s)
                if idx in gpu_indices:
                    peak_out[idx] = max(peak_out.get(idx, 0), mem)
        except Exception:
            pass
        stop_evt.wait(0.25)


def _extract_first_pil(outputs: list[Any]) -> Image.Image:
    from diffusers.utils import numpy_to_pil

    from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs

    images = None
    for output in outputs:
        images = getattr(output, "images", None)
        if images:
            break
    if not images:
        images = extract_images_from_outputs(outputs)
    if not images:
        raise ValueError("No images found in vLLM-Omni output.")
    first = images[0]
    if isinstance(first, np.ndarray):
        first = numpy_to_pil(first)[0]
    return first


def _validate_qwen_output_paths(output_dir: Path, baseline_dir: Path | None, repeats: int) -> None:
    """Reject output and baseline directories that could overwrite evidence."""
    if baseline_dir is None:
        return

    baseline = baseline_dir.resolve()
    output_dirs = [output_dir.resolve()]
    output_dirs.extend((output_dir / f"repeat-{rep}").resolve() for rep in range(1, repeats))
    for output in output_dirs:
        if output == baseline or output.is_relative_to(baseline) or baseline.is_relative_to(output):
            raise ValueError("baseline and every repeat output directory must be separate")


async def _run_qwen_variant(
    *,
    model_path: str,
    cases: list[dict[str, Any]],
    dp_mode: str,
    dp_size: int,
    backend: str,
    repeats: int,
    init_timeout: int,
    output_dir: Path,
    baseline_dir: Path | None,
) -> dict[str, Any]:
    from vllm_omni.diffusion.data import DiffusionParallelConfig
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    if not cases or repeats < 1:
        raise ValueError("Qwen requires nonempty cases and at least one repeat")
    ids = [case["id"] for case in cases]
    if any(not isinstance(cid, str) or not cid.strip() or cid != Path(cid).name or cid == ".." for cid in ids):
        raise ValueError("case IDs must be nonempty file names")
    if len(set(ids)) != len(ids):
        raise ValueError("case IDs must be unique")
    _validate_qwen_output_paths(output_dir, baseline_dir, repeats)

    if backend == "hsdp":
        parallel_config = DiffusionParallelConfig(
            data_parallel_size=dp_size,
            diffusion_dp_mode=dp_mode,
            use_hsdp=True,
            hsdp_data_parallel=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=dp_size,
        )
        extra_kwargs: dict[str, Any] = {}
    elif backend == "dlo":
        parallel_config = DiffusionParallelConfig(
            data_parallel_size=dp_size,
            diffusion_dp_mode=dp_mode,
        )
        extra_kwargs = {
            "diffusion_offload_config": {
                "mode": "layer",
                "components": ["dit"],
                "layer_options": {"dit": {"weight_transfer": "allgather"}},
            },
        }
    else:
        raise ValueError(f"Unsupported backend {backend!r}")

    omni_kwargs: dict[str, Any] = {
        "model": model_path,
        "enforce_eager": True,
        "step_execution": False,
        "max_num_seqs": 1 if dp_mode == "cross_engine" else dp_size,
        "parallel_config": parallel_config,
        "init_timeout": init_timeout,
        "stage_init_timeout": init_timeout,
        **extra_kwargs,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    t_init0 = time.perf_counter()
    engine = AsyncOmni(**omni_kwargs)
    init_s = time.perf_counter() - t_init0

    def _build(case: dict[str, Any]):
        prompt_dict: dict[str, Any] = {"prompt": case["prompt"], "modalities": ["image"]}
        if case.get("negative_prompt") is not None:
            prompt_dict["negative_prompt"] = case["negative_prompt"]
        sp = OmniDiffusionSamplingParams(
            height=int(case["height"]),
            width=int(case["width"]),
            seed=int(case["seed"]),
            guidance_scale=float(case.get("guidance_scale", 1.0)),
            true_cfg_scale=float(case.get("true_cfg_scale", 4.0)),
            num_inference_steps=int(case["num_inference_steps"]),
            num_outputs_per_prompt=1,
        )
        return prompt_dict, [sp]

    run_summaries: list[dict[str, Any]] = []
    verification: dict[str, Any] = {}
    errors = 0
    try:
        # Run 1 warmup pass (1 short request) + `repeats` timed concurrent heterogeneous passes.
        warm_prompt, warm_sp = _build(cases[-1])
        async for _ in engine.generate(warm_prompt, request_id="bench-warmup", sampling_params_list=warm_sp):
            pass

        for rep in range(repeats):
            per_case: dict[str, dict[str, Any]] = {}
            images: dict[str, Image.Image] = {}
            repeat_dir = output_dir if rep == 0 else output_dir / f"repeat-{rep}"
            repeat_dir.mkdir(exist_ok=True)
            t_wall0 = time.perf_counter()

            async def _run_one(case: dict[str, Any], stagger_s: float) -> None:
                nonlocal errors
                if stagger_s > 0:
                    await asyncio.sleep(stagger_s)
                cid = case["id"]
                prompt_dict, sp_list = _build(case)
                t0 = time.perf_counter()
                try:
                    outs: list[Any] = []
                    async for out in engine.generate(
                        prompt_dict, request_id=f"{cid}-r{rep}", sampling_params_list=sp_list
                    ):
                        outs.append(out)
                    elapsed = time.perf_counter() - t0
                    image = _extract_first_pil(outs)
                    if image.size != (sp_list[0].width, sp_list[0].height):
                        raise ValueError(f"Unexpected image size for {cid}: {image.size}")
                    images[cid] = image
                    per_case[cid] = {
                        "latency_s": round(elapsed, 4),
                        "status": "ok",
                        "seed": sp_list[0].seed,
                        "prompt": case["prompt"],
                        "negative_prompt": case.get("negative_prompt"),
                        "height": sp_list[0].height,
                        "width": sp_list[0].width,
                        "steps": sp_list[0].num_inference_steps,
                        "guidance_scale": sp_list[0].guidance_scale,
                        "true_cfg_scale": sp_list[0].true_cfg_scale,
                    }
                except Exception as exc:
                    errors += 1
                    per_case[cid] = {"latency_s": round(time.perf_counter() - t0, 4), "status": f"error: {exc}"}

            # Stagger request arrivals slightly (0s, 0.25s, 0.5s) to exercise realistic heterogeneous arrival.
            await asyncio.gather(*(_run_one(case, idx * 0.25) for idx, case in enumerate(cases)))
            wall_s = time.perf_counter() - t_wall0
            # Image encoding and verification are outside the timed workload.
            for cid, img in images.items():
                out_path = repeat_dir / f"{cid}.png"
                img.save(out_path)
                per_case[cid]["image_path"] = str(out_path.relative_to(output_dir.parent))
                if baseline_dir is not None:
                    key = cid if rep == 0 else f"repeat-{rep}/{cid}"
                    verification[key] = _compare_images(baseline_dir / f"{cid}.png", out_path, expected_size=img.size)
            run_summaries.append({"repeat": rep, "wall_s": round(wall_s, 4), "cases": per_case})
    finally:
        engine.shutdown()

    passed = None
    if errors:
        passed = False
    elif baseline_dir is not None:
        passed = len(verification) == repeats * len(cases) and all(v["passed"] for v in verification.values())

    walls = [r["wall_s"] for r in run_summaries]
    return {
        "dp_mode": dp_mode,
        "backend": backend,
        "dp_size": dp_size,
        "denoise_loop_env": os.environ.get("VLLM_OMNI_DP_DENOISE_LOOP", "1"),
        "init_s": round(init_s, 3),
        "repeats": repeats,
        "wall_s_median": round(statistics.median(walls), 4),
        "wall_s_range": [round(min(walls), 4), round(max(walls), 4)],
        "throughput_req_per_s": round(len(cases) / statistics.median(walls), 4),
        "errors": errors,
        "runs": run_summaries,
        "verification": verification,
        "verification_status": "UNVERIFIED" if passed is None else ("PASS" if passed else "FAIL"),
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["micro", "qwen"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dp-size", type=int, default=2)
    # Micro mode args
    parser.add_argument("--num-blocks", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--steps", type=str, default="20,16")
    parser.add_argument("--sampler-sleep-ms", type=float, default=6.0)
    parser.add_argument("--stagger-ms", type=float, default=3.0)
    parser.add_argument("--trials", type=int, default=5)
    # Qwen mode args
    parser.add_argument("--cases", type=Path, help="Qwen workload JSON with model_path and cases")
    parser.add_argument(
        "--baseline-dir", type=Path, help="Compare every repeat against <case_id>.png in this directory"
    )
    parser.add_argument("--dp-mode", choices=["cross_engine", "wave"], default="cross_engine")
    parser.add_argument("--backend", choices=["hsdp", "dlo"], default="hsdp")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--init-timeout", type=int, default=1800)
    parser.add_argument("--gpu-indices", type=str, default="0,1")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "micro":
        result = run_micro_benchmark(args)
        result["passed"] = not any(result[key]["errors"] for key in ("denoise_loop_on", "denoise_loop_off"))
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        return 0 if result["passed"] else 1

    if args.cases is None:
        parser.error("--mode qwen requires --cases")
    spec = json.loads(args.cases.read_text(encoding="utf-8"))
    gpu_indices = [int(x.strip()) for x in args.gpu_indices.split(",") if x.strip()]
    peak_mib: dict[int, int] = {}
    stop_evt = threading.Event()
    sampler = threading.Thread(target=_sample_gpu_memory_mib, args=(gpu_indices, stop_evt, peak_mib), daemon=True)
    sampler.start()
    try:
        result = asyncio.run(
            _run_qwen_variant(
                model_path=spec["model_path"],
                cases=spec["cases"],
                dp_mode=args.dp_mode,
                dp_size=args.dp_size,
                backend=args.backend,
                repeats=args.repeats,
                init_timeout=args.init_timeout,
                output_dir=args.output.parent / args.output.stem,
                baseline_dir=args.baseline_dir,
            )
        )
    finally:
        stop_evt.set()
        sampler.join(timeout=3)

    result["peak_gpu_mib"] = peak_mib
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return int(result["errors"] > 0 or result["passed"] is False)


if __name__ == "__main__":
    raise SystemExit(main())
