#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Quantitative GPU benchmarks for Cross-Engine diffusion DP.

Supports two reproducible benchmark modes:
1. ``micro``: Real multi-GPU NCCL + DLO AllGather + ``DPProgress`` benchmark
   comparing ``denoise_loop=False`` vs ``denoise_loop=True`` across alternating
   runs to directly measure collective amplification (assist count) and makespan.
2. ``qwen``: Real ``Qwen-Image`` end-to-end 2-GPU benchmark comparing
   ``cross_engine`` (with and without ``denoise_loop``) against ``wave`` DP on
   identical HSDP sharding, with output image parity checks and peak VRAM.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image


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
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import denoise_loop, set_forward_context
    from vllm_omni.diffusion.offloader.base import OffloadConfig
    from vllm_omni.diffusion.offloader.config import (
        DIT_COMPONENT,
        TEXT_ENCODER_COMPONENT,
        DLOTransfer,
        OffloadStrategy,
    )
    from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadBackend
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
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

    class _BenchPipeline(torch.nn.Module):
        independent_dp_backends = frozenset({"dlo"})
        _dit_modules = ["transformer"]
        _encoder_modules: list[str] = []
        _vae_modules: list[str] = []

        def __init__(self, dim: int, blocks: int) -> None:
            super().__init__()
            self.transformer = _DiT(dim, blocks)

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    store = dist.TCPStore("127.0.0.1", port, world_size, is_master=(rank == 0), timeout=timedelta(seconds=60))
    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=rank,
        backend="nccl",
        store=dist.PrefixStore("micro_bench", store),
    )
    initialize_model_parallel(data_parallel_size=world_size, backend="nccl")

    backend: DistributedLayerwiseOffloadBackend | None = None
    worker: DiffusionWorker | None = None
    try:
        torch.manual_seed(1234)
        pipeline = _BenchPipeline(hidden_dim, num_blocks).to(dtype=torch.bfloat16)
        golden = copy.deepcopy(pipeline).to(device=device)

        cfg = OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=True,
            dp_size=world_size,
            dlo_use_allgather=True,
            components=frozenset({DIT_COMPONENT}),
            dlo_transfers={
                DIT_COMPONENT: DLOTransfer.ALLGATHER,
                TEXT_ENCODER_COMPONENT: DLOTransfer.RANK_LOCAL,
            },
            independent_requests=True,
        )
        backend = DistributedLayerwiseOffloadBackend(cfg, device)
        backend.enable(pipeline)

        od_config = OmniDiffusionConfig(
            model="micro-bench",
            enforce_eager=True,
            step_execution=False,
            max_num_seqs=1,
            enable_distributed_layerwise_offload=True,
            parallel_config=DiffusionParallelConfig(
                data_parallel_size=world_size,
                diffusion_dp_mode="cross_engine",
            ),
        )
        runner = object.__new__(DiffusionModelRunner)
        runner.od_config = od_config
        runner.pipeline = pipeline
        runner.offload_backend = backend
        runner._install_private_cancellation_hooks = lambda *_a, **_k: None

        worker = object.__new__(DiffusionWorker)
        worker.model_runner = runner
        worker.device = device
        worker.bootstrap_spec = BootstrapSpec(
            generation=0,
            master_addr="127.0.0.1",
            master_port=port,
            dp_rank=rank,
            dp_size=world_size,
        )

        counters = {"dit_forward": 0, "assist": 0}
        orig_prefetch = backend.prefetch_dit
        orig_dit_forward = backend.dit_forward

        def _counted_prefetch(index: int = 0) -> None:
            counters["assist"] += 1
            return orig_prefetch(index)

        def _counted_dit_forward(index: int = 0):
            counters["dit_forward"] += 1
            return orig_dit_forward(index)

        backend.prefetch_dit = _counted_prefetch  # type: ignore[method-assign]
        backend.dit_forward = _counted_dit_forward  # type: ignore[method-assign]

        worker._start_dp()

        x_init = torch.randn((4, 128, hidden_dim), device=device, dtype=torch.bfloat16)

        def _warmup() -> None:
            with torch.no_grad(), worker._dp.request(), set_forward_context(None, od_config):
                _ = pipeline.transformer(x_init)

        worker._dp.warmup(_warmup, timeout_s=60.0)

        # Compute golden final outputs for exactness verification (question 4 & 7).
        my_steps = steps_per_rank[rank]
        with torch.no_grad():
            expected = x_init.clone()
            for _ in range(my_steps):
                expected = golden.transformer(expected)
            torch.cuda.synchronize(device)

        records: list[dict[str, Any]] = []
        # Alternating A/B order across trials: (False, True, False, True, ...)
        schedule = [mode for _ in range(trials) for mode in (False, True)]
        for run_idx, use_denoise_loop in enumerate(schedule):
            dist.barrier()
            torch.cuda.synchronize(device)
            counters["dit_forward"] = 0
            counters["assist"] = 0
            dist.barrier()

            t0 = time.perf_counter()
            if rank > 0 and stagger_ms > 0:
                time.sleep((stagger_ms * rank) / 1000.0)

            with torch.no_grad(), worker._dp.request(), set_forward_context(None, od_config):
                x = x_init.clone()
                with denoise_loop(enabled=use_denoise_loop):
                    for step in range(my_steps):
                        x = pipeline.transformer(x)
                        if step + 1 < my_steps and sampler_sleep_ms > 0:
                            # Simulate rank-local scheduler/CFG host work between denoise calls.
                            time.sleep(sampler_sleep_ms / 1000.0)
            torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            max_abs_err = float((x - expected).abs().max().item())
            dist.barrier()
            makespan_ms = (time.perf_counter() - t0) * 1000.0

            # Note: prefetch_dit() enters dit_forward(), so dit_forward counts ALL
            # collective rounds (real + assist) on this rank.
            total_rounds = counters["dit_forward"]
            assist_rounds = counters["assist"]
            real_rounds = total_rounds - assist_rounds
            records.append(
                {
                    "run_idx": run_idx,
                    "denoise_loop": use_denoise_loop,
                    "rank": rank,
                    "steps": my_steps,
                    "real_calls": real_rounds,
                    "assist_calls": assist_rounds,
                    "total_collectives": total_rounds,
                    "rank_elapsed_ms": round(elapsed_ms, 2),
                    "makespan_ms": round(makespan_ms, 2),
                    "max_abs_err": max_abs_err,
                }
            )

        worker.wait_for_shutdown(timeout_s=30.0)
        result_queue.put((rank, records))
    finally:
        if worker is not None and getattr(worker, "_dp", None) is not None:
            worker._dp.close()
        if backend is not None and backend.enabled:
            backend.disable()
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def _open_tcp_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def run_micro_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    world_size = args.dp_size
    steps = [int(x) for x in args.steps.split(",")]
    if len(steps) != world_size:
        raise ValueError(f"--steps must have {world_size} comma-separated entries, got {steps}")
    port = _open_tcp_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_micro_worker,
            args=(rank, world_size, port),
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
    for p in procs:
        p.start()
    per_rank: dict[int, list[dict[str, Any]]] = {}
    deadline = time.monotonic() + 300.0
    while len(per_rank) < world_size:
        try:
            r, recs = q.get(timeout=0.5)
            per_rank[r] = recs
        except Exception:
            for p in procs:
                if not p.is_alive() and p.exitcode not in (0, None):
                    for other in procs:
                        if other.is_alive():
                            other.terminate()
                    raise RuntimeError(f"Micro worker exited early with code {p.exitcode}")
            if time.monotonic() >= deadline:
                for other in procs:
                    if other.is_alive():
                        other.terminate()
                raise TimeoutError("Micro benchmark timed out waiting for workers")
    for p in procs:
        p.join(timeout=60)
        if p.exitcode != 0:
            raise RuntimeError(f"Micro worker exited with code {p.exitcode}")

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
        "config": {
            "dp_size": world_size,
            "num_blocks": args.num_blocks,
            "hidden_dim": args.hidden_dim,
            "steps_per_rank": steps,
            "sampler_sleep_ms": args.sampler_sleep_ms,
            "stagger_ms": args.stagger_ms,
            "trials_per_side": args.trials,
        },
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


def _compare_images(base_path: Path, cand_path: Path, *, min_psnr: float = 35.0, max_mae: float = 2.0) -> dict[str, Any]:
    if not base_path.exists():
        return {"status": "MISSING_BASELINE", "passed": False}
    if not cand_path.exists():
        return {"status": "MISSING_CANDIDATE", "passed": False}
    base_img = Image.open(base_path).convert("RGB")
    cand_img = Image.open(cand_path).convert("RGB")
    if base_img.size != cand_img.size:
        return {"status": "SIZE_MISMATCH", "passed": False}
    base_arr = np.asarray(base_img, dtype=np.float64)
    cand_arr = np.asarray(cand_img, dtype=np.float64)
    diff = np.abs(base_arr - cand_arr)
    mae = float(diff.mean())
    mse = float(np.mean((base_arr - cand_arr) ** 2))
    max_diff = int(diff.max())
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10((255.0**2) / mse))
    passed = psnr >= min_psnr and mae <= max_mae
    return {
        "status": "EXACT" if max_diff == 0 else ("PASS" if passed else "FAIL"),
        "passed": passed,
        "psnr_db": None if math.isinf(psnr) else round(psnr, 3),
        "psnr_inf": math.isinf(psnr),
        "mae": round(mae, 5),
        "max_abs_diff": max_diff,
    }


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
        extra_kwargs = {"enable_distributed_layerwise_offload": True}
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
    errors = 0
    try:
        # Run 1 warmup pass (1 short request) + `repeats` timed concurrent heterogeneous passes.
        warm_prompt, warm_sp = _build(cases[-1])
        async for _ in engine.generate(warm_prompt, request_id="bench-warmup", sampling_params_list=warm_sp):
            pass

        for rep in range(repeats):
            per_case: dict[str, dict[str, Any]] = {}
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
                    async for out in engine.generate(prompt_dict, request_id=f"{cid}-r{rep}", sampling_params_list=sp_list):
                        outs.append(out)
                    elapsed = time.perf_counter() - t0
                    img = _extract_first_pil(outs)
                    out_path = output_dir / f"{cid}.png"
                    if rep == 0:
                        img.save(out_path)
                    per_case[cid] = {"latency_s": round(elapsed, 4), "status": "ok", "image_path": str(out_path)}
                except Exception as exc:
                    errors += 1
                    per_case[cid] = {"latency_s": round(time.perf_counter() - t0, 4), "status": f"error: {exc}"}

            # Stagger request arrivals slightly (0s, 0.25s, 0.5s) to exercise realistic heterogeneous arrival.
            await asyncio.gather(*(_run_one(case, idx * 0.25) for idx, case in enumerate(cases)))
            wall_s = time.perf_counter() - t_wall0
            run_summaries.append({"repeat": rep, "wall_s": round(wall_s, 4), "cases": per_case})
    finally:
        engine.shutdown()

    verification: dict[str, Any] = {}
    if baseline_dir is not None:
        for case in cases:
            cid = case["id"]
            verification[cid] = _compare_images(baseline_dir / f"{cid}.png", output_dir / f"{cid}.png")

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
    parser.add_argument("--cases", type=Path, default=Path("/home/jiacheng/dep-work/qwen_benchmark/cases_qwen.json"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("/home/jiacheng/dep-work/qwen_benchmark/baseline_1gpu"))
    parser.add_argument("--dp-mode", choices=["cross_engine", "wave"], default="cross_engine")
    parser.add_argument("--backend", choices=["hsdp", "dlo"], default="hsdp")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--init-timeout", type=int, default=1800)
    parser.add_argument("--gpu-indices", type=str, default="0,1")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "micro":
        result = run_micro_benchmark(args)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        return 0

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
                baseline_dir=args.baseline_dir if args.baseline_dir.exists() else None,
            )
        )
    finally:
        stop_evt.set()
        sampler.join(timeout=3)

    result["peak_gpu_mib"] = peak_mib
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
