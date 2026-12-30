#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare fixed-workload image outputs from two independent engine runs.

The benchmark runner intentionally owns engine startup and request execution.
This entrypoint owns the cross-engine evidence step. It checks that both reports
used the same case metadata, then compares the saved images pairwise and writes
one machine-readable summary. It performs no model loading and starts no GPU
worker, which makes it safe to run after either engine has been shut down.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_WORKLOAD_FIELDS = ("seed", "height", "width", "steps", "prompt", "guidance_scale", "true_cfg_scale", "negative_prompt")


def _read_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        report = json.load(handle)
    if not isinstance(report, dict):
        raise ValueError(f"report must be a JSON object: {path}")
    return report


def _image_path(report_path: Path, scenario: str, case: str, request: dict[str, Any]) -> Path | None:
    directory = report_path.parent
    if raw := request.get("image_path"):
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = directory / candidate
        if candidate.is_file():
            return candidate
        # A copied report may still refer to the original host's absolute path.
        if Path(raw).is_absolute():
            for local in (directory / candidate.name, directory / "images" / scenario / candidate.name):
                if local.is_file():
                    return local
        return None
    fallback = directory / "images" / scenario / f"{case}.png"
    return fallback if fallback.is_file() else None


def _failed(record: dict[str, Any]) -> bool:
    return bool(
        record.get("errors")
        or record.get("num_errors")
        or record.get("error")
        or record.get("failed")
        or record.get("success") is False
        or record.get("passed") is False
        or record.get("verification_status") == "FAIL"
        or str(record.get("status", "ok")).lower()
        not in {"ok", "success", "completed", "finished", "pass", "passed", "exact"}
    )


def _requests(report_path: Path, report: dict[str, Any]) -> dict[tuple[str, str], tuple[dict[str, Any], Path | None]]:
    """Normalize fixed scenarios and the per-repeat cases emitted by bench_cross_engine_dp."""
    if ("scenarios" in report) == ("runs" in report):
        raise ValueError(f"expected either scenarios or runs in {report_path}")
    is_bench = "runs" in report
    groups = report["runs" if is_bench else "scenarios"]
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"no workload in {report_path}")
    if is_bench and report.get("repeats", len(groups)) != len(groups):
        raise ValueError(f"incomplete repeat count in {report_path}")
    result: dict[tuple[str, str], tuple[dict[str, Any], Path | None]] = {}
    seen_groups: set[str] = set()
    expected_cases = None
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise ValueError(f"invalid workload group in {report_path}")
        entries: Iterable[tuple[Any, dict[str, Any]]]
        if is_bench:
            scenario = f"repeat-{group.get('repeat', index)}"
            cases = group.get("cases")
            if not isinstance(cases, dict) or not cases:
                raise ValueError(f"missing cases for {scenario} in {report_path}")
            if expected_cases is not None and set(cases) != expected_cases:
                raise ValueError(f"inconsistent repeat workload for {scenario} in {report_path}")
            expected_cases = set(cases)
            entries = cases.items()
        else:
            scenario_id = group.get("scenario_id", group.get("id"))
            scenario = str(scenario_id) if scenario_id is not None else ""
            requests = group.get("requests")
            if not isinstance(requests, list) or not requests or not all(isinstance(r, dict) for r in requests):
                raise ValueError(f"missing requests for {scenario} in {report_path}")
            entries = ((r.get("case_id"), r) for r in requests)
        if not scenario.strip() or scenario in seen_groups or "/" in scenario or scenario in (".", ".."):
            raise ValueError(f"invalid or duplicate scenario {scenario!r} in {report_path}")
        seen_groups.add(scenario)
        for cid, request in entries:
            case = str(cid) if cid is not None else ""
            key = (scenario, case)
            if not isinstance(request, dict) or not case.strip() or "/" in case or case in (".", "..") or key in result:
                raise ValueError(f"invalid or duplicate request key {key!r} in {report_path}")
            normalized = dict(request)
            if "steps" not in normalized and "num_inference_steps" in request:
                normalized["steps"] = request["num_inference_steps"]
            normalized["failed"] = _failed(group) or _failed(request)
            if not normalized["failed"]:
                if "status" not in request and request.get("success") is not True:
                    raise ValueError(f"missing execution status for {key!r} in {report_path}")
                if not isinstance(request.get("prompt"), str) or type(request.get("seed")) is not int:
                    raise ValueError(f"missing prompt or seed for {key!r} in {report_path}")
                for field in ("width", "height", "steps"):
                    if type(normalized.get(field)) is not int or normalized[field] < 1:
                        raise ValueError(f"invalid {field} for {key!r} in {report_path}")
            result[key] = (normalized, _image_path(report_path, scenario, case, request))
    return result


def _compare_images(
    base: Path | None,
    cand: Path | None,
    *,
    expected_size: tuple[int, int],
    min_psnr: float = 35.0,
    max_mae: float = 2.0,
) -> dict[str, Any]:
    if base is None or not base.is_file():
        return {"status": "MISSING_BASELINE", "passed": False}
    if cand is None or not cand.is_file():
        return {"status": "MISSING_CANDIDATE", "passed": False}
    if base.samefile(cand):
        return {"status": "SAME_FILE", "passed": False}
    try:
        with Image.open(base) as image:
            base_img = image.convert("RGB")
        with Image.open(cand) as image:
            cand_img = image.convert("RGB")
    except OSError as exc:
        return {"status": "INVALID_IMAGE", "passed": False, "error": str(exc)}
    if base_img.size != expected_size or cand_img.size != expected_size:
        return {
            "status": "SIZE_MISMATCH",
            "passed": False,
            "expected_size": list(expected_size),
            "baseline_size": list(base_img.size),
            "candidate_size": list(cand_img.size),
        }
    base_arr = np.asarray(base_img, dtype=np.float64)
    cand_arr = np.asarray(cand_img, dtype=np.float64)
    diff = np.abs(base_arr - cand_arr)
    mse = float(np.mean((base_arr - cand_arr) ** 2))
    mae = float(diff.mean())
    max_abs_diff = int(diff.max())
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10((255.0**2) / mse))
    passed = psnr >= min_psnr and mae <= max_mae
    return {
        "status": "EXACT" if max_abs_diff == 0 else ("PASS" if passed else "FAIL"),
        "passed": passed,
        "baseline_md5": hashlib.md5(base_img.tobytes()).hexdigest(),
        "candidate_md5": hashlib.md5(cand_img.tobytes()).hexdigest(),
        "psnr_db": None if math.isinf(psnr) else round(psnr, 3),
        "psnr_inf": math.isinf(psnr),
        "mae": round(mae, 5),
        "max_abs_diff": max_abs_diff,
    }


def compare_reports(
    baseline_path: Path,
    candidate_path: Path,
    *,
    min_psnr: float = 35.0,
    max_mae: float = 2.0,
) -> dict[str, Any]:
    if not all(math.isfinite(value) and value >= 0 for value in (min_psnr, max_mae)):
        raise ValueError("image thresholds must be finite and nonnegative")
    baseline = _read_report(baseline_path)
    candidate = _read_report(candidate_path)
    base_requests = _requests(baseline_path, baseline)
    cand_requests = _requests(candidate_path, candidate)
    # A copied report can still refer to a baseline image under another
    # case ID, relative path, symlink or hard link.
    seen_images: set[tuple[int, int]] = set()
    reused_images = []
    for requests in (base_requests, cand_requests):
        for _, image in requests.values():
            if image is None:
                continue
            stat = image.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity in seen_images:
                reused_images.append(str(image))
            seen_images.add(identity)
    base_keys = set(base_requests)
    cand_keys = set(cand_requests)
    missing = sorted(base_keys - cand_keys)
    unexpected = sorted(cand_keys - base_keys)
    rows: dict[str, dict[str, Any]] = {}
    metadata_mismatches: list[dict[str, Any]] = []
    for key in sorted(base_keys & cand_keys):
        base_req, base_image = base_requests[key]
        cand_req, cand_image = cand_requests[key]
        for field in _WORKLOAD_FIELDS:
            if base_req.get(field) != cand_req.get(field):
                metadata_mismatches.append(
                    {
                        "scenario_id": key[0],
                        "case_id": key[1],
                        "field": field,
                        "baseline": base_req.get(field),
                        "candidate": cand_req.get(field),
                    }
                )
        rows[f"{key[0]}/{key[1]}"] = {
            "scenario_id": key[0],
            "case_id": key[1],
            "baseline_image": str(base_image) if base_image else None,
            "candidate_image": str(cand_image) if cand_image else None,
            "comparison": (
                {"status": "REQUEST_FAILED", "passed": False}
                if base_req["failed"] or cand_req["failed"]
                else _compare_images(
                    base_image,
                    cand_image,
                    expected_size=(base_req["width"], base_req["height"]),
                    min_psnr=min_psnr,
                    max_mae=max_mae,
                )
            ),
        }
    comparisons = [row["comparison"] for row in rows.values()]
    compared = sum("mae" in result for result in comparisons)
    passed = (
        compared > 0
        and not reused_images
        and not _failed(baseline)
        and not _failed(candidate)
        and not missing
        and not unexpected
        and not metadata_mismatches
        and all(result["passed"] for result in comparisons)
    )
    return {
        "kind": "cross_engine_image_comparison",
        "passed": passed,
        "thresholds": {"min_psnr_db": min_psnr, "max_mae": max_mae},
        "baseline": {
            "report": str(baseline_path),
            "failed": _failed(baseline),
            "label": baseline.get("label"),
            "git_rev": baseline.get("git_rev"),
            "deploy_config": baseline.get("deploy_config"),
        },
        "candidate": {
            "report": str(candidate_path),
            "failed": _failed(candidate),
            "label": candidate.get("label"),
            "git_rev": candidate.get("git_rev"),
            "deploy_config": candidate.get("deploy_config"),
        },
        "workload_match": {
            "reused_images": reused_images,
            "missing_in_candidate": [f"{s}/{c}" for s, c in missing],
            "unexpected_in_candidate": [f"{s}/{c}" for s, c in unexpected],
            "metadata_mismatches": metadata_mismatches,
        },
        "num_compared": compared,
        "requests": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-psnr", type=float, default=35.0)
    parser.add_argument("--max-mae", type=float, default=2.0)
    args = parser.parse_args()
    if args.output.resolve() in {args.baseline_report.resolve(), args.candidate_report.resolve()}:
        parser.error("output must be separate from both input reports")
    try:
        result = compare_reports(
            args.baseline_report,
            args.candidate_report,
            min_psnr=args.min_psnr,
            max_mae=args.max_mae,
        )
    except (OSError, ValueError, TypeError) as exc:
        result = {"kind": "cross_engine_image_comparison", "passed": False, "num_compared": 0, "error": str(exc)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {"passed": result["passed"], "num_compared": result["num_compared"], "output": str(args.output)},
            sort_keys=True,
        )
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
