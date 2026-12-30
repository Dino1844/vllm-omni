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
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _read_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        report = json.load(handle)
    if not isinstance(report, dict):
        raise ValueError(f"report must be a JSON object: {path}")
    return report


def _image_path(report_path: Path, report: dict[str, Any], request: dict[str, Any]) -> Path | None:
    raw = request.get("image_path")
    if raw:
        candidate = Path(str(raw))
        if candidate.exists():
            return candidate
        # Reports copied between hosts may retain an old absolute output root.
        for fallback in (
            report_path.parent / candidate.name,
            report_path.parent / "images" / str(request.get("scenario_id", "")) / candidate.name,
        ):
            if fallback.exists():
                return fallback
    scenario_id = str(request.get("scenario_id", ""))
    case_id = str(request.get("case_id", ""))
    fallback = report_path.parent / "images" / scenario_id / f"{case_id}.png"
    return fallback if fallback.exists() else None


def _requests(report_path: Path, report: dict[str, Any]) -> dict[tuple[str, str], tuple[dict[str, Any], Path | None]]:
    result: dict[tuple[str, str], tuple[dict[str, Any], Path | None]] = {}
    for scenario in report.get("scenarios", []):
        scenario_id = str(scenario.get("scenario_id", scenario.get("id", "")))
        for request in scenario.get("requests", []):
            case_id = str(request.get("case_id", ""))
            key = (scenario_id, case_id)
            if key in result:
                raise ValueError(f"duplicate request key {key!r} in {report_path}")
            enriched = dict(request)
            enriched["scenario_id"] = scenario_id
            result[key] = (enriched, _image_path(report_path, report, enriched))
    return result


def _image_digest(path: Path) -> str:
    return hashlib.md5(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8).tobytes()).hexdigest()


def _compare_images(base: Path | None, cand: Path | None, *, min_psnr: float, max_mae: float) -> dict[str, Any]:
    if base is None:
        return {"status": "MISSING_BASELINE", "passed": False}
    if cand is None:
        return {"status": "MISSING_CANDIDATE", "passed": False}
    base_img = Image.open(base).convert("RGB")
    cand_img = Image.open(cand).convert("RGB")
    if base_img.size != cand_img.size:
        return {
            "status": "SIZE_MISMATCH",
            "passed": False,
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
        "baseline_md5": _image_digest(base),
        "candidate_md5": _image_digest(cand),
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
    baseline = _read_report(baseline_path)
    candidate = _read_report(candidate_path)
    base_requests = _requests(baseline_path, baseline)
    cand_requests = _requests(candidate_path, candidate)
    base_keys = set(base_requests)
    cand_keys = set(cand_requests)
    missing = sorted(base_keys - cand_keys)
    unexpected = sorted(cand_keys - base_keys)
    rows: dict[str, dict[str, Any]] = {}
    metadata_mismatches: list[dict[str, Any]] = []
    for key in sorted(base_keys & cand_keys):
        base_req, base_image = base_requests[key]
        cand_req, cand_image = cand_requests[key]
        for field in ("seed", "height", "width", "steps", "guidance_scale", "prompt"):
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
            "comparison": _compare_images(base_image, cand_image, min_psnr=min_psnr, max_mae=max_mae),
        }
    all_images_passed = all(row["comparison"]["passed"] for row in rows.values())
    passed = not missing and not unexpected and not metadata_mismatches and all_images_passed
    return {
        "kind": "cross_engine_image_comparison",
        "passed": passed,
        "thresholds": {"min_psnr_db": min_psnr, "max_mae": max_mae},
        "baseline": {
            "report": str(baseline_path),
            "label": baseline.get("label"),
            "git_rev": baseline.get("git_rev"),
            "deploy_config": baseline.get("deploy_config"),
        },
        "candidate": {
            "report": str(candidate_path),
            "label": candidate.get("label"),
            "git_rev": candidate.get("git_rev"),
            "deploy_config": candidate.get("deploy_config"),
        },
        "workload_match": {
            "missing_in_candidate": [f"{s}/{c}" for s, c in missing],
            "unexpected_in_candidate": [f"{s}/{c}" for s, c in unexpected],
            "metadata_mismatches": metadata_mismatches,
        },
        "num_compared": len(rows),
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
    result = compare_reports(
        args.baseline_report,
        args.candidate_report,
        min_psnr=args.min_psnr,
        max_mae=args.max_mae,
    )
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
