# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from tools import bench_cross_engine_dp as bench
from tools import compare_cross_engine as compare

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _report(root, *, schema="runs", color="black", status="ok", seed=0):
    root.mkdir()
    Image.new("RGB", (8, 8), color).save(root / "test.png")
    case = dict(status=status, image_path="test.png", seed=seed, width=8, height=8, prompt="lake", steps=2)
    if schema == "runs":
        report = {"runs": [{"repeat": 0, "cases": {"one": case}}], "errors": 0}
    else:
        report = {"scenarios": [{"scenario_id": "mixed", "requests": [{"case_id": "one", **case}]}]}
    path = root / "report.json"
    path.write_text(json.dumps(report))
    return path


@pytest.mark.parametrize("schema", ["runs", "scenarios"])
def test_compare_checks_real_images_and_execution_status(tmp_path, schema):
    baseline = _report(tmp_path / "base", schema=schema)
    candidate = _report(tmp_path / "candidate", schema=schema)
    summary = compare.compare_reports(baseline, candidate)
    assert summary["passed"] and summary["num_compared"] == 1
    assert not compare.compare_reports(baseline, _report(tmp_path / "bad", schema=schema, status="error"))["passed"]
    assert not compare.compare_reports(baseline, _report(tmp_path / "mismatch", schema=schema, seed=1))["passed"]
    Image.new("RGB", (8, 8), "white").save(candidate.parent / "test.png")
    assert not compare.compare_reports(baseline, candidate)["passed"]
    (candidate.parent / "test.png").unlink()
    assert not compare.compare_reports(baseline, candidate)["passed"]


@pytest.mark.parametrize(
    "report",
    [
        {},
        {"scenarios": []},
        {"scenarios": [{"id": "empty", "requests": []}]},
        {"scenarios": [{"id": "s", "requests": [{"case_id": "x"}, {"case_id": "x"}]}]},
        {"runs": []},
        {"runs": [{"cases": {}}]},
        {"runs": [{"cases": {"x": {"status": "ok"}}}], "repeats": 2},
        {"mode": "micro_nccl_dlo_dp_progress"},
    ],
)
def test_compare_cli_rejects_invalid_or_empty_evidence(tmp_path, monkeypatch, report):
    base, candidate, result = (tmp_path / name for name in ("base.json", "candidate.json", "result.json"))
    for path in (base, candidate):
        path.write_text(json.dumps(report))
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare", "--baseline-report", str(base), "--candidate-report", str(candidate), "--output", str(result)],
    )
    assert compare.main() != 0
    assert json.loads(result.read_text())["passed"] is False


def test_compare_rejects_report_errors_or_reused_output(tmp_path):
    baseline = _report(tmp_path / "base")
    candidate = _report(tmp_path / "cand")
    report = json.loads(candidate.read_text())
    candidate.write_text(json.dumps({**report, "errors": 1}))
    assert not compare.compare_reports(baseline, candidate)["passed"]
    candidate.write_text(json.dumps({**report, "failed": True}))
    assert not compare.compare_reports(baseline, candidate)["passed"]
    report["runs"][0]["cases"]["one"]["image_path"] = str(baseline.parent / "test.png")
    candidate.write_text(json.dumps(report))
    assert not compare.compare_reports(baseline, candidate)["passed"]
    with pytest.raises(ValueError, match="finite"):
        compare.compare_reports(baseline, candidate, max_mae=float("inf"))


def test_compare_rejects_images_that_do_not_match_the_reported_size(tmp_path):
    paths = [_report(tmp_path / directory) for directory in ("base", "candidate")]
    for path in paths:
        Image.new("RGB", (1, 1), "black").save(path.parent / "test.png")
    summary = compare.compare_reports(*paths)
    assert not summary["passed"] and summary["num_compared"] == 0


@pytest.mark.parametrize("baseline_relative", ["repeat-1", "baseline-parent"])
def test_qwen_rejects_baseline_overlapping_any_repeat_output(tmp_path, baseline_relative):
    output_dir = tmp_path / "candidate"
    baseline_dir = output_dir / "repeat-1" if baseline_relative == "repeat-1" else tmp_path

    with pytest.raises(ValueError, match="every repeat output directory"):
        bench._validate_qwen_output_paths(output_dir, baseline_dir, repeats=2)


@pytest.mark.parametrize("field", ["status", "seed", "prompt", "height", "width", "steps"])
def test_compare_rejects_matching_but_incomplete_metadata(tmp_path, field):
    paths = [_report(tmp_path / directory) for directory in ("base", "candidate")]
    for path in paths:
        report = json.loads(path.read_text())
        del report["runs"][0]["cases"]["one"][field]
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        compare.compare_reports(*paths)


def test_compare_rejects_another_cases_artifact(tmp_path):
    baseline = _report(tmp_path / "base")
    candidate = _report(tmp_path / "candidate")
    for path in (baseline, candidate):
        report = json.loads(path.read_text())
        cases = report["runs"][0]["cases"]
        cases["two"] = {**cases["one"], "image_path": "two.png"}
        path.write_text(json.dumps(report))
    Image.new("RGB", (8, 8), "black").save(baseline.parent / "two.png")
    (candidate.parent / "two.png").hardlink_to(baseline.parent / "test.png")
    result = compare.compare_reports(baseline, candidate)
    assert result["workload_match"]["reused_images"] and not result["passed"]


@pytest.mark.parametrize(
    ("baseline", "repeats", "expected"),
    [(None, 2, None), ("missing", 2, False), ("black", 2, False), ("white", 2, False), ("white", 1, True)],
)
def test_qwen_cli_reports_each_repeat_and_verification_result(tmp_path, monkeypatch, baseline, repeats, expected):
    class Engine:
        def __init__(self, **kwargs):
            self.closed = False

        async def generate(self, *args, request_id, **kwargs):
            image = Image.new("RGB", (8, 8), "black" if request_id.endswith("-r1") else "white")
            yield SimpleNamespace(images=[image])

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr("vllm_omni.entrypoints.async_omni.AsyncOmni", Engine)
    monkeypatch.setattr(bench, "_sample_gpu_memory_mib", lambda *_: None)
    case = dict(id="one", prompt="lake", height=8, width=8, num_inference_steps=2, seed=0)
    cases, result = tmp_path / "cases.json", tmp_path / "candidate.json"
    cases.write_text(json.dumps({"model_path": "unused", "cases": [case]}))
    argv = ["bench", "--mode", "qwen", "--cases", str(cases), "--repeats", str(repeats), "--output", str(result)]
    if baseline:
        base = tmp_path / "baseline"
        if baseline != "missing":
            base.mkdir()
            Image.new("RGB", (8, 8), baseline).save(base / "one.png")
        argv += ["--baseline-dir", str(base)]
    monkeypatch.setattr(sys, "argv", argv)
    assert bench.main() == int(expected is False)
    report = json.loads(result.read_text())
    assert report["errors"] == 0
    assert report["verification_status"] == {None: "UNVERIFIED", True: "PASS", False: "FAIL"}[expected]
    assert report["passed"] is expected
    outputs = [run["cases"]["one"] for run in report["runs"]]
    assert len({output["image_path"] for output in outputs}) == repeats
    assert all(output["seed"] == 0 and output["steps"] == 2 for output in outputs)
    for case_output, pixel in zip(outputs, [255, 0]):
        with Image.open(tmp_path / case_output["image_path"]) as image:
            assert image.getpixel((0, 0)) == (pixel,) * 3


def test_micro_cli_fails_on_numerical_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bench,
        "run_micro_benchmark",
        lambda args: {"denoise_loop_on": {"errors": 1}, "denoise_loop_off": {"errors": 0}},
    )
    monkeypatch.setattr(sys, "argv", ["bench", "--mode", "micro", "--output", str(tmp_path / "out.json")])
    assert bench.main() != 0
