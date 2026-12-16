"""Metric tests for the router comparison (no data download, no GPU)."""

import gzip
import json

import numpy as np
import pytest

from src.models import compare
from src.models.score_router import write_results


def test_brier_perfect_and_worst():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert compare.brier_score(probs, np.array([0, 1])) == 0.0
    assert compare.brier_score(probs, np.array([1, 0])) == 2.0


def test_ece_zero_when_confidence_matches_accuracy():
    # 10 predictions at 0.8 confidence, 8 correct -> perfectly calibrated bin.
    probs = np.tile([0.8, 0.2], (10, 1))
    y = np.array([0] * 8 + [1] * 2)
    assert compare.expected_calibration_error(probs, y) == pytest.approx(0.0)


def test_ece_detects_overconfidence():
    probs = np.tile([0.99, 0.01], (10, 1))
    y = np.array([0] * 5 + [1] * 5)
    assert compare.expected_calibration_error(probs, y) == pytest.approx(0.49)


def test_coverage_at_budget_uses_confidence_order():
    # Confidences 0.9..0.5; only the lowest-confidence prediction is wrong.
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    probs = np.stack([conf, 1 - conf], axis=1)
    y = np.array([0, 0, 0, 0, 1])
    cov, thr = compare.coverage_at_budget(probs, y, budget=0.05)
    assert cov == pytest.approx(0.8) and thr == pytest.approx(0.6)
    cov_all, _ = compare.coverage_at_budget(probs, y, budget=0.2)
    assert cov_all == pytest.approx(1.0)


def test_coverage_ignores_cut_inside_tied_confidences():
    probs = np.array([[0.7, 0.3], [0.7, 0.3]])
    y = np.array([0, 1])  # one right, one wrong at the same confidence
    cov, thr = compare.coverage_at_budget(probs, y, budget=0.05)
    assert cov == 0.0 and thr is None


def test_top_confusions_counts_both_directions():
    labels = ["a", "b", "c"]
    probs = np.eye(3)[[1, 0, 2, 2]]  # predictions: b, a, c, c
    y = np.array([0, 1, 2, 0])  # truths:      a, b, c, a
    assert compare.top_confusions(probs, y, labels)[0] == ("a", "b", 2)


def _write(path, rows, labels=("x", "y"), **meta):
    write_results(path, {"n": len(rows), "labels": list(labels), **meta}, rows)


def test_run_marks_missing_routers_not_yet_run(tmp_path):
    rows = [
        {"i": 0, "y": "x", "p": [0.9, 0.1], "ms": 1.0},
        {"i": 1, "y": "y", "p": [0.2, 0.8], "ms": 3.0},
        {"i": 2, "y": "y", "p": None, "ms": 30000.0, "err": "timeout"},
    ]
    _write(tmp_path / "naive_bayes.jsonl.gz", rows, usd_per_hour=3.6)
    metrics = {m.router: m for m in compare.run(tmp_path)}
    nb = metrics["naive_bayes"]
    assert nb.status == "run" and nb.n == 2 and nb.failed == 1 and nb.accuracy == 1.0
    # 3.6 USD/h * 2 ms mean per ticket = 2e-6 USD per ticket = 0.002 USD per 1,000
    assert nb.usd_per_1000 == pytest.approx(0.002)
    assert metrics["kev_zeroshot"].status == "not yet run"
    assert metrics["kev_zeroshot"].accuracy is None
    md = (tmp_path / "comparison.md").read_text()
    assert "Kev-4B zero-shot | not yet run" in md


def test_load_results_rejects_row_count_mismatch(tmp_path):
    path = tmp_path / "bad.jsonl.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(json.dumps({"meta": {"n": 5, "labels": ["x"]}}) + "\n")
        fh.write(json.dumps({"i": 0, "y": "x", "p": [1.0], "ms": 1}) + "\n")
    with pytest.raises(ValueError):
        compare.load_results(path)


def test_to_arrays_rejects_wrong_width():
    with pytest.raises(ValueError):
        compare.to_arrays({"labels": ["x", "y"]}, [{"i": 0, "y": "x", "p": [1.0], "ms": 1}])
