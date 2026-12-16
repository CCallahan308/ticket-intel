"""Rebuild the router comparison table from saved probability files.

Reads ``results/<router>.jsonl.gz`` (written by ``src.models.score_router``)
and writes:

* ``results/comparison.json`` and ``results/comparison.md``: one row per router
* ``results/confusions.md``: the 10 intent pairs each router confuses most
* ``results/coverage.png``: error rate against coverage (needs matplotlib)

A router whose file does not exist is listed as "not yet run"; no number is
ever filled in for it. Rows whose Kev call failed are excluded from the
metrics and counted in the ``failed`` column.

Metric definitions (all on the scored rows):

* Brier score: mean over queries of sum_k (p_k - 1[k = y])^2, range 0..2.
* ECE: 15 equal-width bins on the top-class probability, weighted mean of
  |accuracy - mean confidence| per bin.
* Coverage at a 5% error budget: the largest share of queries, taken in order
  of decreasing top-class probability, whose error rate is at most 5%. Those
  are the tickets that could be routed with no human check.
* Cost per 1,000 tickets: usd_per_hour * mean latency * 1,000 / 3,600, i.e.
  one request at a time on one dedicated machine. Batched serving is cheaper;
  this is an upper bound. Not computed when no hourly price was recorded.

    python -m src.models.compare
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from src import config

RESULTS_DIR = config.PROJECT_ROOT / "results"
ROUTERS = [
    ("naive_bayes", "TF-IDF + Naive Bayes"),
    ("kev_zeroshot", "Kev-4B zero-shot"),
    ("kev_finetuned", "Kev-4B fine-tuned"),
]
ERROR_BUDGET = 0.05
ECE_BINS = 15


@dataclass
class RouterMetrics:
    router: str
    label: str
    status: str  # "run" or "not yet run"
    n: int | None = None
    failed: int | None = None
    accuracy: float | None = None
    macro_f1: float | None = None
    brier: float | None = None
    ece: float | None = None
    coverage_at_5pct: float | None = None
    threshold_at_5pct: float | None = None
    p50_latency_ms: float | None = None
    usd_per_1000: float | None = None
    hardware: str | None = None


def load_results(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with gzip.open(path, "rt") as fh:
        first = json.loads(fh.readline())
        if "meta" not in first:
            raise ValueError(f"{path}: first line is not a meta record")
        rows = [json.loads(line) for line in fh if line.strip()]
    meta = first["meta"]
    if len(rows) != meta.get("n"):
        raise ValueError(f"{path}: meta says {meta.get('n')} rows, found {len(rows)}")
    return meta, rows


def to_arrays(meta: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (probs [n, K], y_index [n], latency_ms [n]) for successfully scored rows."""
    labels = meta["labels"]
    index = {label: i for i, label in enumerate(labels)}
    ok = [r for r in rows if r.get("p") is not None]
    for r in ok:
        if len(r["p"]) != len(labels):
            raise ValueError(f"row {r.get('i')}: {len(r['p'])} probabilities, expected {len(labels)}")
        if r["y"] not in index:
            raise ValueError(f"row {r.get('i')}: unknown label {r['y']!r}")
    probs = np.asarray([r["p"] for r in ok], dtype=np.float64).reshape(len(ok), len(labels))
    if not np.all(np.isfinite(probs)) or (probs < 0).any():
        raise ValueError("probabilities must be finite and non-negative")
    sums = probs.sum(axis=1, keepdims=True)
    if (sums <= 0).any():
        raise ValueError("a row has all-zero probabilities")
    probs = probs / sums  # undo 6-decimal rounding drift
    y = np.asarray([index[r["y"]] for r in ok], dtype=np.int64)
    ms = np.asarray([r["ms"] for r in ok], dtype=np.float64)
    return probs, y, ms


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = ECE_BINS) -> float:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    # Bin i holds conf in (edges[i], edges[i+1]]; conf == 0 goes to bin 0.
    idx = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def risk_coverage(probs: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (coverage, error_rate, threshold) as each query is added in confidence order."""
    conf = probs.max(axis=1)
    wrong = (probs.argmax(axis=1) != y).astype(np.float64)
    order = np.argsort(-conf, kind="stable")
    cum_wrong = np.cumsum(wrong[order])
    k = np.arange(1, len(y) + 1)
    return k / len(y), cum_wrong / k, conf[order]


def coverage_at_budget(probs: np.ndarray, y: np.ndarray, budget: float = ERROR_BUDGET) -> tuple[float, float | None]:
    """Largest coverage whose error rate is <= budget, and the confidence threshold there.

    Ties in confidence are handled by only counting cut points where the next
    query has strictly lower confidence, so the threshold is a real rule.
    """
    if not 0 <= budget < 1:
        raise ValueError("budget must be in [0, 1)")
    cov, err, thr = risk_coverage(probs, y)
    valid = np.ones(len(thr), dtype=bool)
    valid[:-1] = thr[:-1] > thr[1:]
    ok = np.where(valid & (err <= budget))[0]
    if len(ok) == 0:
        return 0.0, None
    best = ok[-1]
    return float(cov[best]), float(thr[best])


def top_confusions(probs: np.ndarray, y: np.ndarray, labels: list[str], n: int = 10) -> list[tuple[str, str, int]]:
    """Most-confused unordered intent pairs, counting errors in both directions."""
    pred = probs.argmax(axis=1)
    pairs: Counter[tuple[str, str]] = Counter()
    for t, p in zip(y, pred):
        if t != p:
            a, b = sorted((labels[t], labels[p]))
            pairs[(a, b)] += 1
    return [(a, b, c) for (a, b), c in pairs.most_common(n)]


def compute_metrics(router: str, label: str, meta: dict[str, Any], rows: list[dict[str, Any]]) -> RouterMetrics:
    probs, y, ms = to_arrays(meta, rows)
    if len(y) == 0:
        raise ValueError(f"{router}: no successfully scored rows")
    pred = probs.argmax(axis=1)
    cov, thr = coverage_at_budget(probs, y)
    rate = meta.get("usd_per_hour")
    usd = None if rate is None else float(rate) * float(ms.mean()) / 1000.0 / 3600.0 * 1000.0
    return RouterMetrics(
        router=router,
        label=label,
        status="run",
        n=len(y),
        failed=int(len(rows) - len(y)),
        accuracy=float((pred == y).mean()),
        macro_f1=float(f1_score(y, pred, average="macro", labels=range(probs.shape[1]), zero_division=0)),
        brier=brier_score(probs, y),
        ece=expected_calibration_error(probs, y),
        coverage_at_5pct=cov,
        threshold_at_5pct=thr,
        p50_latency_ms=float(np.median(ms)),
        usd_per_1000=usd,
        hardware=meta.get("hardware"),
    )


def _fmt(v: float | None, spec: str) -> str:
    return "not yet run" if v is None else format(v, spec)


def render_markdown(metrics: list[RouterMetrics]) -> str:
    head = (
        "| Router | Queries | Accuracy | Macro F1 | Brier | ECE | Coverage at 5% error | "
        "p50 latency (ms) | USD per 1,000 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = []
    for m in metrics:
        if m.status != "run":
            lines.append(f"| {m.label} | not yet run | | | | | | | |")
            continue
        usd = "n/a (CPU, no price set)" if m.usd_per_1000 is None else f"${m.usd_per_1000:.4f}"
        lines.append(
            f"| {m.label} | {m.n:,} | {_fmt(m.accuracy, '.3f')} | {_fmt(m.macro_f1, '.3f')} | "
            f"{_fmt(m.brier, '.3f')} | {_fmt(m.ece, '.3f')} | {_fmt(m.coverage_at_5pct, '.1%')} | "
            f"{_fmt(m.p50_latency_ms, '.2f')} | {usd} |"
        )
    return head + "\n".join(lines) + "\n"


def plot_coverage(curves: dict[str, tuple[np.ndarray, np.ndarray]], out: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping coverage chart (pip install -e '.[eval]')")
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for name, (cov, err) in curves.items():
        ax.plot(cov, err, label=name, linewidth=1.8)
    ax.axhline(ERROR_BUDGET, color="0.5", linestyle="--", linewidth=1, label="5% error budget")
    ax.set_xlabel("Coverage (share of tickets routed automatically)")
    ax.set_ylabel("Error rate among routed tickets")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.25)
    ax.set_title("Banking77 test split (3,080 queries): risk vs coverage")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


def run(results_dir: Path = RESULTS_DIR) -> list[RouterMetrics]:
    metrics: list[RouterMetrics] = []
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    confusion_md = ["# Most-confused intent pairs (Banking77 test split)\n"]
    for router, label in ROUTERS:
        path = results_dir / f"{router}.jsonl.gz"
        if not path.exists():
            metrics.append(RouterMetrics(router, label, status="not yet run"))
            confusion_md.append(f"\n## {label}\n\nNot yet run.\n")
            continue
        meta, rows = load_results(path)
        label = meta.get("display_name") or label
        m = compute_metrics(router, label, meta, rows)
        metrics.append(m)
        probs, y, _ = to_arrays(meta, rows)
        cov, err, _ = risk_coverage(probs, y)
        curves[label] = (cov, err)
        confusion_md.append(f"\n## {label}\n\n| Intent A | Intent B | Errors |\n|---|---|---:|")
        for a, b, c in top_confusions(probs, y, meta["labels"]):
            confusion_md.append(f"| {a} | {b} | {c} |")
        confusion_md.append("")

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "comparison.json").write_text(
        json.dumps([asdict(m) for m in metrics], indent=2) + "\n", encoding="utf-8"
    )
    (results_dir / "comparison.md").write_text(render_markdown(metrics), encoding="utf-8")
    (results_dir / "confusions.md").write_text("\n".join(confusion_md) + "\n", encoding="utf-8")
    if curves:
        plot_coverage(curves, results_dir / "coverage.png")
    return metrics


def main() -> None:
    for m in run():
        print(m.label, m.status, "" if m.status != "run" else f"acc={m.accuracy:.3f} cov@5%={m.coverage_at_5pct:.1%}")
    print((RESULTS_DIR / "comparison.md").read_text())


if __name__ == "__main__":
    main()
