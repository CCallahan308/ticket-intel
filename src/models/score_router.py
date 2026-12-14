"""Score routers on Banking77's official test split and save raw probabilities.

Every metric in ``results/comparison.md`` is recomputed from these files by
``src.models.compare``, so a GPU is only needed to produce a Kev file once.

Commands::

    # Naive Bayes: train on the 10,003 training queries, score the 3,080 test queries (CPU)
    python -m src.models.score_router nb --data data/banking77

    # Kev: score the same queries against a running Kev server (KEV_URL, KEV_API_KEY)
    python -m src.models.score_router kev --data data/banking77 \
        --name kev_zeroshot --usd-per-hour 1.99 --workers 4

    # Build Kev's fine-tuning files from the training split (90% train, 10% held out)
    python -m src.models.score_router finetune-data --data data/banking77 --out data/kev_ft
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src import config
from src.data.banking77 import DEFAULT_DIR, load_split
from src.models.intents import BANKING77_INTENTS, KEV_INSTRUCTIONS

RESULTS_DIR = config.PROJECT_ROOT / "results"
LABELS: list[str] = sorted(BANKING77_INTENTS)
PROB_DECIMALS = 6
MAX_WORKERS = 16


def write_results(path: Path, meta: dict[str, Any], rows: Iterable[dict[str, Any]]) -> int:
    """Write a gzip JSONL file: one meta line, then one line per scored query."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    # mtime=0 keeps the gzip bytes deterministic for identical content.
    with gzip.GzipFile(path, "wb", mtime=0) as raw:
        raw.write((json.dumps({"meta": meta}) + "\n").encode())
        for row in rows:
            raw.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
            n += 1
    return n


def _probs_vector(probs: dict[str, float]) -> list[float]:
    return [round(float(probs.get(label, 0.0)), PROB_DECIMALS) for label in LABELS]


def _meta(router: str, n: int, **extra: Any) -> dict[str, Any]:
    return {
        "router": router,
        "dataset": "banking77",
        "split": "test",
        "n": n,
        "labels": LABELS,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **extra,
    }


def score_naive_bayes(data_dir: Path, out: Path) -> Path:
    from src.models.router import _build_pipeline

    train_x, train_y = load_split("train", data_dir)
    test_x, test_y = load_split("test", data_dir)
    pipe = _build_pipeline().fit(train_x, train_y)
    classes = list(pipe.classes_)

    rows = []
    for i, (text, label) in enumerate(zip(test_x, test_y)):
        start = time.perf_counter()
        proba = pipe.predict_proba([text])[0]  # one ticket at a time, like the API
        ms = (time.perf_counter() - start) * 1000.0
        rows.append(
            {"i": i, "y": label, "p": _probs_vector(dict(zip(classes, proba))), "ms": round(ms, 3)}
        )
    meta = _meta(
        "naive_bayes",
        len(rows),
        model="TF-IDF (1-2 grams) + MultinomialNB, src/config.py hyperparameters",
        hardware="CPU, single process, one ticket per call",
        usd_per_hour=None,
    )
    write_results(out, meta, rows)
    return out


def score_kev(
    data_dir: Path,
    out: Path,
    name: str,
    usd_per_hour: float | None,
    workers: int,
    limit: int | None,
    hardware: str,
    display_name: str | None = None,
) -> Path:
    from src.models.kev_router import KevClient, KevError

    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be 1..{MAX_WORKERS}")
    if usd_per_hour is not None and usd_per_hour < 0:
        raise ValueError("usd_per_hour must be >= 0")
    test_x, test_y = load_split("test", data_dir)
    if limit is not None:
        test_x, test_y = test_x[:limit], test_y[:limit]
    client = KevClient()

    def one(i: int) -> dict[str, Any]:
        start = time.perf_counter()
        try:
            ans = client.classify(test_x[i])
        except (KevError, ValueError) as exc:
            ms = (time.perf_counter() - start) * 1000.0
            return {"i": i, "y": test_y[i], "p": None, "ms": round(ms, 3), "err": str(exc)[:200]}
        return {
            "i": i,
            "y": test_y[i],
            "p": _probs_vector(ans.probabilities),
            "ms": round(ans.latency_ms, 3),
            "model_ms": ans.model_latency_ms,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, range(len(test_x))))
    failed = sum(r["p"] is None for r in rows)
    meta = _meta(
        name,
        len(rows),
        model=f"Kev via {client.url} (model field '{client.model}')",
        hardware=hardware,
        usd_per_hour=usd_per_hour,
        workers=workers,
        failed=failed,
        display_name=display_name,
        limit=limit,
    )
    write_results(out, meta, rows)
    print(f"{name}: {len(rows) - failed} scored, {failed} failed -> {out}")
    return out


def build_finetune_data(data_dir: Path, out_dir: Path, heldout_frac: float = 0.1) -> tuple[Path, Path]:
    """Convert the training split to Kev's JSONL format, holding out a stratified slice.

    The held-out slice is for Kev's temperature fit and early checks; the
    official test split is never used for training or threshold choice.
    """
    if not 0 < heldout_frac < 0.5:
        raise ValueError("heldout_frac must be in (0, 0.5)")
    texts, labels = load_split("train", data_dir)
    by_label: dict[str, list[int]] = {}
    for i, label in enumerate(labels):
        by_label.setdefault(label, []).append(i)
    rng = random.Random(config.RANDOM_STATE)
    held: set[int] = set()
    for idxs in by_label.values():
        rng.shuffle(idxs)
        held.update(idxs[: max(1, round(len(idxs) * heldout_frac))])

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path, held_path = out_dir / "train.jsonl", out_dir / "heldout.jsonl"
    with train_path.open("w") as ft, held_path.open("w") as fh:
        for i, (text, label) in enumerate(zip(texts, labels)):
            rec = {
                "state": text,
                "questions": {
                    "intent": {
                        "type": "choice",
                        "instructions": KEV_INSTRUCTIONS,
                        "criteria": BANKING77_INTENTS,
                        "label": label,
                    }
                },
            }
            (fh if i in held else ft).write(json.dumps(rec) + "\n")
    return train_path, held_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_nb = sub.add_parser("nb", help="score Naive Bayes on the test split")
    p_nb.add_argument("--data", type=Path, default=DEFAULT_DIR)
    p_nb.add_argument("--out", type=Path, default=RESULTS_DIR / "naive_bayes.jsonl.gz")

    p_kev = sub.add_parser("kev", help="score a running Kev server on the test split")
    p_kev.add_argument("--data", type=Path, default=DEFAULT_DIR)
    p_kev.add_argument("--name", default="kev_zeroshot", help="e.g. kev_zeroshot, kev_finetuned")
    p_kev.add_argument("--out", type=Path, default=None)
    p_kev.add_argument("--usd-per-hour", type=float, default=None, help="GPU price, for cost per 1,000")
    p_kev.add_argument("--workers", type=int, default=1)
    p_kev.add_argument("--limit", type=int, default=None, help="score only the first N (smoke test)")
    p_kev.add_argument("--hardware", default="unspecified GPU")
    p_kev.add_argument("--display-name", default=None, help='table label, e.g. "Kev-0.8B zero-shot"')

    p_ft = sub.add_parser("finetune-data", help="build Kev fine-tuning JSONL from the training split")
    p_ft.add_argument("--data", type=Path, default=DEFAULT_DIR)
    p_ft.add_argument("--out", type=Path, default=Path("data/kev_ft"))

    args = parser.parse_args()
    if args.cmd == "nb":
        print(f"wrote {score_naive_bayes(args.data, args.out)}")
    elif args.cmd == "kev":
        out = args.out or RESULTS_DIR / f"{args.name}.jsonl.gz"
        score_kev(
            args.data, out, args.name, args.usd_per_hour, args.workers, args.limit,
            args.hardware, args.display_name,
        )
    else:
        tr, ho = build_finetune_data(args.data, args.out)
        print(f"wrote {tr} and {ho}")


if __name__ == "__main__":
    main()
