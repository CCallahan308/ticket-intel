# Running the Kev rows

The Naive Bayes row in the README runs on any CPU. The two Kev rows need a GPU,
so they are scored separately and committed as result files. Nothing in this
repo downloads Kev or calls a paid API by default.

## What you need

- A GPU. Kev-4B runs in bf16 on an A10G, L4 or A100. A free Colab T4 has no
  bf16, so use Kev-0.8B there (`KEV_RUN=kev-0.8b` in the notebook).
- Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/) for Kev itself.
- Kev is **not on PyPI**. `pip install kev` installs an unrelated package.
  Install it from GitHub, as below.

## Option 1: Colab notebook

Open `notebooks/02_kev_benchmark_colab.ipynb` in Colab with a GPU runtime and
run all cells. It clones this repo and Kev, starts a local Kev server, scores the
3,080 test queries zero-shot, fine-tunes on the 10,003 training queries
(9,000 train, 1,003 held out), scores again, rebuilds the comparison and zips
`results/` for download. Copy the two new `.jsonl.gz` files into `results/` and
run `python -m src.models.compare`.

## Option 2: any GPU machine

```bash
git clone https://github.com/jaredpalmer/kev.git && cd kev
uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

In a second shell, from this repo:

```bash
python -m src.data.banking77 --download data/banking77
export KEV_URL=http://127.0.0.1:8009
python -m src.models.score_router kev --name kev_zeroshot \
    --usd-per-hour "$GPU_USD_PER_HOUR" --workers 4 --hardware "1x L4, bf16"
```

Set `GPU_USD_PER_HOUR` to the hourly price you pay for the GPU; leave the flag out and the cost column
says "n/a".

Fine-tune and score again:

```bash
python -m src.models.score_router finetune-data --out data/kev_ft
# in the kev repo:
uv run python -m kev.train --data ../ticket-intel/data/kev_ft/train.jsonl \
    --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b \
    --epochs 2 --lr 2e-5 --batch 1 --accum 8 --dtype bf16 --checkpointing 1 \
    --device cuda --out runs/banking77
uv run python -m kev.benchmark --run runs/banking77 \
    --data ../ticket-intel/data/kev_ft/heldout.jsonl --out runs/banking77/heldout.json
uv run --extra serve python -m kev.serve --run runs/banking77 --port 8009
# back in this repo:
python -m src.models.score_router kev --name kev_finetuned \
    --usd-per-hour "$GPU_USD_PER_HOUR" --workers 4 --hardware "1x L4, bf16"
python -m src.models.compare
```

The held-out file is cut from the training split, so the official test split is
never seen during fine-tuning.

## Option 3: Modal

Kev's own repo has Modal scripts under `skills/kev-deploy` and `skills/kev-finetune`.
Deploy the server with `kev_serve.py`, point `KEV_URL` at the Modal URL, and run
the same `score_router kev` commands. Put the Modal token and any `KEV_API_KEY`
in a local `.env` (git-ignored) or in GitHub Actions secrets. Never commit them.

## Keys and fallback

`KEV_API_KEY` is sent as a bearer token if set. `KEV_TIMEOUT_S` (default 30)
bounds each request; there are no retries. If Kev times out or returns a
malformed answer, `route_with_fallback` returns the Naive Bayes label and marks
it `degraded=True`. The scorer records such rows as failures instead of
inventing a prediction, and `compare` reports the failure count.
