"""S21 step 8 (user decision 2026-12-11, option b + behaviour check): the
mlx-lm teacher-forced next-token NLL reference for prompt p6.

Runs `mlx-lm` in prefill on p6 and, in FP32 over the whole vocabulary, the
log-probability of the next token of the prompt at every position. Writes
`Tests/Qwen4Fixtures/model/p6_nll.json` with the mean NLL and the top-1 rate
against the next token, on all positions and on those past 2048, with the
number of positions. The Swift test `qsaP6DecodeMatchesGolden` computes the
same numbers from the runner's decode logits and compares against this file
(mean NLL within 0.02 nat per token, top-1 no more than 1 point lower, in
both sets — C8 p6 entry).

Model and tokens are reused from `make_model_golden.py` exactly as the
`scratch/s21_diag/` scripts do (lazy load + on-disk n-gram tables), so the
reference sees the same weights as the S9 goldens.

Run from the repository root (the runner must be stopped — memory, 2.4):
  docs/plans/qwen4-migration/tools/bg.sh start s21-nll \
    scratch/qwen4-venv/bin/python -I \
    docs/plans/qwen4-migration/tools/p6_nll_reference.py
  docs/plans/qwen4-migration/tools/bg.sh wait s21-nll
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "docs" / "plans" / "qwen4-migration" / "tools"))

import make_model_golden as mg  # noqa: E402  (DiskNgramTable, NGRAM_HEADS)
import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402

MODEL_DIR = str(REPO / "scratch" / "qwen4-mlx")
HEADERS = json.loads(
    (REPO / "Tests" / "Qwen4Fixtures" / "checkpoint" / "headers.json").read_text()
)
PROMPTS = REPO / "Tests" / "Qwen4Fixtures" / "model" / "prompts.json"
OUT = REPO / "Tests" / "Qwen4Fixtures" / "model" / "p6_nll.json"

# Positions whose logits predict a token past this index are the "beyond 2048"
# set (the QSA region of p6). A position t predicts token t+1, so the NLL is
# defined for t in 0 .. T-2.
THRESHOLD = 2048
CHUNK = 64


def main():
    print("loading model (lazy)...", flush=True)
    model, _ = load(MODEL_DIR, lazy=True)

    print("replacing n-gram tables with disk reads...", flush=True)
    tables = model.model.layers[1].ple.ple_embedding["ngram_embedding"]
    for h in range(mg.NGRAM_HEADS):
        tables[h] = mg.DiskNgramTable(h, HEADERS, MODEL_DIR)
    mx.eval(model.parameters())
    print("weights evaluated.", flush=True)

    with open(PROMPTS, encoding="utf-8") as handle:
        prompts = json.load(handle)
    p6 = next(p for p in prompts if p["name"] == "p6")
    ids = p6["ids"]
    t_total = len(ids)
    # Position t (0..T-2) predicts token t+1; the last position has no target.
    n_positions = t_total - 1
    print(f"p6: {t_total} tokens; {n_positions} scored positions", flush=True)

    print("prefill...", flush=True)
    hidden = model.model(mx.array(ids)[None])
    mx.eval(hidden)
    print("prefill done; scoring positions in chunks...", flush=True)

    sum_nll_all = 0.0
    sum_nll_beyond = 0.0
    top1_all = 0
    top1_beyond = 0
    count_all = 0
    count_beyond = 0

    for c0 in range(0, n_positions, CHUNK):
        c1 = min(c0 + CHUNK, n_positions)
        # hidden[:, c0:c1] is [1, chunk, D]; lm_head -> [1, chunk, V].
        logits = model.lm_head(hidden[:, c0:c1])
        mx.eval(logits)
        rows = np.asarray(logits[0].astype(mx.float32))  # [chunk, V] fp32
        targets = np.asarray(ids[c0 + 1 : c1 + 1], dtype=np.int64)  # [chunk]

        # FP32 log-softmax over the whole vocabulary, numerically stable.
        maxes = rows.max(axis=1)
        logsumexp = maxes + np.log(np.exp(rows - maxes[:, None]).sum(axis=1))
        taken = rows[np.arange(c1 - c0), targets]
        nll = -(taken - logsumexp)  # [chunk]
        top1 = rows.argmax(axis=1) == targets  # [chunk], first max on ties

        positions = np.arange(c0, c1)
        beyond = positions > THRESHOLD

        sum_nll_all += float(nll.sum())
        count_all += int(nll.size)
        top1_all += int(top1.sum())

        sum_nll_beyond += float(nll[beyond].sum())
        count_beyond += int(beyond.sum())
        top1_beyond += int(top1[beyond].sum())

        if (c0 // CHUNK) % 16 == 0:
            print(f"  scored up to position {c1}", flush=True)

    mean_nll_all = sum_nll_all / count_all
    mean_nll_beyond = sum_nll_beyond / count_beyond
    top1_rate_all = top1_all / count_all
    top1_rate_beyond = top1_beyond / count_beyond

    out = {
        "prompt": "p6",
        "num_tokens": t_total,
        "threshold": THRESHOLD,
        "all": {
            "positions": count_all,
            "mean_nll": mean_nll_all,
            "top1_rate": top1_rate_all,
        },
        "beyond_2048": {
            "positions": count_beyond,
            "mean_nll": mean_nll_beyond,
            "top1_rate": top1_rate_beyond,
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1), flush=True)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()