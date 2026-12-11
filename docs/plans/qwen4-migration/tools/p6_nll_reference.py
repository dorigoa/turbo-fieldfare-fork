"""S21 step 8 (user decision 2026-12-11, option b + behaviour check): the
mlx-lm teacher-forced next-token NLL reference for the records of prompt p6.

Runs `mlx-lm` in prefill and, in FP32 over the whole vocabulary, scores the
log-probability of the next token at every position of two token sequences:

- `plain`: the user content of p6 (the ~276 numbered records, the reminder
  and the question) tokenized as plain text, without the chat template. This
  is the asserted reference: the model predicts these tokens with mean NLL
  ~0.03, and mlx-lm agrees with itself across bf16/FP32 and prefill/decode
  (S21 report, step 8, block (c) resolution).
- `chat`: the p6 prompt ids themselves (system turn, user turn with the
  records). Report only: inside a chat user turn the model is not trained to
  predict the tokens, its next-token distribution there is degenerate
  (<|endoftext|> is the argmax at ~13% of the positions) and mlx-lm's own NLL
  moves by ~0.1 nat between bf16 and FP32 or prefill and decode.

Writes `Tests/Qwen4Fixtures/model/p6_nll.json`: for each sequence the mean NLL
and the top-1 rate against the next token, on all positions and on those past
2048, with the number of positions; for `plain` also the token ids. The Swift
test `qsaP6DecodeMatchesGolden` decodes the `plain` ids one token at a time and
compares (mean NLL within 0.02 nat per token, top-1 no more than 1 point lower,
in both sets — C8 p6 entry).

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
# set (the QSA region). A position t predicts token t+1, so the NLL is defined
# for t in 0 .. T-2.
THRESHOLD = 2048
CHUNK = 64


def score(model, ids):
    """Mean NLL and top-1 rate (all positions, positions > THRESHOLD)."""
    hidden = model.model(mx.array(ids)[None])
    mx.eval(hidden)
    n_positions = len(ids) - 1
    sums = {"all": [0.0, 0, 0], "beyond_2048": [0.0, 0, 0]}  # nll, top1, count
    for c0 in range(0, n_positions, CHUNK):
        c1 = min(c0 + CHUNK, n_positions)
        logits = model.lm_head(hidden[:, c0:c1])
        mx.eval(logits)
        rows = np.asarray(logits[0].astype(mx.float32))  # [chunk, V] fp32
        targets = np.asarray(ids[c0 + 1 : c1 + 1], dtype=np.int64)
        # FP32 log-softmax over the whole vocabulary, numerically stable.
        maxes = rows.max(axis=1)
        logsumexp = maxes + np.log(np.exp(rows - maxes[:, None]).sum(axis=1))
        nll = -(rows[np.arange(c1 - c0), targets] - logsumexp)
        top1 = rows.argmax(axis=1) == targets  # first max on ties
        beyond = np.arange(c0, c1) > THRESHOLD
        for key, sel in (("all", np.ones_like(beyond)), ("beyond_2048", beyond)):
            sums[key][0] += float(nll[sel].sum())
            sums[key][1] += int(top1[sel].sum())
            sums[key][2] += int(sel.sum())
    out = {"num_tokens": len(ids), "threshold": THRESHOLD}
    for key, (nll_sum, top1_sum, count) in sums.items():
        out[key] = {
            "positions": count,
            "mean_nll": nll_sum / count,
            "top1_rate": top1_sum / count,
        }
    return out


def main():
    print("loading model (lazy)...", flush=True)
    model, tokenizer = load(MODEL_DIR, lazy=True)

    print("replacing n-gram tables with disk reads...", flush=True)
    tables = model.model.layers[1].ple.ple_embedding["ngram_embedding"]
    for h in range(mg.NGRAM_HEADS):
        tables[h] = mg.DiskNgramTable(h, HEADERS, MODEL_DIR)
    mx.eval(model.parameters())
    print("weights evaluated.", flush=True)

    with open(PROMPTS, encoding="utf-8") as handle:
        prompts = json.load(handle)
    p6 = next(p for p in prompts if p["name"] == "p6")
    chat_ids = p6["ids"]
    plain_ids = tokenizer.encode(p6["messages"][0]["content"], add_special_tokens=False)
    print(f"p6 chat: {len(chat_ids)} tokens; plain: {len(plain_ids)} tokens", flush=True)

    print("prefill + scoring: plain...", flush=True)
    plain = score(model, plain_ids)
    plain["ids"] = [int(i) for i in plain_ids]
    print("prefill + scoring: chat...", flush=True)
    chat = score(model, chat_ids)

    out = {"prompt": "p6", "reference": "mlx-lm bf16 prefill", "plain": plain, "chat": chat}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    summary = {k: {kk: vv for kk, vv in v.items() if kk != "ids"} for k, v in out.items() if isinstance(v, dict)}
    print(json.dumps(summary, indent=1), flush=True)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
