"""S21 step 9 (block resolution 2026-12-11, S21 report): the FP32 greedy
reference of p0-p5 with mlx-lm.

The S9 golden `greedy.json` is mlx-lm in bf16 with the prompt as one prefill.
At bf16 the greedy continuation depends on the numerical route: mlx-lm itself,
decoding the prompt one token at a time (the runner's route), matches its own
golden on only 2 of 6 prompts, and in FP32 on 3 of 6. In FP32 the prompt as one
prefill and one token at a time give the same 32 tokens on all six prompts, so
the FP32 continuation is the route-independent reference of step 9.

For each prompt this writes the greedy tokens (32, or up to EOS / im_end, the
stop token included as in the S9 recipe's `stop`), and at every step the top-2
ids and logits, so the Swift test can explain a divergence with the reference
margin next to its own. Writes `Tests/Qwen4Fixtures/model/greedy_fp32.json`.

Model and tokens are reused from `make_model_golden.py` exactly as
`p6_nll_reference.py` does (lazy load + on-disk n-gram tables).

Run from the repository root (the runner must be stopped — memory, 2.4):
  docs/plans/qwen4-migration/tools/bg.sh start s21-greedy32 \
    scratch/qwen4-venv/bin/python -I \
    docs/plans/qwen4-migration/tools/greedy_fp32_reference.py
  docs/plans/qwen4-migration/tools/bg.sh wait s21-greedy32
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "docs" / "plans" / "qwen4-migration" / "tools"))

import make_model_golden as mg  # noqa: E402  (DiskNgramTable, tokens)
import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402

MODEL_DIR = str(REPO / "scratch" / "qwen4-mlx")
HEADERS = json.loads(
    (REPO / "Tests" / "Qwen4Fixtures" / "checkpoint" / "headers.json").read_text()
)
PROMPTS = REPO / "Tests" / "Qwen4Fixtures" / "model" / "prompts.json"
OUT = REPO / "Tests" / "Qwen4Fixtures" / "model" / "greedy_fp32.json"
NAMES = ["p0", "p1", "p2", "p3", "p4", "p5"]
STOPS = {mg.EOS_TOKEN: "eos", mg.IM_END_TOKEN: "im_end"}


def greedy(model, ids, token_by_token):
    """The S9 recipe (`greedy_generate`) with the top-2 of every step."""
    cache = model.make_cache()
    if token_by_token:
        for t in ids:
            logits = model(mx.array([[t]]), cache)
            mx.eval(logits)
    else:
        logits = model(mx.array(ids)[None], cache)
        mx.eval(logits)
    tokens, top2_ids, top2_logits = [], [], []
    stop, stop_index = "length", None
    for i in range(mg.GREEDY_TOKENS):
        row = np.asarray(logits[0, -1].astype(mx.float32))
        order = np.argsort(-row, kind="stable")[:2]  # first max on ties
        top2_ids.append([int(order[0]), int(order[1])])
        top2_logits.append([float(row[order[0]]), float(row[order[1]])])
        tok = int(order[0])
        if tok in STOPS:
            stop, stop_index = STOPS[tok], i
            break
        tokens.append(tok)
        if i == mg.GREEDY_TOKENS - 1:
            break
        logits = model(mx.array([[tok]]), cache)
        mx.eval(logits)
    return {
        "tokens": tokens,
        "stop": stop,
        "stop_index": stop_index,
        "prompt_len": len(ids),
        "top2_ids": top2_ids,
        "top2_logits": top2_logits,
    }


def main():
    print("loading model (lazy)...", flush=True)
    model, tokenizer = load(MODEL_DIR, lazy=True)
    tables = model.model.layers[1].ple.ple_embedding["ngram_embedding"]
    for h in range(mg.NGRAM_HEADS):
        tables[h] = mg.DiskNgramTable(h, HEADERS, MODEL_DIR)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    print("weights evaluated (FP32).", flush=True)

    prompts = {p["name"]: p for p in json.loads(PROMPTS.read_text(encoding="utf-8"))}
    golden = json.loads((REPO / "Tests/Qwen4Fixtures/model/greedy.json").read_text())
    out = {"reference": "mlx-lm FP32, prompt as one prefill (S9 greedy recipe)"}
    for name in NAMES:
        ids = prompts[name]["ids"]
        prefill = greedy(model, ids, token_by_token=False)
        stepwise = greedy(model, ids, token_by_token=True)
        same_route = prefill["tokens"] == stepwise["tokens"] and prefill["stop"] == stepwise["stop"]
        prefill["route_independent"] = same_route
        prefill["identical_to_bf16_golden"] = (
            prefill["tokens"] == golden[name]["tokens"] and prefill["stop"] == golden[name]["stop"]
        )
        out[name] = prefill
        print(
            f"{name}: route-independent {same_route}; identical to greedy.json "
            f"{prefill['identical_to_bf16_golden']}; stop {prefill['stop']}; "
            f"text {tokenizer.decode(prefill['tokens'])!r}",
            flush=True,
        )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
