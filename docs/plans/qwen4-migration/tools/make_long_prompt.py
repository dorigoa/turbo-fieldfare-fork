# usage: python3 -I make_long_prompt.py [out.json]
# Writes docs/plans/qwen4-migration/tools/cases/model_prompts.json: the S9
# model prompts p0-p6 of Appendix D. p6 is the long chat prompt (about 6.000
# tokens of numbered records, a sentence pointing at a key item in the middle,
# and the final question about that item's code). Everything is deterministic;
# no tokenizer is needed here (the ids come from the reference encoder in
# make_model_golden.py).
import json
import sys
from pathlib import Path

RECORDS = 440
KEY_ITEM = 217


def record_code(i: int) -> int:
    return (i * 7919) % 10000


def long_prompt_text() -> str:
    lines = []
    half = RECORDS // 2
    for i in range(1, RECORDS + 1):
        lines.append(f"Record {i}: the code of item {i} is {record_code(i)}.")
        if i == half:
            lines.append(
                f"Please remember: a later question will ask about the code "
                f"of item {KEY_ITEM}."
            )
    lines.append(
        f"Question: what is the code of item {KEY_ITEM}? "
        f"Answer with the number only."
    )
    return "\n".join(lines) + "\n"


PROMPTS = [
    {"name": "p0", "kind": "text", "text": "The capital of France is"},
    {
        "name": "p1",
        "kind": "text",
        "text": 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    },
    {
        "name": "p2",
        "kind": "text",
        "text": "La Divina Commedia è un poema scritto da",
    },
    {"name": "p3", "kind": "text", "text": "人工智能的发展历史可以追溯到"},
    {
        "name": "p4",
        "kind": "chat",
        "reasoning_effort": "off",
        "messages": [
            {"role": "user", "content": "What is 17 * 23? Answer with the number only."}
        ],
    },
    {
        "name": "p5",
        "kind": "chat",
        "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "Name three primary colors."}],
    },
    {
        "name": "p6",
        "kind": "chat",
        "reasoning_effort": "off",
        "messages": [{"role": "user", "content": long_prompt_text()}],
    },
]


def main() -> int:
    out = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent / "cases" / "model_prompts.json"
    )
    out.write_text(
        json.dumps(PROMPTS, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"wrote {out} ({len(PROMPTS)} prompts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())