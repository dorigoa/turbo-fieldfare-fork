# usage: python3 -I make_passkey_prompt.py <token_approssimativi> <seme> <out.json>
# Writes a --messages-file JSON for the S23 passkey proofs (Appendix E of the
# plan): one user message with deterministic filler lines (like p6), the
# sentence "The secret passkey is NNNNN. Remember it." in the middle (NNNNN
# derived from the seed), and the final question. The token estimate is 1.3
# tokens per word; the CLI prints the true prompt token count, which belongs
# in the report.
import json
import sys
from pathlib import Path

TOKENS_PER_WORD = 1.3
FILLER_WORDS = 9  # "Record i: the code of item i is code."
KEY_SENTENCE = "The secret passkey is {key}. Remember it."
QUESTION = "What is the secret passkey? Answer with the number only."


def record_code(i: int) -> int:
    return (i * 7919) % 10000


def filler_line(i: int) -> str:
    return f"Record {i}: the code of item {i} is {record_code(i)}."


def passkey_number(seed: int) -> int:
    return 10000 + seed % 90000


def build_text(approx_tokens: int, seed: int) -> str:
    key = passkey_number(seed)
    words_needed = approx_tokens / TOKENS_PER_WORD
    fixed_words = len(KEY_SENTENCE.format(key=key).split()) + len(QUESTION.split())
    fillers = max(1, round((words_needed - fixed_words) / FILLER_WORDS))
    half = fillers // 2
    lines = []
    for i in range(1, fillers + 1):
        if i == half + 1:
            lines.append(KEY_SENTENCE.format(key=key))
        lines.append(filler_line(i))
    lines.append(QUESTION)
    return "\n".join(lines) + "\n"


def main() -> int:
    if len(sys.argv) != 4:
        print(
            "uso: make_passkey_prompt.py <token_approssimativi> <seme> <out.json>",
            file=sys.stderr,
        )
        return 2
    approx = int(sys.argv[1])
    seed = int(sys.argv[2])
    out = Path(sys.argv[3])
    text = build_text(approx, seed)
    out.write_text(
        json.dumps([{"role": "user", "content": text}], ensure_ascii=False, indent=1)
        + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {out} (~{approx} tokens, key {passkey_number(seed)}, "
        f"{len(text.splitlines())} lines)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())