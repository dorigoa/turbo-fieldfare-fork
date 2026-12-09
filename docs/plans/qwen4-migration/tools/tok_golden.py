# usage: scratch/qwen4-venv/bin/python -I docs/plans/qwen4-migration/tools/tok_golden.py \
#   <ref_dir> <mlx_tokenizer_json> <cases.json> <control_cases.json> <out_dir>
# Golden del tokenizer Qwen4 (S2): dati con tokenize_segment(allow_special=False),
# controllo con allow_special=True. Confronto con il `tokenizers` del
# tokenizer.json del checkpoint sui soli testi senza testi di token speciali;
# ogni differenza fa exit 1 (D10 si basa su tokenizer.json).
import json
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = os.path.abspath("scratch/hf-home")
os.environ["HF_MODULES_CACHE"] = os.path.abspath("scratch/hf-modules")

import importlib.machinery
import importlib.util
import types

# xgrammar is imported lazily inside Qwen4Tokenizer.init_xgrammar (an SGLang
# hook S2 never calls), but transformers checks module imports statically.
# U1 does not list xgrammar, so satisfy the check with a stub.
if importlib.util.find_spec("xgrammar") is None:
    stub = types.ModuleType("xgrammar")
    stub.__spec__ = importlib.machinery.ModuleSpec("xgrammar", loader=None)
    sys.modules["xgrammar"] = stub

from transformers import AutoTokenizer
from tokenizers import Tokenizer


def main():
    ref_dir, mlx_json, cases_path, control_path, out_dir = sys.argv[1:6]

    with open(cases_path, encoding="utf-8") as handle:
        cases = json.load(handle)
    with open(control_path, encoding="utf-8") as handle:
        control_cases = json.load(handle)

    tok = AutoTokenizer.from_pretrained(ref_dir, trust_remote_code=True)
    spec = Tokenizer.from_file(mlx_json)
    with open(mlx_json, encoding="utf-8") as handle:
        special_texts = [
            entry["content"] for entry in json.load(handle)["added_tokens"]
        ]

    def contains_special(text):
        return any(special in text for special in special_texts)

    golden = []
    mismatches = []
    compared = 0
    for index, text in enumerate(cases):
        ids = tok.tokenize_segment(text, allow_special=False)
        decoded = tok.decode(ids)
        golden.append({"text": text, "ids": ids, "decoded": decoded})
        if contains_special(text):
            continue
        compared += 1
        reference_ids = spec.encode(text, add_special_tokens=False).ids
        if reference_ids != ids:
            mismatches.append(
                {"index": index, "text": text, "reference": ids, "tokenizer_json": reference_ids}
            )

    control_golden = [
        {"text": text, "ids": tok.tokenize_segment(text, allow_special=True)}
        for text in control_cases
    ]

    os.makedirs(out_dir, exist_ok=True)
    for name, payload in (
        ("tokenizer_golden.json", golden),
        ("control_golden.json", control_golden),
    ):
        # Escape every "<" as <: semantically identical JSON that keeps
        # raw control markers out of the committed files (plan 2.1).
        text = json.dumps(payload, ensure_ascii=False, indent=1).replace("<", "\\u003c")
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as handle:
            handle.write(text + "\n")

    print(f"data cases: {len(golden)} (compared with tokenizer.json: {compared})")
    print(f"control cases: {len(control_golden)}")
    if mismatches:
        print(f"MISMATCHES: {len(mismatches)}")
        for item in mismatches:
            print(json.dumps(item, ensure_ascii=False)[:400])
        return 1
    print("tokenizer.json comparison: all equal")
    return 0


if __name__ == "__main__":
    sys.exit(main())