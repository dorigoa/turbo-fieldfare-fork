# usage: scratch/qwen4-venv/bin/python -I docs/plans/qwen4-migration/tools/chat_golden.py \
#   <ref_dir> <cases.json> <out_file>
# Golden della chat Qwen4 (S2): per ogni caso costruisce i segmenti con
# Qwen4ChatEncoder.encode, li serializza come [{text, special}] e verifica che
# to_tokens(segments) coincida con apply_chat_template(..., tokenize=True).
# I casi d'errore registrano il tipo e il messaggio dell'eccezione e
# verificano che apply_chat_template sollevi lo stesso tipo.
import importlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import types

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = os.path.abspath("scratch/hf-home")
os.environ["HF_MODULES_CACHE"] = os.path.abspath("scratch/hf-modules")

# xgrammar is imported lazily inside Qwen4Tokenizer.init_xgrammar (an SGLang
# hook S2 never calls), but transformers checks module imports statically.
# U1 does not list xgrammar, so satisfy the check with a stub.
if importlib.util.find_spec("xgrammar") is None:
    stub = types.ModuleType("xgrammar")
    stub.__spec__ = importlib.machinery.ModuleSpec("xgrammar", loader=None)
    sys.modules["xgrammar"] = stub

from transformers import AutoTokenizer


def main():
    ref_dir, cases_path, out_path = sys.argv[1:4]
    with open(cases_path, encoding="utf-8") as handle:
        cases = json.load(handle)

    tok = AutoTokenizer.from_pretrained(ref_dir, trust_remote_code=True)
    package = type(tok).__module__.rsplit(".", 1)[0]
    encoding = importlib.import_module(package + ".encoding_qwen4")
    enc = encoding.Qwen4ChatEncoder(tok)

    golden = []
    mismatches = []
    errors = 0
    for case in cases:
        name = case["name"]
        messages = case["messages"]
        tools = case.get("tools")
        # Normalize the options exactly as encode() would, so the same values
        # can be passed to apply_chat_template (whose add_generation_prompt
        # default differs from the encoder's).
        options = {
            "add_generation_prompt": case.get("add_generation_prompt", False),
            "preserve_thinking": case.get("preserve_thinking", True),
        }
        if "enable_thinking" in case:
            options["enable_thinking"] = case["enable_thinking"]
        if "reasoning_effort" in case:
            options["reasoning_effort"] = case["reasoning_effort"]

        entry = {"name": name, "messages": messages}
        if tools is not None:
            entry["tools"] = tools
        entry["options"] = options

        try:
            segments = enc.encode(messages, tools=tools, **options)
        except ValueError as err:
            errors += 1
            entry["error"] = type(err).__name__
            entry["error_message"] = str(err)
            golden.append(entry)
            try:
                tok.apply_chat_template(
                    messages, tools=tools, tokenize=True, **options
                )
            except ValueError as err2:
                if type(err2) is not type(err):
                    mismatches.append(
                        f"{name}: apply_chat_template raised {type(err2).__name__}, expected {type(err).__name__}"
                    )
            else:
                mismatches.append(f"{name}: apply_chat_template did not raise")
            continue

        ids = enc.to_tokens(segments)
        api_ids = tok.apply_chat_template(
            messages, tools=tools, tokenize=True, **options
        )
        if list(api_ids) != ids:
            mismatches.append(
                f"{name}: to_tokens and apply_chat_template(tokenize=True) differ"
            )
        entry["segments"] = [
            {"text": seg.text, "special": seg.allow_special} for seg in segments
        ]
        entry["ids"] = ids
        golden.append(entry)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # Escape every "<" as <: semantically identical JSON that keeps raw
    # control markers out of the committed file (plan 2.1).
    text = json.dumps(golden, ensure_ascii=False, indent=1).replace("<", "\\u003c")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")

    print(f"cases: {len(golden)} (error cases: {errors})")
    if mismatches:
        print(f"MISMATCHES: {len(mismatches)}")
        for item in mismatches:
            print(item)
        return 1
    print("apply_chat_template consistency: all equal")
    return 0


if __name__ == "__main__":
    sys.exit(main())