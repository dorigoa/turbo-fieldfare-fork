# usage: scratch/qwen4-venv/bin/python -I docs/plans/qwen4-migration/tools/parse_golden.py \
#   <ref_dir> <cases.json> <out.json>
# Golden del parser Qwen4 (S2): per ogni caso costruisce un corpo di risposta
# con Qwen4ChatEncoder (prompt di generazione + turno assistant), lo tokenizza
# e lo registra come "build". Poi:
#   raw   = encoding.parse_assistant_response_ids(ids, tok)
#   typed = tok_compat.parse_response(testo_decodificato, prefix=prompt_text, tools=tools)
#           (solo per i casi con tool).
# I casi d'errore ("/THINK mancante", "tool call incompleta", markup rotto)
# danneggiano il corpo renderizzato: il parser deve sollevare l'eccezione
# attesa, registrata come tipo e messaggio.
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


def _normalize_options(case):
    options = {
        "add_generation_prompt": case.get("add_generation_prompt", False),
        "preserve_thinking": case.get("preserve_thinking", True),
    }
    if "enable_thinking" in case:
        options["enable_thinking"] = case["enable_thinking"]
    if "reasoning_effort" in case:
        options["reasoning_effort"] = case["reasoning_effort"]
    return options


def _segment_json(segments):
    return [{"text": seg.text, "special": seg.allow_special} for seg in segments]


def _build_body(enc, encoding, case, tools, options):
    """Render the assistant body conversation and damage it when asked.

    Returns (segments, ids, damage_notes). The generated body is the body
    conversation rendered by the encoder's turn methods and tokenized per
    segment, without the system scaffolding encode() prepends (the real body
    starts right after the generation prompt, with IM_START assistant +
    THINK); damage operations then remove control pieces or rewrite markup
    so the parser sees an incomplete or invalid assistant block.
    """
    messages = case["messages"]
    body_segments: list = []
    thinking_off = options.get("reasoning_effort") == "off"
    if case.get("raw_think_open"):
        # The runtime hands the parser the think prefill first: an input that
        # starts with the THINK control. Render the assistant turn normally
        # (so tool calls and the closing IM_END are exact), then drop the
        # leading IM_START assistant segment: the input then starts with
        # THINK, like the runtime prefill. An unclosed think block is asked
        # with damage (the closing segment is removed below).
        for m in messages:
            role = m.get("role")
            if role == "assistant":
                enc._render_assistant(
                    body_segments, m, thinking_off=thinking_off
                )
            elif role == "tool":
                enc._render_tool(body_segments, m)
            else:
                raise ValueError(f"body message with unsupported role: {role!r}")
        if body_segments and body_segments[0].text == encoding.IM_START + "assistant\n":
            body_segments = body_segments[1:]
        notes = [{"raw_think_open": True}]
        body_segments_ids = enc.to_tokens(body_segments)
        if case.get("damage") is not None:
            needle = case["damage"]["segment"]
            keep = []
            removed = False
            for seg in body_segments:
                if not removed and seg.text == needle:
                    removed = True
                    notes.append({"removed_segment": needle})
                    continue
                keep.append(seg)
            if not removed:
                raise ValueError(
                    f"damage.segment {needle!r} not found in the body segments"
                )
            body_segments = keep
            body_segments_ids = enc.to_tokens(body_segments)
        return body_segments, body_segments_ids, notes
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            enc._render_assistant(
                body_segments, m, thinking_off=thinking_off
            )
        elif role == "tool":
            enc._render_tool(body_segments, m)
        else:
            raise ValueError(f"body message with unsupported role: {role!r}")
    notes = []

    damage = case.get("damage")
    if damage is not None:
        needle = damage["segment"]
        keep = []
        removed = False
        for seg in body_segments:
            if not removed and seg.text == needle:
                removed = True
                notes.append({"removed_segment": needle})
                continue
            keep.append(seg)
        if not removed:
            raise ValueError(f"damage.segment {needle!r} not found in the body segments")
        body_segments = keep

    if case.get("drop_tool_call_close"):
        # Drop the closing control of the tool call: the body then opens a
        # function block but never closes it.
        close = case["drop_tool_call_close"]
        out = []
        dropped = False
        for seg in body_segments:
            if not dropped and seg.text == close and seg.allow_special:
                dropped = True
                notes.append({"removed_segment": close})
                continue
            out.append(seg)
        if not dropped:
            raise ValueError(f"drop_tool_call_close {close!r} not found")
        body_segments = out

    if case.get("break_markup"):
        # Rewrite the data segment that holds the tool-call body so the
        # parameter block is never closed: the parser must reject it.
        out = []
        broken = False
        for seg in body_segments:
            if not broken and not seg.allow_special and "</" in seg.text:
                seg.text = seg.text.replace("</", "\u200b</")
                broken = True
                notes.append({"broke_markup": True})
                continue
            out.append(seg)
        if not broken:
            raise ValueError("break_markup: no tool-call body segment found")
        body_segments = out

    ids = enc.to_tokens(body_segments)
    if case.get("also_drop_ids"):
        drop = set(case["also_drop_ids"])
        ids = [tid for tid in ids if tid not in drop]
        notes.append({"dropped_ids": sorted(drop)})
    return body_segments, ids, notes


def main():
    ref_dir, cases_path, out_path = sys.argv[1:4]
    with open(cases_path, encoding="utf-8") as handle:
        cases = json.load(handle)

    tok = AutoTokenizer.from_pretrained(ref_dir, trust_remote_code=True)
    package = type(tok).__module__.rsplit(".", 1)[0]
    encoding = importlib.import_module(package + ".encoding_qwen4")
    enc = encoding.Qwen4ChatEncoder(tok)
    compat = AutoTokenizer.from_pretrained(os.path.join(ref_dir, "tokenizer-compat"))

    golden = []
    mismatches = []
    for case in cases:
        name = case["name"]
        # "context" is the preceding history; "messages" the generated body.
        # The prompt is the context with a generation prompt (IM_START
        # assistant + THINK); the body ids start right after the prompt,
        # which is what parse_assistant_response_ids expects.
        tools = case.get("tools")
        options = _normalize_options(case)
        prompt_options = dict(options)
        prompt_options["add_generation_prompt"] = True
        prompt_segments = enc.encode(
            case.get("context") or [], tools=tools, **prompt_options
        )
        prompt_ids = enc.to_tokens(prompt_segments)

        body_segments, body_ids, notes = _build_body(enc, encoding, case, tools, options)
        # parse_assistant_response_ids parses the generated body ids only;
        # "including think prefill" means the body itself may start with the
        # THINK control (the runtime prefill), not that the prompt ids are
        # part of the input. With the generation prompt the body always
        # starts with IM_START assistant, so the think-prefill cases build
        # their own raw body (raw_think_open) that starts with THINK.
        ids = list(body_ids)
        if case.get("trailing_text"):
            ids = ids + tok.tokenize_segment(case["trailing_text"], allow_special=False)

        build = {
            "prompt_segments": _segment_json(prompt_segments),
            "prompt_ids": prompt_ids,
            "body_segments": _segment_json(body_segments),
            "body_ids": body_ids,
        }
        if case.get("trailing_text"):
            # The trailing text is appended to the parse input only; record
            # it so the golden shows where the input extends past the body.
            build["trailing_text"] = case["trailing_text"]
        if notes:
            build["damage"] = notes

        entry = {"name": name, "ids": ids, "build": build}
        if tools is not None:
            entry["tools"] = tools

        expected_error = case.get("error")
        if expected_error is not None:
            try:
                encoding.parse_assistant_response_ids(ids, tok)
            except ValueError as err:
                if type(err).__name__ != expected_error:
                    mismatches.append(
                        f"{name}: expected error {expected_error}, got {type(err).__name__}"
                    )
                entry["error"] = type(err).__name__
                entry["error_message"] = str(err)
            else:
                mismatches.append(
                    f"{name}: expected error {expected_error}, no exception raised"
                )
            golden.append(entry)
            continue

        raw = encoding.parse_assistant_response_ids(ids, tok)
        entry["raw"] = raw

        text = tok.decode(ids)
        prefix_text = "".join(seg.text for seg in prompt_segments)
        entry["prompt_text"] = prefix_text
        if tools:
            typed = compat.parse_response(text, prefix=prefix_text, tools=tools)
            entry["typed"] = typed
        else:
            entry["typed"] = None

        golden.append(entry)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # Escape every "<" as <: semantically identical JSON that keeps raw
    # control markers out of the committed file (plan 2.1).
    text_out = json.dumps(golden, ensure_ascii=False, indent=1).replace("<", "\\u003c")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(text_out + "\n")

    tool_cases = sum(1 for c in cases if c.get("tools"))
    error_cases = sum(1 for c in cases if c.get("error") is not None)
    print(f"cases: {len(golden)} (with tools: {tool_cases}, error cases: {error_cases})")
    if mismatches:
        print(f"MISMATCHES: {len(mismatches)}")
        for item in mismatches:
            print(item)
        return 1
    print("parse_assistant_response_ids / parse_response: no unexpected failures")
    return 0


if __name__ == "__main__":
    sys.exit(main())