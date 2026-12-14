# usage: scratch/qwen4-venv/bin/python -I make_model_golden.py <model_dir> <headers.json> <prompts.json> <out_dir> [only]
# S9 model golden (Appendix D, C7). `only` is optional: "all" (default) or
# "p0" (only the p0-dependent files, for the step 6 determinism re-run).
# The n-gram tables are replaced by on-disk reads (numpy memmap + mx.dequantize)
# before evaluating the weights, so the peak stays inside the 36 GB budget.
import base64
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = os.path.abspath("scratch/hf-home")
os.environ["HF_MODULES_CACHE"] = os.path.abspath("scratch/hf-modules")

# xgrammar is imported lazily inside Qwen4Tokenizer.init_xgrammar (an SGLang
# hook never called here), but transformers checks module imports statically.
# U1 does not list xgrammar, so satisfy the check with a stub (as in S2).
if importlib.util.find_spec("xgrammar") is None:
    stub = types.ModuleType("xgrammar")
    stub.__spec__ = importlib.machinery.ModuleSpec("xgrammar", loader=None)
    sys.modules["xgrammar"] = stub

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

import mlx_lm.layers.recurrent as recurrent
import mlx_lm.models.qwen4_exp.layers as ql
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, PLELayer, QSAIndexer

REPO_ROOT = Path(__file__).resolve().parents[4]
REF_DIR = REPO_ROOT / "scratch" / "qwen4-reference"

EOS_TOKEN = 248044  # ENDOFTEXT
IM_END_TOKEN = 248046
NGRAM_HEADS = 16
ROPE_POSITIONS = [0, 1, 2047, 2048, 65535, 262143, 524287, 1048575]
QSA_POSITIONS = [2100, 2500, 3000, 3500, 4000, 4500, 5000]  # plus the last
QSA_LAYERS = [3, 39]
GREEDY_TOKENS = 32
INTERNAL_TOKENS = 8


# ---------------------------------------------------------------- encoders

def as_f32(a):
    """numpy view of an array; mlx float arrays go through float32 (exact)."""
    if isinstance(a, mx.array):
        if a.dtype == mx.float32:
            return np.asarray(a)
        if a.dtype in (mx.bfloat16, mx.float16):
            return np.asarray(a.astype(mx.float32))
        return np.asarray(a)
    return np.asarray(a)


def enc(a, f16=False):
    a = as_f32(a)
    if f16:
        return {
            "shape": list(a.shape),
            "f16b64": base64.b64encode(a.astype("<f2").tobytes()).decode(),
        }
    return {
        "shape": list(a.shape),
        "f32b64": base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode(),
    }


def enc64(a):
    a = np.ascontiguousarray(a, dtype="<f8")
    return {
        "shape": list(a.shape),
        "f64b64": base64.b64encode(a.tobytes()).decode(),
    }


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def sq0(a):
    """Drop the batch axis of a captured [1, ...] array."""
    return as_f32(a)[0]


# ------------------------------------------------------------ n-gram tables

class DiskNgramTable:
    """One n-gram head read from the checkpoint shards on demand (Appendix D).

    Each row is 64 B of packed U32 weight, 4 B of BF16 scales and 4 B of BF16
    biases; the dequantization mirrors nn.QuantizedEmbedding.__call__.
    """

    def __init__(self, head, headers, model_dir):
        prefix = f"model.layers.1.ple.ple_embedding.ngram_embedding.{head}"
        self.head = head
        self.recorder = None  # set only during the layer-1 golden run
        self.mm = {}
        for name, dtype in (
            ("weight", np.uint32),
            ("scales", np.uint16),
            ("biases", np.uint16),
        ):
            meta = headers[f"{prefix}.{name}"]
            rows, cols = meta["shape"]
            self.mm[name] = np.memmap(
                os.path.join(model_dir, meta["shard"]),
                dtype=dtype,
                mode="r",
                offset=meta["start"],
                shape=(rows, cols),
            )

    @staticmethod
    def _bf16(u16):
        f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return mx.array(f32).astype(mx.bfloat16)

    def __call__(self, idx):
        idx_np = np.asarray(idx)
        w = self.mm["weight"][idx_np]
        s = self._bf16(self.mm["scales"][idx_np])
        b = self._bf16(self.mm["biases"][idx_np])
        out = mx.dequantize(
            mx.array(w), scales=s, biases=b, group_size=64, bits=4, mode="affine"
        )
        if self.recorder is not None:
            self.recorder.append((self.head, idx_np.copy(), out))
        return out


# ------------------------------------------------------------- capture tooling

# id() of the DecoderLayer currently running; set by the class-level patch.
CAP = {"layer": None}
# The active run; None means no capture.
RUN = {"active": None}


def active_store():
    run = RUN["active"]
    if run is None or run.get("cap_layer_id") is None:
        return None
    if id(CAP["layer"]) != run["cap_layer_id"]:
        return None
    return run["store"]


class CaptureCall:
    """Wraps a single-argument module (Linear, RMSNorm, Conv1d, Embedding)."""

    def __init__(self, inner, store, key, record_in=False):
        self.inner = inner
        self.store = store
        self.key = key
        self.record_in = record_in

    def __call__(self, x, *args, **kw):
        out = self.inner(x, *args, **kw)
        self.store.setdefault(self.key + "_out", []).append(out)
        if self.record_in:
            self.store.setdefault(self.key + "_in", []).append(x)
        return out


class CaptureGatedNorm:
    """Wraps RMSNormGated, which takes (x, gate)."""

    def __init__(self, inner, store, key):
        self.inner = inner
        self.store = store
        self.key = key

    def __call__(self, x, gate):
        out = self.inner(x, gate)
        self.store.setdefault(self.key, []).append(out)
        return out


class CaptureRope:
    """Wraps nn.RoPE; records every output in call order."""

    def __init__(self, inner, store, key):
        self.inner = inner
        self.store = store
        self.key = key

    def __call__(self, x, offset=0):
        out = self.inner(x, offset=offset)
        self.store.setdefault(self.key, []).append(out)
        return out


class CaptureGR:
    """Duplicates GatedResidual.__call__ while storing the intermediates.

    Returns the original result and asserts the duplicate is identical.
    """

    def __init__(self, inner, store, keys, prefix=""):
        self.inner = inner
        self.store = store
        self.keys = keys
        self.prefix = prefix

    def __call__(self, hyper):
        gr = self.inner
        orig_x, orig_inj = gr(hyper)
        normed = gr.hc_norm(hyper)
        down = gr.input_mix_weight_down(normed)
        a = nn.silu(down[..., : gr.lowrank] / gr.hc)
        g = mx.sigmoid(gr.input_mix_weight_up(a))
        w = g.reshape(*g.shape[:-1], gr.hc, gr.d)
        mixed = (w * normed.reshape(*normed.shape[:-1], gr.hc, gr.d)).mean(axis=-2)
        inject = 2 * mx.sigmoid(down[..., gr.lowrank :] / gr.hc)
        if not mx.array_equal(orig_x, mixed) or not mx.array_equal(orig_inj, inject):
            raise AssertionError("GatedResidual capture diverges from the original")
        if "n" in self.keys:
            self.store[self.prefix + "n"] = normed
        if "d" in self.keys:
            self.store[self.prefix + "d"] = down
        if "a" in self.keys:
            self.store[self.prefix + "a"] = a
        if "g" in self.keys:
            self.store[self.prefix + "g"] = g
        if "x" in self.keys:
            self.store[self.prefix + "x"] = mixed
        if "inj" in self.keys:
            self.store[self.prefix + "inj"] = inject
        return orig_x, orig_inj


class CaptureMoe:
    """Duplicates SparseMoeBlock.__call__ while storing the intermediates."""

    def __init__(self, inner, store):
        self.inner = inner
        self.store = store

    def __call__(self, x):
        moe = self.inner
        logits = moe.gate(x.astype(mx.float32))
        idx = mx.argpartition(-logits, moe.top_k - 1, axis=-1)[..., : moe.top_k]
        idx = mx.stop_gradient(idx)
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        routed = (moe.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
        sg = mx.sigmoid(moe.shared_expert_gate(x))
        shared_out = sg * moe.shared_expert(x)
        final = routed + shared_out
        orig = moe(x)
        if not mx.array_equal(final, orig):
            raise AssertionError("SparseMoeBlock capture diverges from the original")
        self.store["moe_logits"] = logits
        self.store["moe_idx"] = idx
        self.store["moe_w"] = w
        self.store["routed_out"] = routed
        self.store["sg"] = sg
        self.store["shared_out"] = shared_out
        self.store["moe_out"] = final
        return orig


# Class-level patches, installed once. They only record for the active run.

_orig_dl_call = DecoderLayer.__call__


def _dl_call(self, h, **kw):
    CAP["layer"] = self
    run = RUN["active"]
    dl = run.get("dl_layers", {}).get(id(self)) if run is not None else None
    if dl is not None:
        dl.setdefault("H_in", []).append(h)
    out = _orig_dl_call(self, h, **kw)
    CAP["layer"] = None
    if dl is not None:
        dl.setdefault("H_out", []).append(out)
    return out


DecoderLayer.__call__ = _dl_call

_orig_ple_call = PLELayer.__call__


def _ple_call(self, *args, **kw):
    out = _orig_ple_call(self, *args, **kw)
    run = RUN["active"]
    if (
        run is not None
        and run.get("cap_layer_id") is not None
        and id(CAP["layer"]) == run["cap_layer_id"]
    ):
        run["store"]["ple_out"] = out
    return out


PLELayer.__call__ = _ple_call

_orig_qsa_call = QSAIndexer.__call__


def _qsa_call(self, x, cache=None):
    out = _orig_qsa_call(self, x, cache)
    run = RUN["active"]
    if run is not None:
        entry = run.get("qsa", {}).get(id(self))
        if entry is not None:
            entry["selection"] = out
    return out


QSAIndexer.__call__ = _qsa_call


def _patch_guarded(module, name, key, mapper):
    orig = getattr(module, name)

    def wrapper(*a, **kw):
        out = orig(*a, **kw)
        store = active_store()
        if store is not None:
            store.setdefault(key, []).append(mapper(out, a, kw))
        return out

    setattr(module, name, wrapper)
    return orig


# Guarded module-level functions (shared by every layer; the CAP check keeps
# only the active target layer).
_patch_guarded(ql, "normalize_qk", "dn_qk", lambda out, a, kw: out)
_patch_guarded(
    ql,
    "gated_delta_update",
    "gdu",
    lambda out, a, kw: {"out": out[0], "state": out[1], "q": a[0], "k": a[1], "v": a[2]},
)
_patch_guarded(ql, "_inject", "injects", lambda out, a, kw: out)
_patch_guarded(ql, "scaled_dot_product_attention", "sdpa", lambda out, a, kw: out)
_patch_guarded(recurrent, "compute_g", "dg", lambda out, a, kw: out)


# ------------------------------------------------------------------- helpers

def reference_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(REF_DIR), trust_remote_code=True)
    package = type(tok).__module__.rsplit(".", 1)[0]
    encoding = importlib.import_module(package + ".encoding_qwen4")
    return tok, encoding.Qwen4ChatEncoder(tok)


def build_ids(prompts, tok_ref, chat_enc):
    out = []
    for p in prompts:
        if p["kind"] == "text":
            ids = tok_ref.tokenize_segment(p["text"], allow_special=False)
        else:
            segments = chat_enc.encode(
                p["messages"],
                tools=None,
                add_generation_prompt=True,
                enable_thinking=None,
                reasoning_effort=p.get("reasoning_effort"),
                preserve_thinking=True,
            )
            ids = chat_enc.to_tokens(segments)
        entry = {"name": p["name"], "kind": p["kind"], "ids": list(map(int, ids))}
        if p["kind"] == "text":
            entry["text"] = p["text"]
        else:
            entry["messages"] = p["messages"]
            entry["reasoning_effort"] = p.get("reasoning_effort")
        out.append(entry)
    return out


def top20(logits):
    """logits: [1, T, V] -> (top ids [T,20] lists, top logits [T,20] f32)."""
    logits2 = logits[0]
    order = mx.argsort(-logits2, axis=-1)[:, :20]
    top = mx.take_along_axis(logits2, order, axis=-1)
    mx.eval(order, top)
    return order.tolist(), as_f32(top)


def greedy_generate(model, ids, n_tokens=GREEDY_TOKENS):
    cache = model.make_cache()
    logits = model(mx.array(ids)[None], cache)
    mx.eval(logits)
    tokens = []
    stop, stop_index = "length", None
    tok = int(mx.argmax(logits[0, -1]))
    for i in range(n_tokens):
        if tok == EOS_TOKEN or tok == IM_END_TOKEN:
            stop = "eos" if tok == EOS_TOKEN else "im_end"
            stop_index = i
            break
        tokens.append(tok)
        if i == n_tokens - 1:
            break
        logits = model(mx.array([[tok]]), cache)
        mx.eval(logits)
        tok = int(mx.argmax(logits[0, -1]))
    return {
        "tokens": tokens,
        "stop": stop,
        "stop_index": stop_index,
        "prompt_len": len(ids),
    }


def recompute_qsa(indexer, x, budget=512):
    """Rebuild the QSA scores exactly as QSAIndexer.__call__ does on the
    cache=None prefill path. Returns (top_ids [T,k], top_scores [T,k])."""
    T = x.shape[1]
    u = indexer.index_qk_proj(x)
    q = u[..., :512].reshape(1, T, 4, 128)
    raw_k = u[..., 512:].reshape(1, T, 128)
    nb = T // 4
    blocks = raw_k[:, : nb * 4].reshape(1, nb, 4, 128)
    bk = blocks.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
    bk = indexer.block_rope(indexer.k_layernorm(bk))
    qn = indexer.q_layernorm(q).transpose(0, 2, 1, 3)
    qn = indexer.rope(qn, offset=0).astype(mx.float32)
    scores = qn @ bk[:, None].astype(mx.float32).swapaxes(-1, -2)
    scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(128)
    n_complete = (mx.arange(T) + 1) // 4
    cols = mx.arange(nb)
    scores = mx.where(cols[None, None, :] < n_complete[None, :, None], scores, -mx.inf)
    k = min(budget, nb)
    top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
    top_scores = mx.take_along_axis(scores, top, axis=-1)
    mx.eval(top, top_scores)
    return as_f32(top), as_f32(top_scores), nb


# ----------------------------------------------------------------------- main

def main():
    model_dir, headers_path, prompts_path, out_dir = sys.argv[1:5]
    only = sys.argv[5] if len(sys.argv) > 5 else "all"
    headers = json.loads(Path(headers_path).read_text())
    with open(prompts_path, encoding="utf-8") as handle:
        all_prompts = json.load(handle)
    if only == "p0":
        all_prompts = [p for p in all_prompts if p["name"] == "p0"]
    out = Path(out_dir)

    print("loading model (lazy)...", flush=True)
    model, _ = load(model_dir, lazy=True)
    layers = model.model.layers
    layer_ids = {i: id(layer) for i, layer in enumerate(layers)}

    print("replacing n-gram tables with disk reads...", flush=True)
    tables = model.model.layers[1].ple.ple_embedding["ngram_embedding"]
    for h in range(NGRAM_HEADS):
        tables[h] = DiskNgramTable(h, headers, model_dir)
    mx.eval(model.parameters())
    print("weights evaluated.", flush=True)

    print("building prompt ids...", flush=True)
    tok_ref, chat_enc = reference_tokenizer()
    golden_prompts = build_ids(all_prompts, tok_ref, chat_enc)
    write_json(out / "prompts.json", golden_prompts)
    by_name = {p["name"]: p for p in golden_prompts}
    p0_ids = by_name["p0"]["ids"]
    T = min(INTERNAL_TOKENS, len(p0_ids))
    print(f"prompt lengths: {[(p['name'], len(p['ids'])) for p in golden_prompts]}", flush=True)

    # ---------------------------------------------------- run A: hidden states
    print("run A: hidden states...", flush=True)
    store_a = {}
    dl_a = {layer_ids[i]: {} for i in (0, 1, 3, 39)}
    emb_orig = model.model["embed_tokens"]
    mixer_orig = model.model["hyper_connection_mixer"]
    model.model["embed_tokens"] = CaptureCall(emb_orig, store_a, "embedding")
    model.model["hyper_connection_mixer"] = CaptureCall(mixer_orig, store_a, "mixer")
    RUN["active"] = {"cap_layer_id": None, "store": store_a, "dl_layers": dl_a}
    hidden_a = model.model(mx.array(p0_ids[:T])[None])
    mx.eval(hidden_a)
    RUN["active"] = None
    model.model["embed_tokens"] = emb_orig
    model.model["hyper_connection_mixer"] = mixer_orig

    base_h = {}
    hidden_p0 = {
        "embedding": enc(sq0(store_a["embedding_out"][0])),
        "mixer": enc(sq0(store_a["mixer_out"][0])),
    }
    for i in (0, 1, 3, 39):
        base_h[i] = dl_a[layer_ids[i]]["H_out"][0]
        hidden_p0[f"layer{i}"] = enc(sq0(base_h[i]))
    write_json(out / "hidden_p0.json", hidden_p0)

    # ------------------------------------------------ per-layer internals runs
    def internals_run(layer_idx, install):
        """Run the p0 prefix with capture wrappers on one layer; returns store."""
        store = {}
        dl = {layer_ids[layer_idx]: {}}
        undo = install(layers[layer_idx], store)
        RUN["active"] = {
            "cap_layer_id": layer_ids[layer_idx],
            "store": store,
            "dl_layers": dl,
        }
        hidden = model.model(mx.array(p0_ids[:T])[None])
        mx.eval(hidden)
        RUN["active"] = None
        for mod, key, orig in undo:
            mod[key] = orig
        h_out = dl[layer_ids[layer_idx]]["H_out"][0]
        if not mx.array_equal(h_out, base_h[layer_idx]):
            raise AssertionError(
                f"layer {layer_idx}: captured run diverges from the baseline"
            )
        return store, dl[layer_ids[layer_idx]]

    # --- layer 0 (Gated DeltaNet + MoE)
    def install_layer0(layer, store):
        undo = []
        for key, keys, prefix in (
            ("attn_hyper_connection", {"n", "d", "a", "g", "x", "inj"}, "gr_attn_"),
            ("mlp_hyper_connection", {"x", "inj"}, "gr_mlp_"),
        ):
            orig = layer[key]
            layer[key] = CaptureGR(orig, store, keys, prefix=prefix)
            undo.append((layer, key, orig))
        la = layer["linear_attn"]
        for key in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d", "out_proj"):
            orig = la[key]
            la[key] = CaptureCall(orig, store, "l0." + key)
            undo.append((la, key, orig))
        orig = la["norm"]
        la["norm"] = CaptureGatedNorm(orig, store, "l0.gated_norm")
        undo.append((la, "norm", orig))
        orig = layer["mlp"]
        layer["mlp"] = CaptureMoe(orig, store)
        undo.append((layer, "mlp", orig))
        return undo

    store0, dl0 = internals_run(0, install_layer0)
    conv_pre = store0["l0.conv1d_out"][0]
    conv_out = nn.silu(conv_pre)  # same dtype and op as the model
    b_mx = store0["l0.in_proj_b_out"][0]
    beta = nn.sigmoid(b_mx)  # same op as gated_delta_update
    dn = store0["dn_qk"][0]  # (q, k) after normalize_qk
    gdu = store0["gdu"][0]
    logits_r = as_f32(store0["moe_logits"])[0]
    order = mx.argpartition(-store0["moe_logits"], 7, axis=-1)[..., :8]
    w_r = mx.softmax(mx.take_along_axis(store0["moe_logits"], order, axis=-1), axis=-1)
    mx.eval(order, w_r)
    state = as_f32(gdu["state"])[0][:4].transpose(0, 2, 1)  # [head][i (Dk)][c (Dv)]
    injects = [sq0(x) for x in store0["injects"]]
    layer0 = {
        "H_in": enc(sq0(dl0["H_in"][0])),
        "gr_attn_n": enc(sq0(store0["gr_attn_n"])),
        "gr_attn_d": enc(sq0(store0["gr_attn_d"])),
        "gr_attn_x": enc(sq0(store0["gr_attn_x"])),
        "gr_attn_inj": enc(sq0(store0["gr_attn_inj"])),
        "qkv_raw": enc(sq0(store0["l0.in_proj_qkv_out"][0])),
        "z": enc(sq0(store0["l0.in_proj_z_out"][0])),
        "a": enc(sq0(store0["l0.in_proj_a_out"][0])),
        "b": enc(sq0(b_mx)),
        "conv_out": enc(sq0(conv_out)),
        "q": enc(sq0(dn[0])),
        "k": enc(sq0(dn[1])),
        "v": enc(sq0(gdu["v"])),
        "beta": enc(sq0(beta)),
        "g": enc(sq0(store0["dg"][0])),
        "core_out": enc(sq0(gdu["out"])),
        "gated_out": enc(sq0(store0["l0.gated_norm"][0])),
        "mixer_out": enc(sq0(store0["l0.out_proj_out"][0])),
        "H_mid": enc(injects[0]),
        "gr_mlp_x": enc(sq0(store0["gr_mlp_x"])),
        "gr_mlp_inj": enc(sq0(store0["gr_mlp_inj"])),
        "router_logits": enc(logits_r),
        "router_top_ids": as_f32(order)[0].astype(np.int64).tolist(),
        "router_top_weights": enc(w_r[0]),
        "routed_out": enc(sq0(store0["routed_out"])),
        "shared_out": enc(sq0(store0["shared_out"])),
        "moe_out": enc(sq0(store0["moe_out"])),
        "H_out": enc(sq0(dl0["H_out"][0])),
        "state_heads0to3": enc(state),
    }
    write_json(out / "layer0_internals.json", layer0)

    # --- layer 1 (PLE)
    recorder = []
    for h in range(NGRAM_HEADS):
        tables[h].recorder = recorder

    def install_layer1(layer, store):
        undo = []
        ple = layer["ple"]
        for key in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"):
            orig = ple[key]
            ple[key] = CaptureCall(orig, store, "l1." + key)
            undo.append((ple, key, orig))
        return undo

    store1, dl1 = internals_run(1, install_layer1)
    for h in range(NGRAM_HEADS):
        tables[h].recorder = None
    rec = sorted(recorder, key=lambda item: item[0])
    rows = np.stack([np.asarray(r[1]).reshape(-1) for r in rec], axis=-1)  # [T, 16]
    e = mx.concatenate([r[2] for r in rec], axis=-1)[0]  # [T, 2048]
    records_hex = []
    for t in range(T):
        row_hex = []
        for h in range(NGRAM_HEADS):
            tab = tables[h]
            row = int(rows[t, h])
            blob = (
                tab.mm["weight"][row].tobytes()
                + tab.mm["scales"][row].tobytes()
                + tab.mm["biases"][row].tobytes()
            )
            row_hex.append(blob.hex())
        records_hex.append(row_hex)

    key_mx = store1["l1.norm_key_out"][0]
    query_mx = store1["l1.norm_query_out"][0]
    value_mx = store1["l1.value_proj_out"][0]
    n_mx = store1["l1.norm_conv_out"][0]
    c_mx = store1["l1.conv1d_out"][0]
    ple_out = store1["ple_out"]
    # s and G follow the 3.5 formula with the model's own ops and dtypes.
    kx = key_mx.reshape(1, T, 4, 2048)
    qx = query_mx.reshape(1, T, 4, 2048)
    gate = (kx * qx).sum(axis=-1, keepdims=True) / math.sqrt(2048)
    s_signed = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    G = (mx.sigmoid(s_signed) * value_mx[..., None, :]).reshape(1, T, 8192)
    ple = layers[1]["ple"]
    if not mx.array_equal(ple["norm_conv"](G), n_mx):
        raise AssertionError("layer 1: recomputed G does not reproduce the captured N")
    h_in_mx = dl1["H_in"][0]
    layer1 = {
        "H_in": enc(sq0(h_in_mx)),
        "rows": rows.tolist(),
        "ngram_records_hex": records_hex,
        "e": enc(e),
        "k": enc(key_mx[0]),
        "v": enc(value_mx[0]),
        "q": enc(query_mx[0]),
        "s": enc(as_f32(s_signed)[0, :, :, 0]),
        "G": enc(G[0]),
        "N": enc(n_mx[0]),
        "C": enc(c_mx[0]),
        "ple_out": enc(ple_out[0]),
        "H_after_ple": enc((h_in_mx + ple_out)[0]),
    }
    write_json(out / "layer1_ple.json", layer1)

    # --- layer 3 (attention + QSA)
    def install_layer3(layer, store):
        undo = []
        attn = layer["self_attn"]
        for key in ("q_proj", "k_proj", "v_proj"):
            orig = attn[key]
            attn[key] = CaptureCall(orig, store, "l3." + key)
            undo.append((attn, key, orig))
        orig = attn["o_proj"]
        attn["o_proj"] = CaptureCall(orig, store, "l3.o_proj", record_in=True)
        undo.append((attn, "o_proj", orig))
        for key in ("q_norm", "k_norm"):
            orig = attn[key]
            attn[key] = CaptureCall(orig, store, "l3." + key)
            undo.append((attn, key, orig))
        orig = attn["rope"]
        attn["rope"] = CaptureRope(orig, store, "l3.rope")
        undo.append((attn, "rope", orig))
        idx = attn["indexer"]
        for key in ("index_qk_proj", "q_layernorm", "k_layernorm"):
            orig = idx[key]
            idx[key] = CaptureCall(orig, store, "l3.idx." + key)
            undo.append((idx, key, orig))
        orig = idx["rope"]
        idx["rope"] = CaptureRope(orig, store, "l3.idx.rope")
        undo.append((idx, "rope", orig))
        orig = layer["attn_hyper_connection"]
        layer["attn_hyper_connection"] = CaptureGR(orig, store, {"x"}, prefix="gr_")
        undo.append((layer, "attn_hyper_connection", orig))
        return undo

    store3, dl3 = internals_run(3, install_layer3)
    u_q = as_f32(store3["l3.q_proj_out"][0])[0].reshape(T, 16, 512)
    gate3 = u_q[..., 256:]
    q3 = sq0(store3["l3.q_norm_out"][0]).reshape(T, 16, 256)
    k3 = sq0(store3["l3.k_norm_out"][0]).reshape(T, 2, 256)
    v3 = sq0(store3["l3.v_proj_out"][0]).reshape(T, 2, 256)
    rope_calls = store3["l3.rope"]
    q_rope = as_f32(rope_calls[0]).transpose(0, 2, 1, 3)[0].reshape(T, 16, 256)
    k_rope = as_f32(rope_calls[1]).transpose(0, 2, 1, 3)[0].reshape(T, 2, 256)
    u_idx_mx = store3["l3.idx.index_qk_proj_out"][0]
    u_idx = as_f32(u_idx_mx)[0]
    idx_kraw = u_idx[..., 512:]
    # For a prompt this short the indexer returns None before the RoPE step,
    # so idx_q follows the 3.5 formula with the real modules (cache=None path).
    q_idx = u_idx_mx[..., :512].reshape(1, T, 4, 128)
    idx_mod_q = layers[3]["self_attn"]["indexer"]
    qn_idx = idx_mod_q.q_layernorm(q_idx).transpose(0, 2, 1, 3)
    idx_q = as_f32(idx_mod_q.rope(qn_idx, offset=0)).transpose(0, 2, 1, 3)[0].reshape(T, 4, 128)
    # Block keys for the complete blocks: the cache=None path of QSAIndexer,
    # computed with the real modules (not exercised for a short prompt).
    nb3 = T // 4
    raw_k_mx = mx.array(idx_kraw)[None]
    blocks3 = raw_k_mx[:, : nb3 * 4].reshape(1, nb3, 4, 128)
    bk3 = blocks3.astype(mx.float32).mean(axis=2).astype(raw_k_mx.dtype)
    idx_mod = layers[3]["self_attn"]["indexer"]
    bk3 = idx_mod.block_rope(idx_mod.k_layernorm(bk3))
    mx.eval(bk3)
    attn_out = as_f32(store3["sdpa"][0]).transpose(0, 2, 1, 3)[0].reshape(T, 16, 256)
    layer3 = {
        "gr_attn_x": enc(sq0(store3["gr_x"])),
        "q": enc(q3),
        "gate": enc(gate3),
        "k": enc(k3),
        "v": enc(v3),
        "q_rope": enc(q_rope),
        "k_rope": enc(k_rope),
        "idx_q": enc(idx_q),
        "idx_kraw": enc(idx_kraw),
        "idx_block_keys": enc(bk3[0]),
        "attn_out": enc(attn_out),
        "gated": enc(sq0(store3["l3.o_proj_in"][0])),
        "mixer_out": enc(sq0(store3["l3.o_proj_out"][0])),
        "H_out": enc(sq0(dl3["H_out"][0])),
    }
    write_json(out / "layer3_internals.json", layer3)

    # ------------------------------------------------------------- logits, p6
    logits_topk = {}
    logits_last = {}

    if only == "all":
        p6 = by_name["p6"]
        ids6 = p6["ids"]
        T6 = len(ids6)
        positions6 = [
            2048 + 64 * k for k in range(1, (T6 - 2048) // 64 + 1) if 2048 + 64 * k < T6
        ]
        qsa_positions = [p for p in QSA_POSITIONS if p < T6] + [T6 - 1]
        print(f"p6: {T6} tokens; logits at {len(positions6)} positions", flush=True)

        store6 = {}
        dl6 = {layer_ids[i]: {} for i in QSA_LAYERS}
        qsa6 = {id(layers[i]["self_attn"]["indexer"]): {} for i in QSA_LAYERS}
        gr_stores = {}
        undo6 = []
        for i in QSA_LAYERS:
            layer = layers[i]
            orig = layer["attn_hyper_connection"]
            gr_stores[i] = {}
            layer["attn_hyper_connection"] = CaptureGR(orig, gr_stores[i], {"x"})
            undo6.append((layer, "attn_hyper_connection", orig))
        RUN["active"] = {"cap_layer_id": None, "store": store6, "dl_layers": dl6, "qsa": qsa6}
        hidden6 = model.model(mx.array(ids6)[None])
        mx.eval(hidden6)
        RUN["active"] = None
        for mod, key, orig in undo6:
            mod[key] = orig

        sel_positions = sorted(set(positions6 + [T6 - 1]))
        ids_at = {p: i for i, p in enumerate(sel_positions)}
        logits_sel = model.lm_head(mx.take(hidden6, mx.array(sel_positions), axis=1))
        mx.eval(logits_sel)
        rows = mx.stack([logits_sel[0, ids_at[p]] for p in positions6])[None]
        top_ids6, top_logits6 = top20(rows)
        logits_topk["p6"] = {
            "positions": positions6,
            "top_ids": top_ids6,
            "top_logits": enc(top_logits6),
        }
        logits_last["p6"] = enc(logits_sel[0, ids_at[T6 - 1]].astype(mx.float32), f16=True)

        # QSA golden for layers 3 and 39.
        qsa_golden = {"positions": qsa_positions}
        for i in QSA_LAYERS:
            indexer = layers[i]["self_attn"]["indexer"]
            x6 = gr_stores[i]["x"]
            top_ids_r, top_scores_r, _nb = recompute_qsa(indexer, x6)
            tok_sel, valid_sel = qsa6[id(layers[i]["self_attn"]["indexer"])]["selection"]
            tok_np, valid_np = as_f32(tok_sel).astype(np.int64), np.asarray(valid_sel)
            entries = []
            for p in qsa_positions:
                code_blocks = sorted(
                    {int(pos) // 4 for pos in tok_np[0, p][valid_np[0, p]][:2048]}
                )
                recomputed = sorted(int(b) for b in top_ids_r[0][p][:512])
                if code_blocks != recomputed:
                    raise AssertionError(f"QSA layer {i} position {p}: block sets differ")
                order = np.argsort(top_ids_r[0][p], kind="stable")
                entries.append((top_ids_r[0][p][order], top_scores_r[0][p][order]))
            blocks = np.stack([entry[0] for entry in entries]).astype(np.int64)
            scores_sel = np.stack([entry[1] for entry in entries]).astype(np.float32)
            qsa_golden[f"layer{i}"] = {
                "blocks": blocks.tolist(),
                "scores_sel": enc(scores_sel),
                "score_512th": enc(scores_sel[:, -1]),
                "H_out": enc(sq0(dl6[layer_ids[i]]["H_out"][0])[qsa_positions]),
            }
        write_json(out / "qsa_p6.json", qsa_golden)

    # ------------------------------------------------- logits for the short prompts
    for p in golden_prompts:
        if p["name"] == "p6":
            continue
        logits = model(mx.array(p["ids"])[None])
        mx.eval(logits)
        top_ids_p, top_logits_p = top20(logits)
        logits_topk[p["name"]] = {
            "positions": list(range(len(p["ids"]))),
            "top_ids": top_ids_p,
            "top_logits": enc(top_logits_p),
        }
        if p["name"] in ("p0", "p1"):
            logits_last[p["name"]] = enc(logits[0, -1].astype(mx.float32), f16=True)
    write_json(out / "logits_topk.json", logits_topk)
    write_json(out / "logits_last.json", logits_last)

    # ------------------------------------------------------------------ greedy
    greedy = {}
    for p in golden_prompts:
        if p["name"] == "p6":
            continue
        print(f"greedy {p['name']}...", flush=True)
        greedy[p["name"]] = greedy_generate(model, p["ids"])
    write_json(out / "greedy.json", greedy)

    # -------------------------------------------------------------------- RoPE
    rope_module = layers[3]["self_attn"]["rope"]
    rng = np.random.default_rng(0)
    rope_input = rng.standard_normal((len(ROPE_POSITIONS), 256)).astype(np.float32)
    mlx_rows = []
    for i, p in enumerate(ROPE_POSITIONS):
        out_row = rope_module(mx.array(rope_input[i])[None, None, None, :], offset=p)
        mx.eval(out_row)
        mlx_rows.append(as_f32(out_row)[0, 0, 0])
    mlx_out = np.stack(mlx_rows)
    # float64 reference (3.5): FP32 inv_freq as Hugging Face, FP32 angle.
    exponents = np.arange(0, 64, 2, dtype=np.float32) / np.float32(64.0)
    inv_freq = (np.float32(1.0) / (np.float32(1e7) ** exponents)).astype(np.float32)
    f64_rows = []
    for i, p in enumerate(ROPE_POSITIONS):
        x = rope_input[i].astype(np.float64)
        angle = (np.float32(p) * inv_freq).astype(np.float64)
        cos, sin = np.cos(angle), np.sin(angle)
        out_row = x.copy()
        for j in range(32):
            xi, xj = x[j], x[j + 32]
            out_row[j] = xi * cos[j] - xj * sin[j]
            out_row[j + 32] = xi * sin[j] + xj * cos[j]
        f64_rows.append(out_row)
    f64_out = np.stack(f64_rows)
    write_json(
        out / "rope.json",
        {
            "positions": ROPE_POSITIONS,
            "seed": 0,
            "inv_freq": inv_freq.tolist(),
            "input": enc(rope_input),
            "mlx": enc(mlx_out),
            "float64": enc64(f64_out),
        },
    )
    print(f"rope.json written; max |mlx - float64| = {float(np.max(np.abs(mlx_out - f64_out))):.3e}", flush=True)

    sizes = {f.name: f.stat().st_size for f in sorted(out.iterdir()) if f.is_file()}
    print("files:", json.dumps(sizes, indent=1), flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    main()