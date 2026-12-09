# usage: python3 -I facts.py <facts_dir>
# Verifica i fatti del piano (3.2, 3.3, 3.4) su config.json e headers.json
# scaricati da mlx-community/Qwen4-35B-A3B-4bit-text.
import json, os, sys

FAILURES = []

def check(fatto, atteso, osservato):
    ok = osservato == atteso
    if not ok:
        FAILURES.append(fatto)
    print(("PASS " if ok else "FAIL ") + f"{fatto}: atteso={atteso!r} osservato={osservato!r}")

def main(facts_dir):
    with open(os.path.join(facts_dir, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(facts_dir, "generation_config.json")) as f:
        generation = json.load(f)
    with open(os.path.join(facts_dir, "headers.json")) as f:
        headers = json.load(f)
    t = config["text_config"]

    # ---- 3.2 Architettura (da config.json) ----
    check("architectures", ["Qwen4MoeForConditionalGeneration"], config["architectures"])
    check("model_type", "qwen4_moe", config["model_type"])
    check("text model_type", "qwen4_moe_text", t["model_type"])
    check("num_hidden_layers", 40, t["num_hidden_layers"])
    check("full_attention_interval", 4, t["full_attention_interval"])
    attention_layers = [i for i, kind in enumerate(t["layer_types"]) if kind == "full_attention"]
    check("attention layers", [3, 7, 11, 15, 19, 23, 27, 31, 35, 39], attention_layers)
    check("linear layers", 30, 40 - len(attention_layers))
    check("hidden_size", 2048, t["hidden_size"])
    check("hc_count", 4, t["hc_count"])
    check("hc_lowrank", 256, t["hc_lowrank"])
    check("linear_key_head_dim", 128, t["linear_key_head_dim"])
    check("linear_num_key_heads", 16, t["linear_num_key_heads"])
    check("linear_num_value_heads", 32, t["linear_num_value_heads"])
    check("linear_value_head_dim", 128, t["linear_value_head_dim"])
    check("linear_conv_kernel_dim", 4, t["linear_conv_kernel_dim"])
    check("mamba_ssm_dtype", "float32", t["mamba_ssm_dtype"])
    check("output_gate_type", "sigmoid", t["output_gate_type"])
    check("num_attention_heads", 16, t["num_attention_heads"])
    check("num_key_value_heads", 2, t["num_key_value_heads"])
    check("head_dim", 256, t["head_dim"])
    check("indexer_n_heads", 4, t["indexer_n_heads"])
    check("indexer_kv_heads", 1, t["indexer_kv_heads"])
    check("indexer_head_dim", 128, t["indexer_head_dim"])
    check("indexer_budget", 2048, t["indexer_budget"])
    check("indexer_compress_ratio", 4, t["indexer_compress_ratio"])
    rope = t["rope_parameters"]
    check("rope_theta", 10000000, rope["rope_theta"])
    check("partial_rotary_factor", 0.25, rope["partial_rotary_factor"])
    check("mrope_section", [11, 11, 10], rope["mrope_section"])
    check("mrope_interleaved", True, rope["mrope_interleaved"])
    check("num_experts", 256, t["num_experts"])
    check("num_experts_per_tok", 8, t["num_experts_per_tok"])
    check("moe_intermediate_size", 512, t["moe_intermediate_size"])
    check("hidden_act", "silu", t["hidden_act"])
    check("shared_expert_intermediate_size", 512, t["shared_expert_intermediate_size"])
    check("ngram_size", 3, t["ngram_size"])
    check("heads_per_ngram", 8, t["heads_per_ngram"])
    check("ngram_vocab_size_base", 10000000, t["ngram_vocab_size_base"])
    check("ple_embed_dim", 2048, t["ple_embed_dim"])
    check("ple_layer_ids", [2], t["ple_layer_ids"])
    check("ple_conv_kernel_size", 4, t["ple_conv_kernel_size"])
    check("vocab_size", 248320, t["vocab_size"])
    check("tie_word_embeddings", False, t["tie_word_embeddings"])
    check("rms_norm_eps", 1e-06, t["rms_norm_eps"])
    check("max_position_embeddings", 1048576, t["max_position_embeddings"])
    check("text eos_token_id", 248044, t["eos_token_id"])
    check("generation stop", [248046, 248044], generation["eos_token_id"])
    check("generation pad", 248044, generation["pad_token_id"])
    check("quantization", {"bits": 4, "group_size": 64, "mode": "affine"}, config["quantization"])
    check("generation sampling", {"temperature": 1.0, "top_k": 20, "top_p": 0.95},
          {k: generation[k] for k in ("temperature", "top_k", "top_p")})

    # ---- 3.3 Nomi dei tensori ----
    check("tensor count", 2271, len(headers))
    bad_prefix = [k for k in headers if not (k.startswith("model.") or k.startswith("lm_head."))]
    check("prefixi model./lm_head.", [], bad_prefix)
    check("tensori mtp.*", [], [k for k in headers if k.startswith("mtp")])
    check("torre visiva", [], [k for k in headers if "visual" in k or "vision" in k])

    def quant(out, inc):
        return {
            "weight": ("U32", [out, inc // 8]),
            "scales": ("BF16", [out, inc // 64]),
            "biases": ("BF16", [out, inc // 64]),
        }

    def quant3(out, mid, inc):
        return {
            "weight": ("U32", [out, mid, inc // 8]),
            "scales": ("BF16", [out, mid, inc // 64]),
            "biases": ("BF16", [out, mid, inc // 64]),
        }

    def expect_quantized(prefix, out, inc):
        for suffix, (dtype, shape) in quant(out, inc).items():
            key = f"{prefix}.{suffix}"
            found = headers.get(key)
            check(key, (dtype, shape), (found["dtype"], found["shape"]) if found else None)

    # Embedding e lm_head non legati
    expect_quantized("model.embed_tokens", 248320, 2048)
    expect_quantized("lm_head", 248320, 2048)
    # Hyper-connection del mixer
    check("model.hyper_connection_mixer.hc_norm.weight", ("BF16", [8192]),
          (headers["model.hyper_connection_mixer.hc_norm.weight"]["dtype"],
           headers["model.hyper_connection_mixer.hc_norm.weight"]["shape"]))
    expect_quantized("model.hyper_connection_mixer.input_mix_weight_down", 256, 8192)
    expect_quantized("model.hyper_connection_mixer.input_mix_weight_up", 8192, 256)

    linear_layers = [i for i in range(40) if i not in attention_layers]
    for n in range(40):
        for x in ("attn", "mlp"):
            base = f"model.layers.{n}.{x}_hyper_connection"
            check(f"{base}.hc_norm.weight", ("BF16", [8192]),
                  (headers[base + ".hc_norm.weight"]["dtype"],
                   headers[base + ".hc_norm.weight"]["shape"]))
            expect_quantized(base + ".input_mix_weight_down", 260, 8192)
            expect_quantized(base + ".input_mix_weight_up", 8192, 256)
        # MoE, tutti i layer
        check(f"model.layers.{n}.mlp.gate.weight", ("BF16", [256, 2048]),
              (headers[f"model.layers.{n}.mlp.gate.weight"]["dtype"],
               headers[f"model.layers.{n}.mlp.gate.weight"]["shape"]))
        for proj in ("gate_proj", "up_proj"):
            p = f"model.layers.{n}.mlp.switch_mlp.{proj}"
            for suffix, (dtype, shape) in quant3(256, 512, 2048).items():
                key = f"{p}.{suffix}"
                found = headers.get(key)
                check(key, (dtype, shape), (found["dtype"], found["shape"]) if found else None)
        p = f"model.layers.{n}.mlp.switch_mlp.down_proj"
        for suffix, (dtype, shape) in quant3(256, 2048, 512).items():
            key = f"{p}.{suffix}"
            found = headers.get(key)
            check(key, (dtype, shape), (found["dtype"], found["shape"]) if found else None)
        for proj in ("gate_proj", "up_proj"):
            p = f"model.layers.{n}.mlp.shared_expert.{proj}"
            for suffix, (dtype, shape) in quant(512, 2048).items():
                key = f"{p}.{suffix}"
                found = headers.get(key)
                check(key, (dtype, shape), (found["dtype"], found["shape"]) if found else None)
        p = f"model.layers.{n}.mlp.shared_expert.down_proj"
        for suffix, (dtype, shape) in quant(2048, 512).items():
            key = f"{p}.{suffix}"
            found = headers.get(key)
            check(key, (dtype, shape), (found["dtype"], found["shape"]) if found else None)
        expect_quantized(f"model.layers.{n}.mlp.shared_expert_gate", 1, 2048)

    for n in linear_layers:
        la = f"model.layers.{n}.linear_attn"
        expect_quantized(la + ".in_proj_qkv", 8192, 2048)
        expect_quantized(la + ".in_proj_z", 4096, 2048)
        expect_quantized(la + ".in_proj_a", 32, 2048)
        expect_quantized(la + ".in_proj_b", 32, 2048)
        expect_quantized(la + ".out_proj", 2048, 4096)
        check(la + ".conv1d.weight", ("BF16", [8192, 4, 1]),
              (headers[la + ".conv1d.weight"]["dtype"], headers[la + ".conv1d.weight"]["shape"]))
        for name in ("A_log", "dt_bias"):
            check(f"{la}.{name}", ("BF16", [32]),
                  (headers[f"{la}.{name}"]["dtype"], headers[f"{la}.{name}"]["shape"]))
        check(la + ".norm.weight", ("BF16", [128]),
              (headers[la + ".norm.weight"]["dtype"], headers[la + ".norm.weight"]["shape"]))

    for n in attention_layers:
        sa = f"model.layers.{n}.self_attn"
        expect_quantized(sa + ".q_proj", 8192, 2048)
        expect_quantized(sa + ".k_proj", 512, 2048)
        expect_quantized(sa + ".v_proj", 512, 2048)
        expect_quantized(sa + ".o_proj", 2048, 4096)
        for name in ("q_norm", "k_norm"):
            check(f"{sa}.{name}.weight", ("BF16", [256]),
                  (headers[f"{sa}.{name}.weight"]["dtype"], headers[f"{sa}.{name}.weight"]["shape"]))
        expect_quantized(sa + ".indexer.index_qk_proj", 640, 2048)
        for name in ("q_layernorm", "k_layernorm"):
            check(f"{sa}.indexer.{name}.weight", ("BF16", [128]),
                  (headers[f"{sa}.indexer.{name}.weight"]["dtype"],
                   headers[f"{sa}.indexer.{name}.weight"]["shape"]))

    # PLE solo layer 1
    ple = "model.layers.1.ple"
    ngram_heads = sorted(k for k in headers if k.startswith(ple + ".ple_embedding.ngram_embedding."))
    check("teste n-gram", 16 * 3, len(ngram_heads))

    # ---- 3.4 Dimensioni e memoria ----
    layer0_expert_bytes = 0
    for suffix in (".switch_mlp.gate_proj", ".switch_mlp.up_proj", ".switch_mlp.down_proj"):
        for part in ("weight", "scales", "biases"):
            layer0_expert_bytes += headers["model.layers.0.mlp" + suffix + "." + part]["bytes"]
    # I 256 expert sono impilati in un tensore 3D per proiezione: byte per
    # expert = byte di un layer / 256.
    check("byte per expert", 1769472, layer0_expert_bytes // 256)
    check("expert totali", 256 * 40 * 1769472,
          sum(v["bytes"] for k, v in headers.items() if ".switch_mlp." in k))

    ngram_rows = 0
    ngram_bytes = 0
    for h in range(16):
        w = headers[f"{ple}.ple_embedding.ngram_embedding.{h}.weight"]
        rows, heads = w["shape"]
        check(f"ngram testa {h} teste", 16, heads)
        ngram_rows += rows
        for part in ("weight", "scales", "biases"):
            ngram_bytes += headers[f"{ple}.ple_embedding.ngram_embedding.{h}.{part}"]["bytes"]
    print("INFO righe n-gram totali:", ngram_rows, "(attese 160003086)")
    check("ngram byte (record 72 B)", ngram_rows * 72, ngram_bytes)

    def category_sum(predicate):
        return sum(v["bytes"] for k, v in headers.items() if predicate(k))

    def is_expert(k):
        return ".switch_mlp." in k

    def is_ngram(k):
        return ".ngram_embedding." in k

    resident = category_sum(lambda k: not is_expert(k) and not is_ngram(k))
    check("pesi residenti totali", 1621875968, resident)
    check("residenti: DeltaNet", 570420480,
          category_sum(lambda k: ".linear_attn." in k))
    check("residenti: embedding", 286064640, category_sum(lambda k: k.startswith("model.embed_tokens.")))
    check("residenti: lm_head", 286064640, category_sum(lambda k: k.startswith("lm_head.")))
    check("residenti: hyper-connection", 193904640,
          category_sum(lambda k: "hyper_connection" in k))
    check("residenti: attention", 153364480,
          category_sum(lambda k: ".self_attn." in k and ".indexer." not in k))
    check("residenti: shared expert e gate", 70824960,
          category_sum(lambda k: ".shared_expert" in k))
    check("residenti: router", 41943040,
          category_sum(lambda k: ".mlp.gate." in k))
    check("residenti: proiezioni PLE e norme", 11911168,
          category_sum(lambda k: k.startswith(ple + ".") and not is_ngram(k)))
    check("residenti: indexer", 7377920, category_sum(lambda k: ".indexer." in k))

    total = category_sum(lambda k: True)
    print("INFO byte totali tensori:", total, "(attesi 31261491440)")
    check("byte totali tensori", 31261491440, total)
    shard_bytes = category_sum(lambda k: headers[k]["shard"] == "model-00007-of-00007.safetensors")
    print("INFO byte shard 7:", shard_bytes)

    # Quantizzati vs BF16
    bf16 = sorted(k for k, v in headers.items() if v["dtype"] == "BF16")
    u32 = sorted(k for k, v in headers.items() if v["dtype"] == "U32")
    other = sorted(k for k, v in headers.items() if v["dtype"] not in ("BF16", "U32"))
    check("dtype inattesi", [], other)
    norms = [k for k in bf16 if k.endswith("norm.weight") or k.endswith("layernorm.weight")]
    print("INFO tensori BF16:", len(bf16), "di cui norme:", len(norms),
          "; U32 (quantizzati):", len(u32))
    gate_quant = "model.layers.0.mlp.shared_expert_gate.weight"
    check("shared_expert_gate quantizzato", "U32", headers[gate_quant]["dtype"])

    print()
    if FAILURES:
        print("FALLITI:", len(FAILURES))
        for f in FAILURES:
            print(" -", f)
        return 1
    print("Tutti i fatti coincidono.")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))