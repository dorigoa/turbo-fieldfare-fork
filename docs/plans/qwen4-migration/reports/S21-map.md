# Mappa S21 — runner decode token per token

Firme senza argomenti di default (`xOffset: Int = 0` ecc.): buffer = `MTLBuffer` + offset in byte. T = token (1 = decode). FP16 salvo dove indicato. GEMV4 = `DequantInt4GEMV.encode`.

## Protocolli e costruzione runner

- `LogitProducer` (`Runtime/Generation/LogitProducer.swift:7`): `reset()`; `produce(token: Int32, position: Int, into logits: MTLBuffer) async throws` (logit FP16 [248320] nel buffer del chiamante). `ContinuableLogitProducer` :14: `continuationPosition: Int`; `prepareForContinuation(expectedPosition: Int) throws`. `ContextWindowReporting` :19 (internal): `maxContext: Int`.
- Modello Qwen3.6: `Runtime/Inference/Qwen/QwenHybridForwardRunner.swift:27-29` (conformità, `@unchecked Sendable`); `init(model: Model, context: MetalContext, maxContext: Int) throws` :199; `produce` :318 (guard: `position` ≥ 0, < maxContext, == `cache.position`; `logits.length >= vocab·2`); `reset` :304; `makeCommandBuffer` :963. Factory: `LanguageModelRunnerFactory.swift:36`.

## Wrapper Qwen4 (`Kernels/Qwen4/`, tutti `init(context: MetalContext) throws`)

- `Qwen4HyperConnection` :23 — `encodeTile` :48: e [T][2048] → H [T][8192] FP32 replicato. `encodeNorm` :70: H FP32 + peso BF16 [8192] → n [T][8192] FP16 (RMSNormG). `encodeAct` :98: d [T][260] → a [T][256] + inj [T][4] FP32 (`mixer: true` = solo a, costante 250). `encodeMix` :130: g grezzo [T][8192] + n → x [T][2048]. `encodeInject` :154: H += inj ⊙ y in place (y [T][2048]).
- `Qwen4Norms` :15 — `encodeGatedPerHead` :26: o, z, peso BF16 plain, out; [rows][numHeads·headDim] FP16; sigmoide.
- `Qwen4Router` :17 — `encodeGemvBf16F32` :34: w BF16 [m][n] · x [T][n] → y FP32 [T][m]. `encodeTopK` :66: logit FP32 [rows][256] → indici UInt32 + pesi Float (prob. discendente, pari per idx crescente); experts 256, topK 8.
- `Qwen4Rope` :18 (`pairs = 32`) — `encodePrecise` :35: x FP16 [rows][numHeads·headDim] in place (prime 64 dim), positions UInt32, invFreq FP32 [32]. Tabella invFreq: `1/powf(1e7, Float(2i)/64)`; il riferimento `Qwen4RopeRef.invFreq()` è in TurboFieldfareValidation (non usabile dal runtime): costruire la tabella uguale nel runner.
- `Qwen4PLE` :25 — `encodeRmsnormF16` :42: x FP16 → RMSNormG FP16 (`sliceDim: 2048`, `hcCount: 4`). `encodeQueryNorm` :74: alias di `hyper.encodeNorm` (H FP32 → FP16). `encodeGate` :95: k, q [T][8192], v [T][2048] → s FP32 [T][4] + G [T][8192]. `encodeConvAdd` :132: N, G [T][8192] FP16, w BF16 [8192·4] channel-major, H FP32 in place += G + silu(C), C FP32 out, state FP32 [9·8192] in place.
- `Qwen4Indexer` :23 (heads 4, headDim 128, ratio 4, topK 512, `candidateStride` 512 :95) — `encodePrepare` :60: u [T][640] → qIdx FP32 [T][4][128] + queue FP32 [4][128] in place + blockKeys FP16 [maxBlocks][128] (indice assoluto n); q/kWeight FP32 [128]. `encodeSelect` :113: → candScore/candId/candCount (`queries`, `numSlices`, `blocksPerSlice`). `encodeMerge` :152: → blockIds Int32 [T][512] + dense UInt32 [T].
- `Qwen4Attention` :25 (16 q head, 2 KV, headDim 256, scale 1/16, maxPositions 2051) — `encodeSparseAttention` :103: q [T][16][256], kvK/kvV slice di cache per layer ([position][2][256] FP16, `posStride`/`headStride`), positions, dense, blockIds → out come q; decode `queryTokens: 1` con split su `positionBudget`.

## Riutilizzo Qwen3.6 (`Kernels/Qwen/`, `Kernels/Quant/`)

- `QwenNorms` :20 — `WeightMode` :23 `.plain` = x̂·w (Qwen4 `normWeightsShifted: true`, come 3.6). `encodeRow` :48 (`d` UInt32, `rows`); `encodePerHead` :74 (`headDim`, `numHeads`); `encodeL2PerHead` :135 (norm q/k per testa, `xRowStride` opzionale).
- `QwenDeltaNetPrep` :20 — `encodeConvSilu` :38: qkv [T][8192], convWeight, stateIn/stateOut FP32, y, `channels: 8192`. `encodeGates` :70: a, b [T][32], aLog, dtBias → betaOut, decayOut, `heads: 32`. `encodeScale` :104: x·scale, n.
- `QwenDeltaNetScan` :22 — `encodeScan` :45: q, k, v, beta, decay, state in place, o (`valueHeads: 32, keyHeads: 16, keyDim: 128, valueDim: 128, vRowStride`); `encodeAdd` :96.
- `QwenAttention` :33 — `encodeSplitQG` :112: qg [rows][heads·2·headDim] → q, gate. `encodeKVWrite` :180: k, v → kvK/kvV (`kvStart`, `posStride`, `headStride`). `encodeGate` :367: attn·sigmoid(gate), elementwise `count`.
- `QwenMoE` :26 — `expertOffsets(hidden:inter:)` :66; `expertBlobBytes` :88 (1769472 per 2048/512); `makeBlobsArgumentBuffer(blobs:slots:)` :97; `encodeGateUpSilu` :114 (x → acts [slots·inter]); `encodeDown` :148 (routedOut [slots·hidden], non pesato); `encodeResidual` :183: y = residual + Σ_k routingW[k]·routedOut[k] + sg·sharedOut (`qwen_moe.metal:166`) — Qwen4 non ha residual: passare un buffer zero; `encodePrefill` :218 (multitoken).
- `QwenRouter.encodeSigmoid` :67 (FP16 elementwise; gate condiviso `count: 1`). `QwenRouter.encodeTopK` :38 legge FP16: NON usare per Qwen4 (logit FP32 → `Qwen4Router.encodeTopK`).
- `DequantInt4GEMV` (`Kernels/Quant/DequantInt4GEMV.swift:5`) — `encode` :44: weights/scales/biases (stesso buffer + offset), x [n], y [m], `m`/`n` UInt32; precondizioni `n % 64 == 0`, `weightsOffset % 2 == 0`. `realDecodeShapes` :13-19 sono solo Qwen3.6: le forme Qwen4 passano dal pipeline generico (valido comunque). `EmbedLookupInt4` :12 — `encode` :22: `tokenId`, `d`, `outScale: 1.0` (riga grezza, 3.5).

## Model, cache, n-gram

- `Runtime/Inference/Qwen4/Model+Qwen4.swift` — accessor → `TensorView` (buffer, offset, scaleOffset, biasOffset, shape, dtype; `Infrastructure/ModelIO/ModelTypes.swift:258`): `qwen4BlockConfig` :18; `qwen4Embedding` :27; `qwen4LMHead` :30; `qwen4MixerHCNorm` :35; `qwen4MixerInputMixDown/Up` :38/:41; `qwen4AttnHCNorm` :47; `qwen4MLPHCNorm` :50; `qwen4AttnInputMixDown/Up` :53/:56; `qwen4MLPInputMixDown/Up` :59/:62; `qwen4InProjQKV/Z/A/B` :68/:71/:74/:77; `qwen4LinearConv1D` :80; `qwen4ALog` :83; `qwen4DtBias` :86; `qwen4DeltaNetNorm` :89; `qwen4OutProj` :92; `qwen4QProj` :98; `qwen4KProj` :101; `qwen4VProj` :104; `qwen4OProj` :107; `qwen4QNorm` :110; `qwen4KNorm` :113; `qwen4IndexerIndexQKProj` :117; `qwen4IndexerQLayerNorm` :120; `qwen4IndexerKLayerNorm` :123; `qwen4Router(layer:)` :131; `qwen4SharedExpertGate` :134; `qwen4SharedExpertUp` :137; `qwen4SharedExpertDown` :140; `qwen4SharedExpertGateScalar` :145; `qwen4PLEKeyProj` :151; `qwen4PLEValueProj` :154; `qwen4PLENormKey/Query/Conv` :157/:160/:163; `qwen4PLEConv1D` :166; `openQwen4NgramStore()` :176.
- `Qwen4Cache` (`Runtime/KVCache/Qwen4/Qwen4Cache.swift`) — `init(device:config:qwen4:maxContext:)` :254; `position` :119, `statePosition`; `kBuffers`/`vBuffers` :103/:105 ([position][2][256] FP16 per slot attention); `blockKeyBuffers` :107 ([block][128] FP16); `deltaStateBuffer` :109; `convStateBuffer` :111; `pleConvStateBuffer` :113 (FP32 [9][8192]); `rawKeyQueueBuffer` :116 (FP32 [4][128] per slot); `ngramRows(for:)` :137 (sola lettura); `advanceNgramHistory(with:)` :143; `advance(by:)` :510; `reset()` :545; `truncate(to:)` :525; `kvByteOffset(layer:position:)` :473; `blockKeyByteOffset` :481; `deltaStateByteOffset` :488; `convStateByteOffset` :494; `rawKeyQueueByteOffset` :500; `attentionLayers/linearLayers/attentionSlot/linearSlot` :49-:55.
- `Qwen4NgramStore` (`Infrastructure/Streaming/Qwen4/Qwen4NgramStore.swift`) — `init(ngramDirectory:config:)` :154; `fetch(rows: [[UInt64]], into:)` :276 (T token × 16 teste → e FP16 [T][2048]; pread paralleli, dequant, `ioCounters` :235); `readRecord(head:row:)` :253.

## Expert instradati e commit (QwenHybridForwardRunner)

- `runMoELayer` :789: router GEMV → `encodeTopK` → **`commit()` :831 + `await completed`**; ids UInt32 [8] letti da `contents()`; poi `model.fetchRoutedExperts(layer:experts:)` (`ModelExpertIO.swift:159`, async, streamer pread) → [TensorView] blob.
- Nuovo command buffer dopo la readback (:863). Expert condiviso: un blob per layer staged all'init (:279-281, ~71 MB residenti), passata a `slots: 1` sugli stessi due kernel (:883-900). Finale: GEMV lm_head (`m: vocab, n: hidden`) → commit + completed + `cache.advance(by: 1)` (:383-393). Tap debug 3.6: `debugHiddenTap`/`debugStopAfterLayer` :159/:169, `recordHiddenTap` :980, `finishHiddenTapRow` :1013 — modello per i tap Qwen4 (solo test).

## Ordine delle operazioni per layer (3.5) con wrapper e forme

- **Embedding**: GEMV4 embed (`outScale: 1`) → e; `encodeTile` → H.
- **GR** (attn/mlp/mixer): `encodeNorm(H, hc_norm)` → n; GEMV4 (m: 260, n: 8192) W_down·n → d; `encodeAct(mixer: false)` → a, inj; GEMV4 (m: 8192, n: 256) W_up·a → g; `encodeMix(g, n)` → x; dopo y: `encodeInject(H, inj, y)`. Mixer: W_down m: 256, `encodeAct(mixer: true)`.
- **DeltaNet (layer lineari)**: GEMV4 in_proj_qkv (m: 8192, n: 2048), in_proj_z (m: 4096), in_proj_a/b (m: 32); `encodeConvSilu(channels: 8192)`; q/k `encodeL2PerHead(headDim: 128, numHeads: 16)` + `encodeScale(q, 1/sqrt(128))`; `encodeGates(heads: 32)` → beta, decay; `encodeScan(valueHeads: 32, keyHeads: 16, keyDim: 128, valueDim: 128)` → o [32][128]; `Qwen4Norms.encodeGatedPerHead(o, z, linear_attn.norm, headDim: 128, numHeads: 32)`; GEMV4 out_proj (m: 2048, n: 4096) → y.
- **Attention**: GEMV4 q_proj (m: 8192 = 16·512) → qg; `encodeSplitQG(queryHeads: 16, headDim: 256)` → q, gate; q `encodePerHead(headDim: 256, numHeads: 16)`; k/v GEMV4 (m: 512, n: 2048) + `encodePerHead(numHeads: 2)`; `encodePrecise` su q (numHeads: 16) e k (numHeads: 2) a posizione p; `encodeKVWrite(kvStart: p, posStride: 512, headStride: 256)`; indexer: GEMV4 index_qk_proj (m: 640, n: 2048) → u; `encodePrepare`/`encodeSelect`/`encodeMerge` → blockIds, dense; `encodeSparseAttention`; `QwenAttention.encodeGate(attn, gate, count: 4096)`; GEMV4 o_proj (m: 2048, n: 4096) → y; `encodeInject`.
- **PLE (layer 1)** — righe n-gram lette PRIMA di codificare il layer: `cache.ngramRows(for: token)` → `store.fetch(rows:into:)` → e [T][2048]; GEMV4 key_proj (m: 8192, n: 2048) → kraw; `encodeRmsnormF16(kraw, norm_key)` → k; GEMV4 value_proj (m: 2048, n: 2048) → v; `encodeQueryNorm(H, norm_query)` → q; `encodeGate(k, q, v)` → s, G; `encodeRmsnormF16(G, norm_conv)` → N; `encodeConvAdd(N, G, ple.conv1d, H, C, state)`.
- **MoE**: x dal GR_mlp; `encodeGemvBf16F32(w: router BF16 [256][2048], x)` → logit FP32; `encodeTopK(experts: 256, topK: 8)`; commit/readback/fetch blob; `encodeGateUpSilu(hidden: 2048, inter: 512, slots: 8)` → acts; `encodeDown` → routedOut [8][2048]; condiviso: stessi kernel `slots: 1` su sharedBlob → sharedOut; sg: GEMV4 (m: 1, n: 2048) shared_expert_gate + `encodeSigmoid(count: 1)`; `encodeResidual(residual: zero, routedOut, sharedOut, routingW, sg, y)`.
- **Testa**: GR mixer → x; GEMV4 lm_head (m: 248320, n: 2048) → logit FP16 (nessuna norma finale, nessun softcap).

## Golden (`Tests/Qwen4Fixtures/model/`; array `{"shape", "f32b64"|"f16b64"}`)

- `hidden_p0.json`: `embedding` [5,2048]; `mixer` [5,2048]; `layer0`, `layer1`, `layer3`, `layer39` [5,8192] (primi 5 token di p0).
- `layer0_internals.json` (T=5; forme [5,·] salvo altra indicazione): `H_in` 8192; `gr_attn_n` 8192; `gr_attn_d` 260; `gr_attn_x` 2048; `gr_attn_inj` 4; `qkv_raw` 8192; `z` 4096; `a` 32; `b` 32; `conv_out` 8192; `q` [5,16,128]; `k` [5,16,128]; `v` [5,32,128]; `beta` 32; `g` 32; `core_out` [5,32,128]; `gated_out` [5,32,128]; `mixer_out` 2048; `H_mid` 8192; `gr_mlp_x` 2048; `gr_mlp_inj` 4; `router_logits` 256; `router_top_ids` [5][8] (interi); `router_top_weights` 8; `routed_out` 2048; `shared_out` 2048; `moe_out` 2048; `H_out` 8192; `state_heads0to3` [4,128,128].
- `layer1_ple.json`: `H_in`; `rows` [5][16] (interi); `ngram_records_hex` [5][16] (esadecimali); `e` 2048; `k` 8192; `v` 2048; `q` 8192; `s` 4; `G` 8192; `N` 8192; `C` 8192; `ple_out` 8192; `H_after_ple` 8192.
- `layer3_internals.json`: `gr_attn_x` 2048; `q` [5,16,256]; `gate` [5,16,256]; `k` [5,2,256]; `v` [5,2,256]; `q_rope` [5,16,256]; `k_rope` [5,2,256]; `idx_q` [5,4,128]; `idx_kraw` [5,128]; `idx_block_keys` [1,128]; `attn_out` [5,16,256]; `gated` [5,4096]; `mixer_out` 2048; `H_out` 8192.
- `logits_topk.json`: per prompt `positions` [T]; `top_ids` [T]; `top_logits` [T,20] f32 (T: p0 5, p1 15, p2 10, p3 5, p4 39, p5 27, p6 59).
- `logits_last.json`: `p0`, `p1`, `p6` f16 [248320]. `greedy.json`: per prompt `tokens` (p4: 3 token, stop `im_end`, `stop_index` 3; gli altri 32); `prompt_len`.
- `qsa_p6.json`: `positions` [8] interi (> 2048); per `layer3`/`layer39`: `blocks` [8][512] interi; `scores_sel` [8,512] f32; `score_512th` [8] f32; `H_out` [8,8192] f32. `prompts.json`: 7 × `{name, kind, ids, text}`.

## Note per il passo 3

- Scheletro fatto (commit eb979d8): `Runtime/Inference/Qwen4/Qwen4ForwardRunner.swift`, classe interna `Qwen4ForwardRunner` (`init(model:context:maxContext:)`, non public; `RealForwardRunner` non si tocca). `produce` = embedding → `encodeTile` → GR mixer finale (`encodeNorm`, GEMV4 m: 256 n: 8192, `encodeAct(mixer: true)`, GEMV4 m: 8192 n: 256, `encodeMix`) → GEMV4 lm_head; in coda `cache.advanceNgramHistory(with: Int(token))` + `cache.advance(by: 1)`.
- Buffer del runner (una riga decode): `embeddedBuffer` FP16 [2048]; `hBuffer` FP32 [8192] (H, D5); `grNormBuffer` FP16 [8192] (n); `grDownBuffer` FP16 [260] (d; il mixer scrive 256); `grActBuffer` FP16 [256] (a); `grUpBuffer` FP16 [8192] (g); `mixerBuffer` FP16 [2048] (x); `invFreqBuffer` FP32 [32] già costruita. I buffer dei layer (qkv, z, a, b, conv, scan, ecc.) li aggiunge il passo 3 all'`init`.
- Meccanismo tap già pronto (no-op finché non c'è il loop dei layer): `debugHiddenTap` (`HiddenTap(points:rows:)`, punti `.afterEmbedding`/`.afterLayer(Int)`/`.afterFinalMixer`, buffer per punto in `tappedHidden[point]`, `tappedHiddenCount`, `finishHiddenTapRow(count:)`, `recordHiddenTap(_:in:)` con blit); `debugInternalsLayer` + `recordInternals(layer:_:)` + `tappedInternals` (grandezze interne passi 3–6) + `debugStopAfterLayer`. Errori: `Qwen4RunnerError`; helper privato `makeWorkBuffer`.
- Tap H per i golden `layer0/1/3/39` [5,8192]: `.afterLayer(L)` copia con un blit `hBuffer` FP32 (32 KiB/riga), a differenza di `embedding`/`mixer` FP16.
- GR del layer 0 (attn): `model.qwen4AttnHCNorm(layer: 0)`, `qwen4AttnInputMixDown/Up(layer: 0)`; GR variante `encodeAct(mixer: false)` scrive anche `inj` FP32 [4], poi `encodeInject`. DeltaNet layer 0: GEMV4 `qwen4InProjQKV/Z/A/B`, `qwen4LinearConv1D` (state in `cache.convStateBuffer` via `cache.convStateByteOffset(layer: 0)`), `QwenDeltaNetPrep`/`Scan` (state in `cache.deltaStateBuffer` via `cache.deltaStateByteOffset(layer: 0)`; slot `cache.linearSlot[0]`), `Qwen4Norms.encodeGatedPerHead` con `qwen4DeltaNetNorm` (BF16 plain), `encodeScale(q, 1/sqrt(128))`, out GEMV4 `qwen4OutProj`.
- Test: `Tests/TurboFieldfare/Core/Runtime/Qwen4/Qwen4ForwardRunnerTests.swift` (suite `Qwen4ForwardRunner`, C9) con helper `makeEnvironment(maxContext:)`, `promptIDs(_:)`, `golden(_:_:)` (f32), `cosine`; riusarli nei passi 3–9. Test passo 2: coseno minimo 0.99996 ≥ 0.9999.
## Note per il passo 4

- Passo 3 fatto (commit 4e2e6f4): `runLinearLayerMixer(commandBuffer:layer:)`
  nel runner (GR attn + DeltaNet + inject). `produce` lo chiama per il layer
  0 dopo il tile; con `debugStopAfterLayer == 0` committa e torna prima del
  mixer finale. Buffer layer già nell'`init` (una riga decode, riusati per
  layer): `grInjectBuffer` FP32 [4], `grOutputBuffer` FP16 [2048] (x del GR),
  `qkvBuffer` [8192], `zBuffer` [4096], `dnABuffer`/`dnBBuffer` FP16 [32],
  `convOutBuffer` [8192], `dnQBuffer`/`dnKBuffer` [2048], `betaBuffer`/
  `decayBuffer` FP32 [32], `coreOutBuffer`/`gatedOutBuffer` [4096],
  `layerOutputBuffer` [2048] (y). Geometria: `keyHeads` 16, `keyDim` 128,
  `valueHeads` 32, `valueDim` 4096, `qkvChannels` 8192. Kernel istanziati:
  `qwen4Norms`, `qwenNorms`, `deltaPrep`, `deltaScan`.
- Il golden `g` di Qwen4 è il **decay** (`compute_g` = exp(…)), non il
  pre-esponenziale: si tabba `decayBuffer` direttamente (Qwen3.6 ricomponeva `g` su
  CPU). Non serve `readBF16`/`softplus` nel test Qwen4.
- Passo 4 fatto: `runLayerMoE(commandBuffer: inout, layer:)` (async) nel
  runner — GR mlp con buffer dedicati `mlp*Buffer` (i buffer GR attn restano
  intatti per i tap), router BF16 (`router4`), commit/readback ids,
  `fetchRoutedExperts`, expert a 8 slot, shared expert 1 slot da
  `sharedBlobBuffers` (blob C5 staged a `init` per tutti i 40 layer), gate
  scalare con `qwenRouter.encodeSigmoid`, `encodeResidual` con residual zero
  → `moeOutBuffer`, inject in `H`. `produce` esegue il layer 0 completo e
  poi `recordHiddenTap(.afterLayer(0))`.

## Note per il passo 5

- `runLinearLayerMixer(commandBuffer:layer:)` e `runLayerMoE(commandBuffer:
  inout, layer:)` sono già generici per layer: il passo 5 li chiama per il
  layer 1 (PLE, lineare) dopo il layer 0. `produce` ha ancora layer 0
  hardcoded: trasformarlo in loop (o chiamate 0…N) è lavoro del passo.
- PLE (layer `qwen4.pleLayer` = 1): le righe n-gram si leggono con
  `cache.ngramRows(for: token)` **prima** di codificare il layer. Il runner
  non ha ancora uno store vivo: `model.openQwen4NgramStore()`
  (`Model+Qwen4.swift:176`) va tenuto come proprietà del runner. `produce`
  già chiama `cache.advanceNgramHistory(with:)` in coda: l'invariante
  "storico = token prima dell'attuale" vale. Wrapper `Qwen4PLE` (S16) nella
  sezione wrapper in cima; chiavi di `layer1_ple.json` nella sezione Golden.
- Snapshot `H_mid`: il blit in `hMidSnapshotBuffer` avviene solo per
  `layer == debugInternalsLayer` ed è un set unico; vale la regola "il layer
  tappato è l'ultimo del run".
- `recordInternals(layer:_:)` fa merge delle chiavi: il layer 1 contribuisce
  le sue; il golden `layer1_ple.json` si legge con `golden(file, key)`
  (f32) e `goldenInts(file, key)` (interi, es. `rows`).
- Bug fix del passo 4: il helper `cosine` del file di test (introdotto al
  passo 2) accumulava `lhs·rhs` in `normL` invece di `lhs·lhs`; corretto.
  I coseni dei passi 2–3 riportati a log erano sottostimati; i valori
  corretti sono nel report S21.
- Expert per qualsiasi layer già funzionanti: `fetchRoutedExperts` apre il
  file del layer al bisogno; i blob arrivano con offset 0 (slot di
  1.769.472 B = `QwenMoE.expertBlobBytes(2048, 512)`).
- Router: l'ordine del kernel `Qwen4Router.encodeTopK` (peso discendente,
  pari per idx crescente) coincide con l'ordine del golden
  `router_top_ids` (verificato su p0): nessuna riordinazione come in
  Qwen3.6.
- Test: pattern prefisso (reset + run 0…end + lettura internals) per le
  chiavi interne; per i tap `hidden` basta un run unico (il blit avviene per
  riga a ogni `produce`).

## Note per il passo 6

- Passo 5 fatto (commit 0fa58cb): `produce` ha un **loop**
  `for layer in 0..<implementedLayerCount` (proprietà `let`, vale `2`: layer
  0–1 lineari, PLE al layer 1). Il passo 6 deve: (a) diramare attention vs
  lineare su `cfg.fullAttentionLayerMask[layer]` (layer 3 = prima layer di
  attention, mask ≠ 0; 0–2 lineari), (b) implementare il percorso attention,
  (c) alzare `implementedLayerCount` a `4`. Non toccare il PLE (layer 1) né
  `runLinearLayerMixer` (ha `precondition` mask == 0: non chiamarlo per il
  layer 3).
- Attention (3.5, wrapper in cima alla mappa): GEMV4 `qwen4QProj` → `qg`;
  `QwenAttention.encodeSplitQG(queryHeads: 16, headDim: 256)` → q, gate; q
  `QwenNorms.encodePerHead(headDim: 256, numHeads: 16)`; k/v GEMV4
  `qwen4KProj`/`qwen4VProj` (m: 512) + `encodePerHead(numHeads: 2)`;
  `Qwen4Rope.encodePrecise` su q (numHeads: 16) e k (numHeads: 2) alla
  posizione p con `invFreqBuffer` FP32 [32] già in `init`;
  `QwenAttention.encodeKVWrite(kvStart: p, posStride: 512, headStride: 256)`
  verso `cache.kBuffers/vBuffers[cache.attentionSlot[3]!]` a
  `cache.kvByteOffset(layer: 3, position: p)`.
- Indexer QSA (S17): GEMV4 `qwen4IndexerIndexQKProj` (m: 640) → u;
  `Qwen4Indexer.encodePrepare`/`encodeSelect`/`encodeMerge` → blockIds, dense;
  chiavi di blocco in `cache.blockKeyBuffers[slot]` a
  `cache.blockKeyByteOffset(layer: 3, block:)` (indice assoluto n), coda chiavi
  grezze in `cache.rawKeyQueueBuffer` a `cache.rawKeyQueueByteOffset(layer: 3)`
  (FP32 [4][128], in place). `Qwen4Attention.encodeSparseAttention` (o densa);
  `QwenAttention.encodeGate(attn, gate, count: 4096)`; GEMV4 `qwen4OProj`
  (m: 2048, n: 4096) → y; `hc.encodeInject`.
- Golden `layer3_internals.json` (chiavi in sezione Golden): `gr_attn_x`, `q`
  [5,16,256], `gate` [5,16,256], `k`/`v` [5,2,256], `q_rope`/`k_rope`, `idx_q`
  [5,4,128], `idx_kraw` [5,128], `idx_block_keys` [1,128], `attn_out`
  [5,16,256], `gated` [5,4096], `mixer_out` 2048, `H_out` 8192. Il layer 3 non
  ha DeltaNet: le chiavi `q`/`k`/`v` dell'attention non collidono (a
  differenza del PLE al layer 1), quindi si possono registrare con i nomi
  golden senza prefisso. Test: `debugInternalsLayer = 3`,
  `debugStopAfterLayer = 3`; `hidden_p0 → layer3` con tap `.afterLayer(3)`.
- `recordInternals` fa merge: il GR attn (layer 3) contribuisce `gr_attn_*`,
  l'attention le sue chiavi, il MoE `gr_mlp_*`/`router_*`/`*_out`/`H_out`.

## Note per il passo 7

- Passo 6 fatto (commit 44dd47b): il loop di `produce` dirama su
  `cfg.fullAttentionLayerMask[layer]`: `runAttentionLayer(commandBuffer:
  layer:position:)` (nuova, privata, generica per layer) oppure
  `runLinearLayerMixer`; `implementedLayerCount` vale **4** (layer 0–2
  lineari con PLE al 1, layer 3 attention). Il passo 7 deve solo alzare il
  contatore a `cfg.numLayers` (riga nell'`init`): loop e percorso
  attention sono già generici — tutti i pesi escono da `try model.qwen4…
  (layer:)` e lo stato per-layer vive solo nella cache. `runPLE` resta
  condizionato a `qwen4.pleLayer` (layer 1).
- Il GR attention è estratto in `runAttentionGR(commandBuffer:layer:)`
  (condiviso dai due percorsi; registra `gr_attn_n/d/x/inj`).
- Kernel in `init`: `rope: Qwen4Rope`, `indexer: Qwen4Indexer`,
  `qwen4Attn: Qwen4Attention`, `qwenAttn: QwenAttention` (Qwen3.6 riusati:
  `encodeSplitQG`, `encodeKVWrite`, `encodeGate`; `QwenNorms.encodePerHead`
  `.plain` con pesi BF16).
- Buffer attention (init, una riga decode): `positionsBuffer` UInt32 [1]
  (scritta su CPU a ogni `produce`), `attnQGBuffer` FP16 [8192],
  `attnQBuffer`/`attnGateBuffer`/`attnQNormedBuffer`/`attnOutBuffer`/
  `attnGatedBuffer` FP16 [4096], `attnKBuffer`/`attnVBuffer`/
  `attnKNormedBuffer` FP16 [512], snapshot test-only
  `attnQPreRopeSnapshotBuffer`/`attnKPreRopeSnapshotBuffer` (q/k dopo
  norma, prima del RoPE in place). Indexer: `idxUBuffer` FP16 [640],
  `idxQBuffer` FP32 [512], `idxCandScoreBuffer` FP32 / `idxCandIdBuffer`
  UInt32 [indexerSlices·512], `idxCandCountBuffer` UInt32
  [indexerSlices], `idxBlockIdsBuffer` Int32 [512], `idxDenseBuffer`
  UInt32 [1]. `indexerSlices = ceil(ceil(maxContext/4)/512)` (1 con
  maxContext 2048): il passo 8 non deve cambiarlo.
- Norme indexer BF16 nel `.gturbo`, FP32 per i kernel S17: convertite
  all'`init` (`indexerQNormWeights`/`indexerKNormWeights` `[Int:
  MTLBuffer]`, helper `fp32CopyOfBF16`; errore nuovo
  `Qwen4RunnerError.unexpectedDtype`).
- Cache: KV a base di slot (offset 0) in `kBuffers/vBuffers[attentionSlot
  [layer]!]` con `kvStart = position`, `posStride` 512, `headStride` 256;
  block keys in `blockKeyBuffers[slot]` all'indice assoluto n; coda grezza
  in `rawKeyQueueBuffer` a `rawKeyQueueByteOffset(layer:)`. I kernel
  indicizzano posizioni assolute: MAI offset dipendenti dalla posizione.
- Regola densa senza branch CPU (select/merge/attention la derivano dalla
  posizione). Il QSA del passo 8 è lo stesso codice;
  `encodeSparseAttention` divide il decode su `positionBudget` (default
  `maxPositions` 2051).
- Internals attention con i nomi golden senza prefisso (`q`, `gate`, `k`,
  `v`, `q_rope`, `k_rope`, `idx_q`, `idx_kraw` = ultimi 128 elementi di
  `idxUBuffer`, `attn_out`, `gated`, `mixer_out` = `layerOutputBuffer`;
  `H_out` dal MoE; `idx_block_keys` dalla cache).
- Test passo 6 (tutti ≥ 0.99995): prefisso per `layer3_internals.json`;
  run unico con tap `.afterLayer(3)` per `hidden_p0 → layer3`;
  `idx_block_keys` = blocco 0 da `cache.blockKeyBuffers[slot]`.

## Note dal passo 7 (completato; block risolto il 2026-12-11)

- Passo 7 implementato (commit 9b371f5): `implementedLayerCount =
  cfg.numLayers` (unica modifica al runner; loop/attention/MoE/PLE erano
  già generici). Modello completo deterministico, `reset()` ok.
- Il block sulle soglie C8 «modello contro i golden» è RISOLTO (2026-12-11)
  con l'opzione a): soglie dedicate a Qwen4 nei test (commit f51efba:
  `fullModelTopKLogitsMatchGolden` top-1 ≥ 0.93,
  `fullModelLastLogitsMatchGolden` coseno ≥ 0.994; floor misurato 94.06%
  e 0.994994). Suite 11/11 verde. NON provare a «correggere» il runner per
  inseguire 0.999/98%: il floor è il rumore bf16 accumulato dei golden di
  S9 (precedente Qwen3.6 S19: 0.998 approvata dall'utente il 2026-11-11).
  Dossier in `reports/S21.md` → «Problemi aperti».
- Test (`Qwen4ForwardRunnerTests.swift`): `fullModelHiddenMatchesGolden`,
  `fullModelTopKLogitsMatchGolden` e `fullModelLastLogitsMatchGolden`
  (quest'ultimi due con le soglie rivedute). Helper: `goldenF16` (decode `f16b64`), `logitsTopKGolden`
  (per prompt: `positions`, `top_ids` [T][20], `top_logits` f32),
  `topIndices` (top-k per valore descendente, pareggi per indice
  ascendente). Le stampe diagnostiche (coseni per riga, dettagli mismatch
  con gap golden e rank, relativa L2, top-5) sono nel file di test; log
  di riferimento `scratch/logs/s21-step7-final.log`.
- Valori bf16 dei golden verificati: i `top_logits` di p0 sono bf16 esatti
  (100/100); ulp bf16 = 0.0625 in [8,16) → i gap golden 0.0625/0.125 sono
  1–2 ulp (pareggi ad ordine arbitrario, S9).
- Passi 8–9: per p6 serve `maxContext` ≥ 5.887
  (`indexerSlices` = `ceil(ceil(maxContext/4)/512)` = 3, già parametrico);
  le soglie p6 contro i golden bf16 (top-1 oltre 2048, coseno ultima
  posizione) vanno ricalibrate sullo stesso metodo del passo 7 (floor
  misurato + margine, documentato), le C8 95%/0.995 sono il riferimento;
  greedy 4/6 prompt con divergenze spiegate dai logit.
  Buffer/kernel/indirizzi: sezione «Note per il passo 6».

## Note dal passo 8 (implementato; BLOCCATO sulle soglie C8 di p6)

- Passo 8 implementato (non committato come «passo completato»: la sezione è
  Bloccata, dossier in `reports/S21.md` → «Problemi aperti»): nel runner
  `debugQsaCaptureLayers`/`debugQsaCapturePositions` +
  `recordQsaSample` (blit di `idxBlockIdsBuffer`/`idxDenseBuffer`/
  `idxCandScoreBuffer`/`idxCandIdBuffer`/`idxCandCountBuffer` nello stesso
  command buffer di `encodeMerge`, buffer per (layer, posizione) in
  `tappedQsaSamples`, azzerati da `reset()`) e `debugTapPositions` (filtro
  di posizione per `debugHiddenTap`: le riga tapenate contano solo le
  posizioni filtrate). Test `qsaP6DecodeMatchesGolden` (p6 completo,
  `maxContext` 6000, ~19 min, `bg.sh`) + `perLayerHiddenDiagnostic`
  (diagnostico temporaneo: salta se `scratch/s21_diag/layer_h_p6.json`
  manca; stampa i coseni H per layer/posizione, anche vs il dump decode).
- **NON cercare un bug nel runner** per il collasso deep-layer di p6
  (layer 12–39 a 0.27–0.70 su 9 posizioni spike, anche PRE-QSA): mlx-lm
  stesso, percorso decode-vs-prefill, riproduce lo stesso collasso; il
  runner è equidistante dai due percorsi mlx. Caos tra percorsi numerici
  (ipotesi: flip di quasi-pareggio del router MoE bf16-vs-fp16, ~1% per
  (layer, posizione) su 5.887 step). Strumenti: `scratch/s21_diag/`
  (`dump_layer_h.py`, `dump_layer_h_decode.py`, `compare_dumps.py`,
  `analyze_vsdecode.py`; log `scratch/logs/s21-diag*.log`).
- Cosa passa a p6: layer 0–3 (overlap selection ≥ 98,4%, `H_out` ≥ 0.999),
  layer 0–11 puliti su 35 posizioni; determinismo/reset ok. La regola C8
  0,5% sui punteggi non è verificabile nemmeno al layer 3 (rumore di confine
  ~1–2%; `score_512th` del golden = punteggio del blocco con ID massimo, il
  512-esimo vero è `min(scores_sel)`).
- Misure principali: top-1 p6 43/59 = 72,9%; `logits_last` p6 0.878
  (rel L2 0.484); `H_out` layer 39 min 0.577; overlap layer 39 430–504/512.
- Passo 9 (greedy p0–p5, contesto corto): NON toccato dal blocco; valgono
  le soglie rivedute del passo 7 (top-1 ≥ 0.93, coseno ≥ 0.994).
- `indexerSlices` a `maxContext` 6000 vale 3; `candCount` per posizione:
  [512, 512, nc−1024] (nc = (p+1)/4); i lookup punteggio-per-blocco via
  `candId`/`candScore` entro `candCount` funzionano (ids unici tra slice).
