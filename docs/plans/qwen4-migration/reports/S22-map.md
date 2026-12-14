# Mappa S22 — prefill a blocchi, QSA nel prefill, riuso del prefisso

Firme verificata sul commit d6888b7. Prefisso `Sources/TurboFieldfare/` dove
non indicato. T = token del blocco (chunk). Riferimenti: mappa S21 in cima
(wrapper, geometrie, golden); `QwenHybridForwardRunner+Prefill.swift` (888
righe, mai per intero).

## 1. Com'è fatto il prefill di Qwen3.6 (da imitare, non si tocca)

`Runtime/Inference/Qwen/QwenHybridForwardRunner+Prefill.swift`:

- `extension QwenHybridForwardRunner: ChunkedPrefillRunner` (:14).
  `prefillChunked(tokens:startPosition:outputMode:config:into:onProgress:)`
  (:23): `chunkCommitState.requireClean` → guard su `config.mode == .chunked`
  (altrimenti `PrefillError.chunkedUnsupported`), `startPosition ≥ 0`,
  `cache.position == startPosition` (altrimenti
  `PrefillError.prefillCursorMismatch`), `tokens.count ≤ maxContext −
  startPosition` (altrimenti `ModelError.contextExceedsModel`); vuoti →
  `PrefillResult(newPosition:seed:.logitsWritten)`. Poi
  `chunkCommitState.markDirty` → `PrefillChunkPlanner.spans(tokenCount:
  startPosition:config:)` → `PrefillSpanIteration.forEachSpan` (polla
  `Task.checkCancellation()` prima di ogni span; `Runtime/Prefill/
  PrefillSpanIteration.swift:18`) → `runPrefillChunk(span:, writeFinalHead:
  ultimo, into: logits)` + `onProgress(span.completedCount)` →
  `savePrefixSnapshot()` → `markCommitted()` → `PrefillResult`.
- `runPrefillChunk` (:79): un command buffer per chunk (`var`, perché il MoE
  lo chiude e riapre). Embedding **per riga** (`EmbedLookupInt4.encode`,
  `out: hiddenBuffer` a `t * rowBytes`, `outScale: 1`) nelle prime `rows` righe
  di `hiddenBuffer`. Loop dei layer: `runPrefillLinearLayer` /
  `runPrefillAttentionLayer(position: span.startPosition)` +
  `runPrefillMoELayer` (async). Tap `recordHiddenTap(.afterLayer(L), rows:)`.
  `debugStopAfterLayer`: commit + `cache.advance(by: rows)` e torna. Finale:
  RMSNorm su tutte le righe (`norms.encodeRow rows:`), lm_head GEMV **solo
  sull'ultima riga** (`xOffset: (rows − 1) * rowBytes`) e solo se
  `writeFinalHead`. Commit + `await completed` + `cache.advance(by: rows)` a
  fine chunk.
- **Nessuna GEMM "per T token" nei kernel Qwen4-style**: le proiezioni 4-bit
  passano da `encodePrefillProjection` (:856): `MPPPrefillInt4QMM.encode`
  (`Kernels/TensorCore/MPPPrefillInt4QMM.swift:4`, `mpp4` del runner :65/:233)
  con `m: rows`; se `metadata.path == .fallback` (niente codificato) loop di
  `DequantInt4GEMV` per riga. Il router 8-bit usa `mpp8` con fallback GEMV.
- `QwenMoE.encodePrefill` (`Kernels/Qwen/QwenMoE.swift:218`) **non è usato**
  dal prefill Qwen3.6: assume gli stessi blob routed per tutte le righe. Il
  prefill Qwen3.6 smista per coppia (riga, slot) con un argument buffer per
  expert del gruppo (vedi sotto).
- `runPrefillMoELayer` (:508): post-norm su `rows`; router GEMM `m: rows`
  (fallback GEMV per riga); **una** `encodeTopK` con `rows:` (righe compatte
  `[rows][slots]`); `commit()` + `await completed` + readback di ids/pesi;
  riordina le coppie per (peso, id) e costruisce l'**union** degli id del
  chunk (`union.sort()`); fetch a **gruppi** di al massimo
  `cacheSlotCount / 2` (`model.routedExpertCacheSlotCount(layer:) ?? 16`)
  con overlap CPU/GPU (`planRoutedExpertsIfPossible(avoidingSlots:)` +
  `fetchRoutedExperts(plan:)`, `startFetch`, `inFlightGroupBuffer`); per ogni
  gruppo: argument buffer per expert, poi per ogni (riga, slot) con expert nel
  gruppo `moe.encodeGateUpSilu` + `moe.encodeDown` a
  `(t * slots + slot) * rowBytes/interBytes`; commit per gruppo;Expert
  condiviso: 1 slot dai blob staged all'init (`sharedBlobBuffers[L]`), per
  riga gate/up/down + `gemv8` gate scalare + `encodeSigmoid(count: 1)` +
  `encodeResidual` (residual `hiddenBuffer` in place). internals test-only con
  chiavi golden (`moe_x`, `router_top_ids`, …).
- Layer lineari (:170) e attention (:342): tutti i kernel con `rows:`/
  `tokens:` (norm `encodeRow rows:`, `encodeL2PerHead rows: xRowStride:`,
  `encodeConvSilu tokens:`, `encodeGates tokens:`, `encodeScan tokens:`,
  `encodeGatedPerHead rows:`, RoPE parziale `positionBase: rows:`,
  `encodeKVWrite rows: kvStart:`, `encodeAttention queryTokens: kvStart:`,
  `encodeGate count: dim·rows`, residual `encodeAdd n: dim·rows`).

## 2. Dimensione del blocco: il planner Qwen3.6 non va bene per Qwen4

- `PrefillChunkPlanner.spans` (`Runtime/Prefill/PrefillRuntimeConfig.swift:134`)
  limita il chunk a `PrefillRuntimeConfig.maxChunkTokens = 256` (:229) e
  `production(chunkTokens:)` (:306) richiede un valore in
  `allowedChunkTokens = [32, 64, 128, 256]` (:233). Quel tetto esiste per il
  layout scratch vision di Gemma e il ring KV di Qwen3.6 (commento :218-229):
  a Qwen4 non si applica (KV completo per posizione, senza ring).
- La scheda S22 vuole blocchi da 2.048 (test invarianza 2.048 vs 512,
  velocità a 2K/6K) e S29 passo 3 valuterà 2.048 contro 8.192 «solo per
  Qwen4». **Decisione della mappa**: il runner Qwen4 pianifica i propri span
  con `PrefillChunkSpan` (struct riutilizzabile) e un proprio massimo
  (`Qwen4ForwardRunner.maxPrefillChunkTokens = 2048`, costante del runner),
  senza passing dal planner da 256; `prefillChunked` usa
  `min(config.chunkTokens, maxPrefillChunkTokens)`. I test costruiscono il
  config con `PrefillRuntimeConfig.replacingChunkTokens(2048/512)` (init
  privato senza precondition, :284). Il cablaggio di produzione (CLI/server,
  `RuntimeConfiguration.allowedPrefillChunkTokens`) è S25/S26: **notarlo nel
  report**, non toccarlo qui.
- `ChunkedPrefillRunner` (`Runtime/Generation/LogitProducer.swift:42`,
  internal protocol): `Qwen4ForwardRunner` deve dichiarare la conformità
  (come Qwen3.6 `: ChunkedPrefillRunner`). `PrefillChunkCommitState`
  (`Runtime/Prefill/PrefillRuntimeConfig.swift:23`) e la cancellazione
  (`PrefillSpanIteration.forEachSpan`) si riusano così come sono: sono il
  meccanismo di «cancellazione» del passo 6.

## 3. Kernel Qwen4: quali hanno già la variante con T token

Tutti i wrapper di `Kernels/Qwen4/` accettano già T (parametro `tokens:`/
`rows:`/`queries:`), verificato uno per uno:

- `Qwen4HyperConnection`: `encodeTile` (e [T][2048] → H [T][8192] FP32),
  `encodeNorm`, `encodeAct`, `encodeMix`, `encodeInject` (H += inj ⊙ y in
  place) — tutti `tokens:`.
- `Qwen4Norms.encodeGatedPerHead` — `rows:` (grid `numHeads × rows`).
- `Qwen4Router.encodeGemvBf16F32` — `tokens:` (x [T][n] → y [T][m] FP32);
  `encodeTopK` — `rows:` (logit FP32 [rows][256], ids/pesi [rows][8] compatti).
- `Qwen4Rope.encodePrecise` — `rows:` + `positions` UInt32 [T] (posizioni
  assolute per riga).
- `Qwen4PLE`: `encodeRmsnormF16`, `encodeQueryNorm`, `encodeGate`,
  `encodeConvAdd` — tutti `tokens:`; `encodeConvAdd` porta lo stato conv
  [9][8192] in place e il loop dei token tiene la finestra nei registri
  (un dispatch per tutto il blocco).
- `Qwen4Indexer`: `encodePrepare` — `tokens:` (la coda delle chiavi grezze è
  una catena: un solo threadgroup sequenziale, va bene per T);
  `encodeSelect` — `queries:` × `numSlices` × `blocksPerSlice` (grid
  `numSlices × queries`; «prefill: T queries, 1 slice» ma con `nc > 512`
  servono `numSlices` slice da 512: `blocksPerSlice · numSlices ≥ nc`, i
  candidati per (query, slice) sono al massimo 512); `encodeMerge` —
  `queries:` (top-512 globale per query, flag densa `nc ≤ 512`).
- `Qwen4Attention.encodeSparseAttention` — `queryTokens:`; il percorso
  prefill (`queryTokens > 1`) è già scritto: **un solo chunk**,
  `blocksPerChunk = maxBlocks = 512`, `maxPositions = 2051`
  (`Kernels/Qwen4/Qwen4Attention.swift:37-40,122-140`); il decode è l'unico
  percorso con split su `positionBudget`.
- Riusi Qwen3.6 (già a righe multiple): `QwenNorms.encodeRow/encodePerHead/
  encodeL2PerHead`, `QwenDeltaNetPrep.encodeConvSilu/encodeGates/encodeScale`,
  `QwenDeltaNetScan.encodeScan/encodeAdd`, `QwenAttention.encodeSplitQG/
  encodeKVWrite/encodeGate`, `QwenMoE.encodeGateUpSilu/encodeDown/
  encodeResidual/makeBlobsArgumentBuffer`, `QwenRouter.encodeSigmoid`.
  GEMM 4-bit a T righe: `MPPPrefillInt4QMM` (vedi §1) — wrapper generico di
  `Kernels/Quant`/`TensorCore`, si chiama (2.3).

## 4. Flusso dei dati del prefill Qwen4 (proposto)

Per chunk di T token a `startPosition` (specchio di §1, adattato a D5/D6):

1. Embedding per riga (`EmbedLookupInt4`, `outScale: 1`) nelle prime T righe
   di un buffer `embedded` FP16 [T][2048].
2. `hc.encodeTile(tokens: T)`: H FP32 [T][8192] (D5: H per tutti i token del
   blocco, 32 KiB/token).
3. Layer `0..<cfg.numLayers`: se `layer == qwen4.pleLayer` il PLE (sotto);
   se `fullAttentionLayerMask[layer] != 0` attention (sotto §4.2), altrimenti
   GR + DeltaNet (GR identico al decode ma `tokens: T`; DeltaNet:
   `encodeConvSilu tokens: T` con stato in place, `encodeL2PerHead rows: T`,
   `encodeGates tokens: T`, `encodeScan tokens: T` con stato in place,
   `encodeGatedPerHead rows: T`, out GEMV via MPP/GEMV-per-riga).
   Le proiezioni 4-bit del GR (W_down m: 260/256, W_up m: 8192, in_proj,
   out_proj).passano da MPP `m: T` con fallback GEMV per riga.
4. MoE per layer (sotto §4.3).
5. Finale: GR mixer `tokens: T` su H, poi lm_head GEMV **solo sull'ultima
   riga** (`xOffset: (T − 1) · 2048 · 2`), solo nello span finale.
6. Commit + `await completed` + `cache.advance(by: T)` per chunk; la storia
   n-gram avanza dentro il PLE (passo 3 sotto) e il `cache.advance(by:)` in
   coda, come il decode.

### 4.1 PLE nel prefill (passo 3 della scheda)

- Righe n-gram di **tutti** i T token in **un'unica** lettura: prima di
  codificare il layer, in ordine di token `rows[t] = cache.ngramRows(for:
  tok[t])` e `cache.advanceNgramHistory(with: tok[t])` (il cache hasher è CPU
  e la storia «i 2 token prima dell'attuale» avanza così in lockstep: le righe
  di t dipendono dai token < t del chunk). Poi
  `ngramStore.fetch(rows: [[UInt64]] · T, into: pleNgram)` — `fetch` supporta
  già T token (`Infrastructure/Streaming/Qwen4/Qwen4NgramStore.swift:276`,
  buffer [T][2048] FP16). Attenzione: se il chunk fallisce a metà la storia è
  già avanzata — coperta da `PrefillChunkCommitState.requireClean` (reset
  obbligato dopo un errore, come Qwen3.6).
- Kraw/V/E: GEMV per riga o MPP su e [T][2048]; `encodeRmsnormF16`/
  `encodeQueryNorm`/`encodeGate`/`encodeConvAdd` con `tokens: T` (l'ultimo
  aggiorna H [T][8192] e lo stato conv [9][8192] in place in un dispatch).

### 4.2 Attention e indexer nel prefill (passo 4)

Per layer di attention, righe a posizioni `startPosition ..< + T`:

1. GR attn (`tokens: T`) → x [T][2048]; q_proj MPP `m: T` (n: 8192) → qg;
   `encodeSplitQG(rows: T)` → q, gate; `QwenNorms.encodePerHead(rows: T)` su
   q (16·256) e k (2·256); `rope.encodePrecise(rows: T)` con `positions`
   UInt32 [T] assolute (stessa `invFreqBuffer` [32]).
2. `qwenAttn.encodeKVWrite(rows: T, kvStart: startPosition, posStride: 512,
   headStride: 256)` verso `cache.kBuffers/vBuffers[attentionSlot[layer]]` a
   `kvByteOffset(layer:position:)`.
3. Indexer: q_proj MPP (n: 640) → u [T][640]; `indexer.encodePrepare(tokens:
   T)` (coda grezza in `cache.rawKeyQueueBuffer` in place, chiavi di blocco
   in `blockKeyBuffers[slot]` all'indice assoluto n); `encodeSelect(queries:
   T, numSlices: indexerSlices, blocksPerSlice: 512)` — copre `nc ≤
   ceil(maxContext/4)`; `encodeMerge(queries: T, numSlices:)` → blockIds
   Int32 [T][512] + dense UInt32 [T]. Buffer candidati da ridimensionare a
   [T][indexerSlices][512] (oggi [indexerSlices·512] per 1 query).
4. `qwen4Attn.encodeSparseAttention(queryTokens: T)` (percorso prefill a chunk
   unico), `positions` [T]; `qwenAttn.encodeGate(count: 4096 · T)`; o_proj
   MPP (n: 2048); `hc.encodeInject(tokens: T)`.

Invarianza richiesta dai test (scheda passo 4): p6 con blocchi 2.048 e 512 →
stessi blockIds scelti e stessi logit (il merge ordina per punteggio
discendente, pareggi per id: selezioneDeterministica; le selection per query
dipendono solo dalla posizione, non dal chunking).

### 4.3 MoE nel prefill (passo 2)

Specchio di §1 `runPrefillMoELayer` con i kernel Qwen4:

- GR mlp (`tokens: T`) → x [T][2048].
- Router: `router4.encodeGemvBf16F32(tokens: T)` (BF16 [256][2048] · x [T]
  → logit FP32 [T][256]; niente MPP per il router Qwen4, la GEMV BF16 è già
  per riga con grid `m × tokens`); `router4.encodeTopK(rows: T)` (ordine
  discendente = ordine golden, nessun riordino come da nota S21 passo 5).
- `commit()` + `await completed` + readback di ids/pesi [T][8]; **union** degli
  id del chunk; fetch a gruppi (stesso schema `startFetch`/`avoidingSlots` di
  Qwen3.6, oppure `model.fetchRoutedExperts(layer:experts:)` sequenziale se i
  plan refusals rendono il group-fetch inutile: verificare a
  `ModelExpertIO.swift` se `routedExpertCacheSlotCount`/
  `planRoutedExpertsIfPossible` esistono per la famiglia Qwen4 — i blob hanno
  lo stesso stride 1.769.472 B).
- Per gruppo: argument buffer per expert; per ogni (riga, slot) con expert nel
  gruppo `moe.encodeGateUpSilu` + `moe.encodeDown` (`slots: 1`) a
  `(t·8 + slot) · 512/2048`; commit per gruppo.
- Shared expert (blob staged all'init, `sharedBlobBuffers`): per riga
  gate/up/down `slots: 1` + gate scalare GEMV4 (m: 1) + `encodeSigmoid(count:
  1)` + `moe.encodeResidual` con **residual zero** (Qwen4 non ha residual nel
  MoE: `zeroHiddenBuffer`/`zeroScalarBuffer` già esistono) → moeOut [T][2048];
  poi `hc.encodeInject(tokens: T)` porta il MoE in H.

## 5. Buffer per T righe e memoria (passo 6)

Oggi **tutti** i buffer di lavoro del runner sono una riga di decode
(`init` :449-720, `makeWorkBuffer`; la nota S21 «Buffer del runner» li elenca
con le forme). Lo schema Qwen3.6 è: buffer con `maxChunkTokens` righe,
`produce` usa la riga 0. Per Qwen4:

- Opzione adottata: i buffer di lavoro si allocono all'init con
  `maxPrefillChunkTokens` (2048) righe; decode e prefill condividono (decode =
  riga 0, offset 0). Alternative scartate: buffer scratch separati per il
  prefill (duplica la codice dei layer) o reallocazione pigra (stato
  mutabile, più rischiosa con `@unchecked Sendable`).
- Memoria per token (approssimata, FP16 salvo dove detto): H 32.768 B FP32;
  GR/mlp norm+up 2×16.384 + down/act ~2.048 + inject 32; qkv/convOut 2×16.384;
  z 8.192; coreOut/gatedOut 2×8.192; PLE keyRaw/key/query/G/N/convOut
  6×16.384 + ngram 4.096 + value 4.096; attention qg 16.384 + 5×8.192 +
  3×1.024; indexer u 1.280 + q 2.048 FP32; MoE expertActs 8.192 + routedOut
  32.768 + shared ~9.200 + router ~1.100; resto ~20.000. Tot ≈ **450 KB/token**
  → ~900 MB a T = 2.048 (H da solo 64 MiB). Da **misurare** e scrivere nel
  report al passo 6 (`makeWorkBuffer` somma dei `length`); S23 passo 2
  («buffer di lavoro» nel check GPU) eredita il numero.
- Buffer nuovi da dimensionare su T: `positionsBuffer` UInt32 [T];
  `idxCandScore/Id` [T][indexerSlices][512]; `idxBlockIds` [T][512];
  `idxDense` [T]; `pleNgramBuffer` [T][2048]; `routerLogits` [T][256];
  `routerTopIds/Weights` [T][8]; `expertActs`/`routedOut` [T·8][512/2048];
  `sharedActs/sharedOut` [T]; `sharedGate` [T].

## 6. Continuazione e snapshot (D7, passo 5)

- `Qwen4Cache` ha già tutto (S20): `snapshot()` :181 (DeltaNet + conv + conv
  PLE + code chiavi grezze + storia n-gram, ≈ 63 MiB), `store(_:)` :213 (al
  massimo 2, `maxStoredSnapshots`), `restore(_:)` :222, `truncate(to:)` :525
  (legal solo verso `statePosition`), `reset()` :545 (gli snapshot sopravvivono
  al reset, come decide D7).
- Al runner servono (specchio Qwen3.6 `QwenHybridForwardRunner.swift:81,415-434`):
  proprietà `prefixSnapshots: [Qwen4Cache.Snapshot]` +
  `savePrefixSnapshot()` a fine `prefillChunked` (evict oltre 2) +
  `rewind(to:)`: cerca lo snapshot per posizione → `cache.restore` +
  `cache.truncate(to:)` + rimuove gli snapshot con posizione > target;
  posizione senza snapshot → errore (usare `QwenRewindError.rewindUnsupported`
  del file Qwen3.6 — stesso target, si chiama senza modificarlo — oppure un
  caso nuovo in `Qwen4RunnerError`: decidere all'implementazione; il protocollo
  del factory è `LanguageModelRunnerFactory.swift:14 func rewind(to:) throws`).
  `reset()` del runner azzera anche `prefixSnapshots`? **No**: Qwen3.6 non lo
  fa nel `reset` del cache… verificarlo (`QwenHybridForwardRunner.swift:309`
  azzera `prefixSnapshots` nel reset del runner: specchiare).
- `prepareForContinuation(expectedPosition:)` (:1738) e
  `continuationPosition` esistono già (continuazione in coda).
- Test del passo 5: prefill(A+B) == prefill(A)+produce(B) == restore(snapshot
  di A)+truncate+prefill(B), coseno dei logit ≥ 0,9999; `rewind` su posizione
  senza snapshot lancia errore.

## 7. Test e golden (cosa riusare)

- `Tests/TurboFieldfare/Core/Runtime/Qwen4/Qwen4ForwardRunnerTests.swift`:
  suite `Qwen4ForwardRunner` (C9, `Qwen4TestResources.hasModel`), helper
  `makeEnvironment(maxContext:)` (default 2048 — per p6 serve ≥ 5.887),
  `promptIDs(_:)`, `golden/goldenInts/goldenF16`, `cosine`.
- Soglie (S21, «Deviazioni» e risoluzione del passo 7): confronti con i golden
  bf16 con le soglie rivedute (top-1 ≥ 0,93; coseno logit ≥ 0,994); i test di
  questa scheda confrontano prefill contro **decode S21** (coseno ≥ 0,9999,
  richiesta dalla scheda) e contro i golden con le soglie rivedute.
- **p6 in testo semplice, non in chat** (nota S21 passo 8–10): i confronti di
  logit su p6 usano i record `plain` di `p6_nll.json` (`plain.ids`), 5.864
  token; `maxContext` ≥ 5.887.
- Invarianza del passo 4: p6 (o un prefisso lungo) prefissato con chunk 2.048
  e 512 → blockIds identici per query e logit finali uguali (coseno ≥ 0,9999
  fra i due chunking; contro il decode token-per-token della stessa sequenza).
- `swift build` e `Scripts/test.sh --filter 'Qwen4ForwardRunner'` (log in
  `scratch/logs/`); i test con il modello sono lenti: `bg.sh` se > 10 min.

## 8. Divieti e perimetro

- Solo `Runtime/Inference/Qwen4/`, `Runtime/KVCache/Qwen4/`, test
  `Tests/TurboFieldfare/Core/Runtime/Qwen4/`, questa mappa. I file Qwen3.6,
  Gemma, `Kernels/`, `Metal/`, `Runtime/Prefill/` si **chiamano**, non si
  modificano (controllo 2.3 a fine sezione).
- `RealForwardRunner.swift`, `QwenHybridForwardRunner*.swift`,
  `ServerInference.swift`: mai per intero (2.3).
- Gemma e Qwen3.6 intoccati: nessun cambio a `PrefillRuntimeConfig` (il tetto
  256 resta per loro; Qwen4 ha il proprio).