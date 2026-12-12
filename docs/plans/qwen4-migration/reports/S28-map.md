# S28 — Mappa del codice (sostituisce la rilettura dei file grandi)

Flusso: App (`TurboFieldfareMacApp.swift:110` usa `DecodeServiceInferenceClient`)
→ socket Unix → `TurboFieldfareDecodeService/Entry.swift:55` (`RealInferenceClient()`)
→ `MultimodalConversation`. L'app non carica mai un modello in-process.

## Caricamento — `Sources/TurboFieldfareApp/Core/Inference/RealInferenceClient.swift`
(righe aggiornate dopo il passo 2)
- `family(of manifest:)` :586 — ora mappa ogni famiglia nota su sé stessa
  (`ModelFamily(rawValue:) ?? .gemma4`); `qwen4_moe` → `.qwen4Moe` (fatto).
- Load :450–533 — `LanguageModelRunnerFactory.make` :490 (ramo `.qwen4Moe` →
  `Qwen4ForwardRunner`); `loadTokenizer(family:)` della factory → `Qwen4Tokenizer.load`.
- `loadTokenizer(family:for:)` :553 — ramo `.qwen4Moe` :574: attende
  `Qwen4Tokenizer` (fatto, fail-closed sugli altri tipi).
- `promptRenderer(family:tokenizer:enableThinking:reasoningEffort:)` :600 —
  ramo `.qwen4Moe` usa `reasoningEffort ?? (enableThinking ? .high : .off)`
  (il mapping legacy è il fallback per peer senza il campo; passo 3 fatto).
- `reasoningBudget(for:tokenizer:)` :660 — nil per Qwen4 (D11). Non toccare.
- `run(request:...)` :1005 — `turnRenderer` :1047: per `.qwen4Moe` confronta
  l'effort voluto (`request.reasoningEffort`, fallback dal flag) con quello
  del renderer di sessione e ricostruisce solo se diverso (passo 3 fatto).
- `runConversationTurn` :907 — `conversationForTurn` :875 crea
  `MultimodalConversation(...)`; `setPromptRenderer(renderer)` prima di
  codificare; `conversation.send(...onThinking:onProgress:)`.
- Guard immagini D12 :714 e :919 (`loadedFamily == .gemma4`): Qwen4 rifiutato.

## Conversazione — `Sources/TurboFieldfare/Runtime/Generation/`
- `MultimodalConversation.swift`: `setPromptRenderer(_:)` :400; `send(...)`
  pubblico :515–533 (passa `reasoningBudget`, `onThinking`); interno :559+;
  `ConversationThinkingStream` :625. Dal passo 2 il loop `.token` passa
  `consume(tokenID: id, delta: delta)` :689+.
- D7 `rewind`: `MultimodalConversationKVRecovery.restoreAfterFailure` :185–207 e
  `trimHiddenStopTokens` :209–239 propagano `QwenRewindError.rewindUnsupported`;
  i catch a :727 e :772 ricostruiscono il KV dai token registrati (prefill
  completo). `Qwen4ForwardRunner.rewind(to:)` lancia lo stesso `QwenRewindError`:
  il percorso Qwen4 entra nei meccanismi generici (verificato nel passo 2).
- `ConversationPromptRenderer.swift`: protocollo `ConversationPromptRenderer`
  :13–25; `ConversationAssistantDecoder` :36+ (`onReasoning`,
  `consume(_ fragment:)`, `consume(tokenID:delta:)` — aggiunto al passo 2,
  default che ignora l'ID —, `finish()`); `ConversationThinkingStream` :69+
  (ha ora entrambi i consume); `QwenConversationPromptRenderer` (3.6) in coda.
- `Qwen4ConversationPromptRenderer.swift` (nuovo, passo 2):
  `Qwen4ConversationPromptRenderer(tokenizer:reasoningEffort:)` (default
  `.high`) renderizza con `Qwen4ChatFormat`; `Qwen4ConversationDecoderAdapter`
  adotta `Qwen4AssistantDecoder` (ID-driven), semina THINK + /THINK se `off`,
  tail col sentinello `-1`; tool call → errore chiuso via lo stream.
- Qwen4 da S10/S11/S24 (`Tokenization/Qwen4/`): `Qwen4ChatFormat.encode`
  (`Qwen4ChatFormat.swift:71`), `encodeTextContinuation(userContent:...)` :357;
  `Qwen4ReasoningEffort`/`Qwen4ChatOptions` in `Qwen4ChatTypes.swift`;
  `Qwen4AssistantDecoder.consume(tokenID:delta:)` :68, `finish()` :139.

## Interruttore, effort e indicatore "Thinking…"
- `AppModel.swift`: `thinkingEnabled` :132, `savedThinkingEnabled` :63,
  `qwen4ReasoningEffort` :143 (default `.high`) + `savedQwen4ReasoningEffort`
  :146 (carico init :415, save/restore al cambio variante :1304–1305),
  reload al cambio variante :1285–1295, `isThinking` :179 (alimentato
  dall'evento `.thinking`), `isThinkingControlAvailable` :1596 (solo
  `.qwen36`), `isReasoningEffortControlAvailable` :1613 (solo `.qwen4`,
  passo 3), request :3368–3385 (`enableThinking`/`reasoningBudgetTokens`
  solo se il controllo Qwen3.6 è disponibile; `reasoningEffort` solo per
  `.qwen4`), `currentSettings()` :2700–2726 (il loop riscrive anche
  `setReasoningEffort`).
- UI: `Mac/Diagnostics/InspectorView.swift:440–490` — `Toggle("Thinking",
  isOn: $model.thinkingEnabled)` + slot depth sotto
  `if model.isThinkingControlAvailable`; `else if
  model.isReasoningEffortControlAvailable` :466 — `Picker("Reasoning
  effort", selection: $model.qwen4ReasoningEffort)` (id
  `inspector.reasoningEffort`, `AccessibilityID.swift:117`), nessun depth
  per Qwen4; `Core/State/AppPresentationState.swift:193` — label
  `"Thinking…"` / `"Generating"` da `isThinking`.
- `MacAppSettings.swift`: `thinkingEnabledQwen4` :70,
  `reasoningEffortQwen4: String?` :82 (raw name, additiva), `reasoningEffort(for:)`
  :430 (assente/nome sconosciuto → `.high`), `setReasoningEffort(_:for:)` :441
  (`.high` memorizzato come assenza), decode :306; `thinkingEnabled(for:)`/`setThinkingEnabled` invariati.

## Protocollo di decodifica
- `TurboFieldfareDecodeProtocol/DecodeProtocol.swift`: `DecodeGenerationRequest`
  :86 (`enableThinking` :123, `reasoningBudgetTokens` :130,
  `reasoningEffort: String?` :137 — raw name, absent = oggi; Codable
  sintetizzato, `decodeIfPresent`); `DecodeRestoreConversationRequest` :207.
  Il target non dipende da `TurboFieldfare`: il campo è una String.
- Pass-through: `DecodeServiceInferenceClient.swift:251` (`rawValue`),
  `DecodeService/Entry.swift:325–354` (parse fail-closed →
  `DecodeServiceError.invalidReasoningEffort` :11/:329);
  `AppGenerationRequest.swift:46` `reasoningEffort: Qwen4ReasoningEffort?` (+ init :64).

## Cronologia e variante (verificata al passo 4)
- `Core/History/ConversationRecord.swift:196` `thinking: String?` (init :222):
  nessun writer né reader per nessuna famiglia (campo di formato dal 4c6db1e)
  — Qwen4 percorre lo stesso percorso, cioè nessuno.
- `Core/State/AppModelHistory.swift:525–560`: continuabilità via
  `ConversationContinuability.evaluate` keyed sul `modelID` del manifest;
  `recordedOtherVariant(of:)` via `variant(forRepoID:)`. Verificato: il
  manifest Qwen4 porta `modelID` = `qwen4.repoID`
  (`mlx-community/Qwen4-35B-A3B-4bit-text`) e l'hash pinnato;
  `forModelDirectory` è family-aware (D2) e `detectVariant` mappa l'hash;
  la sidebar dice «recorded with Qwen4» via `shortLabel`.
- `Core/Installation/AppModelVariant.swift`: `case .qwen4` esiste (catalogo S27),
  `defaultSampling(reasoningEffort:)` :110–121 (aggancio S27 per lo step 3;
  `MacAppSettings.setSampling` confronta coi default di famiglia — rileggere la
  regola «a default l'override sparisce» contro l'effort corrente),
  `isExpertPrefetchAvailable` false per `.qwen4` :132–134.
- `TurboFieldfareDecodeService/DecodeLoadAdmission.swift:36–80`: ceiling per
  famiglia dal manifest (D13), Qwen4 già gestito.

## Dove Qwen4 deve entrare (riepilogo)
- Passi 2 (3a54a92) e 3 (fce0e96), fatti: vedi le sezioni sopra e il report
  per i dettagli (renderer/adattatore in `Runtime/Generation/`, campo
  `reasoningEffort` sul wire e pickers/impostazioni per `.qwen4`). Non fatto
  (scelta documentata): la lega effort→default di campionamento.
- Passo 4 (fatto, 43797a6): nessun codice cambiato, meccanismo già generico
  (vedi «Cronologia e variante» sopra). Test:
  `CrossFamilyHistoryContinuabilityTests` esteso (identità + 6 coppie).
- Passo 5: suite completa con `bg.sh start S28-full Scripts/test.sh` +
  `bg.sh wait S28-full`; Ruby con `LC_ALL=en_US.UTF-8`:
  `check_swiftui_macros.rb --self-test` e `swift_macro_probe_test.rb`;
  `Scripts/build_app.sh`; controllo 2.3; report: prove manuali per l'utente
  (chat multi-turno, effort off/low/high/xhigh, cronologia). Fallimenti
  attesi, solo da elencare (environmentali/baseline): i 4 di S1 (locale) più
  `sectionsAreOrderedNewestFirstWithinAndBetween` tra mezzanotte e le 01:00
  locali («earlier = now−1h» cade sul giorno prima).