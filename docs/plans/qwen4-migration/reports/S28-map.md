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
- `promptRenderer(family:tokenizer:enableThinking:)` :600 — ramo `.qwen4Moe`
  :621 costruisce `Qwen4ConversationPromptRenderer(tokenizer:reasoningEffort:)`
  con `enableThinking ? .high : .off` (pontino fino al passo 3).
- `reasoningBudget(for:tokenizer:)` :647 — nil per Qwen4 (D11). Non toccare.
- `run(request:...)` :1005 — `turnRenderer` :1043: se `request.enableThinking
  == false` ricostruisce il renderer con `enableThinking: false`, altrimenti usa
  quello di sessione. Passo 3: l'effort della richiesta deve selezionare il
  renderer qui (ramo Qwen4).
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

## Interruttore e indicatore "Thinking…"
- `AppModel.swift`: `thinkingEnabled` :132, `savedThinkingEnabled` :63, reload al
  cambio variante :1285–1286, `isThinking` :179 (alimentato dall'evento
  `.thinking`, `RealInferenceClient.swift:1075–1076`), `isThinkingControlAvailable`
  :1589–1591 (oggi solo `.qwen36`), request :3335–3348 (`enableThinking` e
  `reasoningBudgetTokens` inviati solo se il controllo è disponibile),
  `currentSettings()` :2680–2695.
- UI: `Mac/Diagnostics/InspectorView.swift:438–455` — `Toggle("Thinking",
  isOn: $model.thinkingEnabled)` + slot ragionamento (depth) sotto
  `if model.isThinkingControlAvailable`; `Core/State/AppPresentationState.swift:193`
  — label `"Thinking…"` / `"Generating"` da `isThinking`.
- `MacAppSettings.swift`: `thinkingEnabledQwen4` :70 (chiave additiva già presente),
  `thinkingEnabled(for:)` :366–371, `setThinkingEnabled(_:for:)` :378–383.

## Protocollo di decodifica
- `TurboFieldfareDecodeProtocol/DecodeProtocol.swift`: `DecodeGenerationRequest`
  :86–160 (`enableThinking` :123, `reasoningBudgetTokens` :130, init :132);
  `DecodeRestoreConversationRequest` :199–208 (replay token/immagini al restore).
  Passo 3: campo opzionale `reasoningEffort` (assente = oggi).
- Pass-through: `DecodeServiceInferenceClient.swift:249–250` (app → request) e
  `DecodeService/Entry.swift:320–340` (request → `AppGenerationRequest`,
  `enableThinking` :339, `reasoningBudgetTokens` :340).
- `AppGenerationRequest.swift:38` `enableThinking: Bool?` (+ init :58).

## Cronologia e variante
- `Core/History/ConversationRecord.swift:196` `thinking: String?` (init :222).
- `Core/State/AppModelHistory.swift:525–560`: continuabilità via
  `ConversationContinuability.evaluate(meta:currentContext:identity:)` keyed sul
  `modelID` del manifest; `recordedOtherVariant(of:)` via
  `AppModelVariant.variant(forRepoID:)`. Meccanismo già generico: Qwen4 entra se
  il suo `modelID` (`mlx-community/Qwen4-35B-A3B-4bit-text`) mappa la variante.
- `Core/Installation/AppModelVariant.swift`: `case .qwen4` esiste (catalogo S27),
  `defaultSampling(reasoningEffort:)` :110–121 (aggancio S27 per lo step 3;
  `MacAppSettings.setSampling` confronta coi default di famiglia — rileggere la
  regola «a default l'override sparisce» contro l'effort corrente),
  `isExpertPrefetchAvailable` false per `.qwen4` :132–134.
- `TurboFieldfareDecodeService/DecodeLoadAdmission.swift:36–80`: ceiling per
  famiglia dal manifest (D13), Qwen4 già gestito.
- Default campionamento per effort: `Runtime/Generation/FamilySamplingDefaults.swift:27–33`.

## Dove Qwen4 deve entrare (riepilogo)
- Passo 2 (fatto, 3a54a92): `family(of:)`, rami `.qwen4Moe` di `loadTokenizer`
  e `promptRenderer`, `Qwen4ConversationPromptRenderer` + adattatore decoder
  in `Runtime/Generation/`, ID passato nei due loop; D7 coperto dai
  meccanismi generici. Pontino: `promptRenderer` mappa `enableThinking`
  su `.off`/`.high` finché il passo 3 non porta l'effort nativo.
- Passo 3: `reasoningEffort` opzionale in `DecodeGenerationRequest` +
  pass-through nei due client + `AppGenerationRequest`; effort picker in
  InspectorView al posto del Toggle per Qwen4 (`isThinkingControlAvailable`
  :1589 oggi solo `.qwen36`); chiave settings additiva (schema:
  `thinkingEnabledQwen4` :70); `turnRenderer` in `run` (:1043) selezionato
  dall'effort — il renderer Qwen4 lo accetta già
  (`Qwen4ConversationPromptRenderer(tokenizer:reasoningEffort:)`); ricordare
  `AppModelVariant.defaultSampling(reasoningEffort:)` e la regola
  «a default l'override sparisce» di `MacAppSettings.setSampling`.
- Passo 4: verifica che history/continuabilità usino il `modelID` Qwen4 (git
  per il resto invariato); test.