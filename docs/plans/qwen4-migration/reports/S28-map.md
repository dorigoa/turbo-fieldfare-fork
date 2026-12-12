# S28 — Mappa del codice (sostituisce la rilettura dei file grandi)

Flusso: App (`TurboFieldfareMacApp.swift:110` usa `DecodeServiceInferenceClient`)
→ socket Unix → `TurboFieldfareDecodeService/Entry.swift:55` (`RealInferenceClient()`)
→ `MultimodalConversation`. L'app non carica mai un modello in-process.

## Caricamento — `Sources/TurboFieldfareApp/Core/Inference/RealInferenceClient.swift`
- `family(of manifest:)` :584–587 — mappa `modelFamily`; oggi solo
  `qwen35Moe`, ogni altro valore → `.gemma4`. Qwen4 (`qwen4_moe`) deve entrare qui.
- Load :450–533 — `LanguageModelRunnerFactory.make` :490 (ramo `.qwen4Moe` già
  presente in `Runtime/Inference/LanguageModelRunnerFactory.swift:40–41` →
  `Qwen4ForwardRunner`; `loadTokenizer(family:)` :55–56 → `Qwen4Tokenizer.load`),
  poi `Self.promptRenderer(family:tokenizer:)` :495 e `promptRenderer =` :532.
- `loadTokenizer(family:for:)` :553–580 — switch su famiglia; `.qwen4Moe` :574–578
  fallisce chiuso («Qwen4 support is not available in this build yet»). Ramo da
  scrivere: attendersi `Qwen4Tokenizer`.
- `promptRenderer(family:tokenizer:enableThinking:)` :598–627 — `.qwen35Moe`
  :609–619 costruisce `QwenConversationPromptRenderer(tokenizer:enableThinking:)`;
  `.qwen4Moe` :622–625 fallisce chiuso. Ramo da scrivere per Qwen4.
- `reasoningBudget(for:tokenizer:)` :636–643 — ritorna nil se il tokenizer non è
  `QwenTokenizer`: per Qwen4 è già nil (D11, nessun `ReasoningDepth`). Non toccare.
- `run(request:...)` :985+ — `turnRenderer` :1022–1033: se `request.enableThinking
  == false` ricostruisce il renderer con `enableThinking: false`, altrimenti usa
  quello di sessione. Per Qwen4 l'effort deve selezionare il renderer qui.
- `runConversationTurn` :890–985 — `conversationForTurn(request)` :859–889 crea
  `MultimodalConversation(model:context:renderer:tokenizer:runner:scratch:...)`
  :880; `await conversation.setPromptRenderer(renderer)` :911 prima di codificare;
  `conversation.send(parts:images:config:prefillConfig:reasoningBudget:
  checkCancellation:shouldStop:onThinking:onProgress:)` :936–948.
-Guard immagini D12 :702 e :903 (`loadedFamily == .gemma4`): Qwen4 già rifiutato.

## Conversazione — `Sources/TurboFieldfare/Runtime/Generation/`
- `MultimodalConversation.swift`: `setPromptRenderer(_:)` :400; `send(...)`
  pubblico :515–533 (passa `reasoningBudget`, `onThinking`); interno :559+;
  `ConversationThinkingStream` :625.
- D7 `rewind`: `MultimodalConversationKVRecovery.restoreAfterFailure` :185–207 e
  `trimHiddenStopTokens` :209–239 propagano `QwenRewindError.rewindUnsupported`;
  i catch a :722 e :767 ricostruiscono il KV dai token registrati (prefill
  completo). `Qwen4ForwardRunner.rewind(to:)`
  (`Runtime/Inference/Qwen4/Qwen4ForwardRunner.swift:2905–2909`) lancia lo stesso
  `QwenRewindError`: il percorso Qwen4 entra già dentro questi meccanismi generici.
- `ConversationPromptRenderer.swift`: protocollo :13–25
  (`firstTurnTokens(text:)`, `continuationTokens(userText:)`,
  `makeAssistantDecoder()`); `ConversationAssistantDecoder` :39–48 (stream a
  frammenti stringa: `onReasoning`, `consume(_ fragment:)`, `finish()`);
  `ConversationThinkingStream` :57+; `QwenConversationPromptRenderer` :164–196
  (decoder `QwenAssistantDecoder(allowedTools: [], insideReasoning:)`).
- Qwen4 da S10/S11/S24 (`Tokenization/Qwen4/`): `Qwen4ChatFormat.encode`
  (`Qwen4ChatFormat.swift:71`), `tokenIDs(for:)` :78,
  `encodeTextContinuation(userContent:...)` :357 (continuazioni S11);
  `Qwen4ReasoningEffort`/`Qwen4ChatOptions` in `Qwen4ChatTypes.swift`;
  `Qwen4AssistantDecoder` (`Qwen4AssistantDecoder.swift`) è guidato dagli ID:
  `consume(tokenID: Int32, delta: String)` :68, `finish()` :139, init :59 —
  serve un adattatore al protocollo a stringhe, con il THINK mai nel contenuto
  visibile (D11). Server reference: `ServerInference.swift:1248–1251`.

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
- Passo 2: `family(of:)` :584; ramo `.qwen4Moe` in `loadTokenizer` e
  `promptRenderer` (nuovo `Qwen4ConversationPromptRenderer` in
  `Runtime/Generation/`, rami per famiglia ammessi dalla scheda); adattatore
  decoder Qwen4→stringhe; D7 già coperto dai meccanismi generici.
- Passo 3: `reasoningEffort` opzionale in `DecodeGenerationRequest` +
  pass-through nei due client + `AppGenerationRequest`; effort picker in
  InspectorView al posto del Toggle per Qwen4; chiave settings additiva;
  `turnRenderer` in `run` selezionato dall'effort.
- Passo 4: verifica che history/continuabilità usino il `modelID` Qwen4 (git
  per il resto invariato); test.