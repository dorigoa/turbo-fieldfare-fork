# Riassunto delle sessioni di lavoro su TurboFieldfare

Aggiornato al 2026-12-14. Serve a dare a una nuova sessione di Claude il
contesto per fare debug sul prodotto o aggiungere funzioni. Copre le sei
sessioni interattive dall'8 novembre al 13 dicembre 2026, più il merge di
Qwen4 in `main` del 14 dicembre.

Per partire, in una nuova sessione aperta in questa cartella:

> Leggi `docs/RIASSUNTO_SESSIONI.md` e `AGENTS.md`, poi aiutami con: …

Le note di memoria di Claude per questo progetto si caricano da sole. I
dettagli vanno cercati nei piani e nei report indicati più sotto: le
spiegazioni di ogni costante stanno lì.

## Stato al 14 dicembre

| Cosa | Stato |
| --- | --- |
| Repository | `dorigoa/turbo-fieldfare-fork` su GitHub, fork di `drumih/turbo-fieldfare` |
| `main` (= `origin/main`) | `ee55371`: Gemma 4 (QAT 4-bit di default, 8-bit), Qwen3.6, **Qwen4**, app, server; tag `1.0.0` (`28edad2`, 15 novembre) |
| `qwen4-support` | **unito in `main`** il 14 dicembre: merge `--no-ff` `ee55371`, albero identico alla punta del branch (`9ae4e95`), nessun conflitto. Branch cancellato in locale e su `origin` |
| Branch | nessuno oltre a `main`. Anche `fix-qwen-chat-history` è stato cancellato il 14 dicembre, era già tutto in `main` |
| Mac di prova | Mac16,9 (M4 Max), 36 GB, macOS 27.2.1, Swift 6.4.2 |
| Modelli in `scratch/` | **nessuno**: il 14 dicembre la cartella conteneva solo `.DS_Store` (vedi [Trappole note](#trappole-note)) |
| Modelli in `/Volumes/Home/TurboFieldFareModel/` | `gemma4.gturbo`, `gemma4-8bit.gturbo`, `qwen36.gturbo`; **nessun Qwen4**. Il 14 dicembre la shell li ha letti (`head -c 1 .../manifest.json` dà `{`) |
| Qwen4 su disco | **assente**: va reinstallato (31,3 GB) per qualsiasi prova da CLI, server o test |

Le due cose in corso quando è nato questo file sono chiuse: hai provato l'app
con Qwen4 (solo chat) e sei soddisfatto, anche della velocità di generazione
vista l'architettura che legge gli expert da SSD; le modifiche per far partire i
test di velocità solo su richiesta sono committate (`11628b5`). I problemi che
troverai nelle sessioni di coding con agente li riporterai per il debug.

## Le sei sessioni

### 1. Supporto Qwen3.6 (8–14 novembre)

**Richiesta.** Un piano a sezioni S1, S2, … da far eseguire in fila a Claude
CLI collegato a un LLM locale, per aggiungere Qwen3.6-35B-A3B a un runtime che
allora faceva solo Gemma 4.

**Come è andata.**
- Il piano sta in [qwen-migration-plan.md](plans/qwen-migration-plan.md): 27
  sezioni, report in [qwen-migration/reports/](plans/qwen-migration/reports/),
  runner `docs/plans/qwen-migration/run-sections.sh`.
- Il runner ha dato problemi con gli LLM locali: Qwen3.8-Flash-Next su Strata,
  poi llama-server con Qwen3.8-27B, con blocchi, NaN e saturazione della cache.
  Alcune sezioni sono state spezzate. S19, S23 e la chiusura di S27 le ho
  completate io, su tua richiesta.
- Il risultato è Qwen3.6 4-bit in CLI, server e app. È arrivato con la PR #1
  dal branch `qwen-support`, unita in `main` (`bd305ad`).

**A fine sessione.**
- Il caos nell'output con il ragionamento attivo ("Ciao, chi sei tu?") si
  risolveva spegnendo il ragionamento. Per questo è stata aggiunta la
  profondità del ragionamento di Qwen3.6, un tetto di token in decode: Low 256,
  Medium 1024, High 4096, Unbounded.
- "Variant" è diventato "Model", e l'etichetta del modello ora si aggiorna
  subito.

**Misura da ricordare.** La memoria non-KV di Qwen3.6 è fissata a 1,75 GiB. Il
metodo è nel report S27 di quel piano, da leggere per primo.

### 2. App, QAT, release 1.0.0 e server (15–16 novembre)

**App.**
- Nella barra laterale: Select / Select All / Delete per cancellare più chat
  insieme (`ConversationSidebarView.swift`, `AppModelHistory.deleteConversations`).
- Nomi dei modelli espliciti: Gemma-4-26B-4bit-QAT, Gemma-4-26B-8bit,
  Qwen3.6-35B-A3B.

**Modelli.** `--variant int4` ora è Gemma 4 **QAT**
(`mlx-community/gemma-4-26B-A4B-it-qat-4bit`), con il pacchetto immagini preso
dallo stesso repository (`VisionCompanionSource`).

**Release.**
- Merge di upstream con #187 (lettura anticipata degli expert) e #201: `4cdb5e2`.
- Tag `1.0.0` con una GitHub Release; i branch sono stati puliti.

**Server, con i suoi commit:**

| Funzione | Commit |
| --- | --- |
| `--host` | `c1c7249` |
| `GET /metrics` in formato Prometheus | `cccd696`, `e7880de` |
| errori che nominano il campo sbagliato, log su stdout | `df49838` |
| riga di velocità ogni 3 s durante la generazione | `2b5ad68` |
| `--accept-any-model` (accetta qualsiasi nome di modello, come il `default_model` di llama-server) | `d4731df` |
| API Anthropic Messages, per usare Claude Code | `1494cdd` |
| turni `role:"system"` che Claude Code inserisce a metà conversazione | `0d5c38b` |
| avanzamento del prefill a ogni blocco | `118fa68` |

**Altre conclusioni.**
- MTP con Qwen3.6: non si fa.
- Il "loop" visto con Claude Code era un prefill a freddo di circa 4.600 token
  a 47 tok/s, cioè 98 s. Il turno successivo riusa la cache.

### 3. Velocità e "garbage" di Qwen3.6 (18–20 novembre)

**Correzioni, tutte in `main`:**
- Il decode rallentava con il contesto perché l'attention di Qwen3.6 era
  seriale sulle posizioni. L'attention split-KV (`1230d2f`, branch
  `fix-qwen-chat-history`) la porta da 388 ms a 4,5 ms per token a 32K (solo
  kernel).
- Un Top-K diverso da 64 passava per un sampler lento: 12 ms per token a
  top-k 20. Ora usa il percorso veloce (`c595a40`).
- Con Qwen le chat non venivano salvate: corretto in `dc1faad`.
- Su tua decisione, la soglia dei logits chunked-vs-decode del prompt p4 è
  0,997 (`91a8019`).

**Velocità.** Protocollo `--no-thinking`: 31,0 / 33,1 / 32,2 tok/s, prima
27,7 / 25,1 / 14,2.

**Il "garbage" nel ragionamento dopo qualche migliaio di token.**
- Non si è mai riprodotto con il CLI. Era comparso usando Claude Code
  attraverso il server.
- È sparito dopo che hai ridotto prompt di sistema e strumenti di Claude Code.
  Però la riduzione è arrivata insieme ai nuovi kernel, quindi la causa non è
  attribuita.

### 4. `/props` e `/slots` per i client di llama-server (23 novembre)

`e052957` aggiunge `GET /props` e `GET /slots` nella forma di llama.cpp:
- `/slots` ha un solo slot, perché la generazione è serializzata;
- `?fail_on_no_slot=1` risponde 503 quando lo slot è occupato;
- le varianti `POST` non sono supportate.

Documentazione: [OPENAI_SERVER.md](OPENAI_SERVER.md#llama-server-props-and-slots).

### 5. Upstream #187 e #203, prefetch nell'app (30 novembre)

- **#187** era già in `main` (merge `4cdb5e2`).
- **#203** è stata portata come patch (`bd7bb05`): il parser delle chiamate
  agli strumenti di Gemma.
  - Il testo tra i delimitatori nativi ora resta letterale, e le stringhe JSON
    con caratteri di controllo grezzi vengono rifiutate.
  - **Non è stata provata con il modello vero.** Sintomo da guardare: `\n`
    scritti alla lettera negli argomenti degli strumenti. Partire da
    `Sources/TurboFieldfare/Tokenization/GemmaToolCallParser.swift`.
- **Prefetch degli expert.** È attivo di default nell'app e resta spento in
  CLI e server (`c7e06d5`). Sull'M4 Max guadagna 1,7–3,3%; su un M5 Pro da 24
  GB perde 3–12%. Qwen non ha la lettura anticipata, quindi per Qwen è spento.
- **Upstream.**
  - #188 era ancora aperta.
  - `f24e5985` non è un antenato di `main`, quindi il prossimo merge da
    upstream ritroverà gli stessi hunk di #203.

### 6. Supporto Qwen4 (9–13 dicembre)

**Il piano.**
- [qwen4-migration-plan.md](plans/qwen4-migration-plan.md), 30 sezioni. La
  Parte 3 è il riferimento tecnico; ci sono anche le decisioni U1–U9 e le
  soglie di correttezza C8.
- Report in [qwen4-migration/reports/](plans/qwen4-migration/reports/).
- Runner: `docs/plans/qwen4-migration/run-sections.sh --llm strata SNN`, che
  esegue Claude CLI con il profilo `~/.claude/ubuntuhost-local-qwen4.json`.

**Il modello**, in breve (dettagli in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md)):
- 40 layer, di cui 10 di attention (3, 7, …, 39).
- Attention sparsa con un indexer: 4 teste da 128, compressione 4, budget di
  2.048 posizioni.
- Hyper-connection.
- Tabella n-gram da 11,5 GB, che resta su SSD: 16 letture da 72 B per token.
  Anche gli expert restano su SSD.
- Circa 1,5 GiB di pesi residenti; la KV è FP16 in RAM.

**Interventi diretti di Claude, oltre al runner.**
- S22: prefill deterministico e snapshot/rewind.
- La race del top-K del router (`b395628`).
- Il merge dell'indexer, che girava su un solo thread (`b10846b`): il decode a
  32K passa da 0,365 a 24,7 tok/s.
- Correzioni delle schede, su tua decisione:
  - le passkey da S23 a S25;
  - i file Repack nel perimetro di S27;
  - i passi 4 e 5 di S30 affidati a te.

**Velocità misurate in S29** (build release):

| Contesto | Decode | Prefill |
| --- | --- | --- |
| corto | 23,2 tok/s | — |
| 8K | — | 75,1 tok/s |
| 32K | 24,1 tok/s | 74,0 tok/s |
| 128K | 21,7 tok/s | 71,5 tok/s |

- Il 91–95% del prefill va nelle moltiplicazioni matrice-vettore (`gemv`).
- Prefill previsto: 262K circa 1,1 h, 524K circa 2,35 h, 1M circa 5,5 h.

**S30, validazione.**
- Correttezza: le soglie C8 tengono.
- Gemma è identica a `main` byte per byte.
- Qwen3.6 è giudicata dal codice invariato rispetto a `main` (tua decisione).
- La memoria non-KV di Qwen4 è misurata a 2,5 GiB (`qwen4Measured` in
  `ContextAdmission.swift`).
- Documentazione aggiornata.
- Il limite GPU di questo Mac è 27,26 GB, quindi il contesto massimo qui è
  975.894 token: **1M non è ammesso su un Mac da 36 GB**.

**Dove si usa Qwen4.**
- **CLI:** `Sources/TurboFieldfareCLI/Run+Qwen4.swift`.
- **Server:** `ServerQwen4Chat.swift`, dettagli in
  [OPENAI_SERVER.md](OPENAI_SERVER.md#qwen4).
  - `reasoning_effort` va da `none` a `xhigh`, con default `high`.
  - Sampling di default: 1.0 / 20 / 0.95, e 0.7 / 20 / 0.80 con `none`.
  - `--max-context` ammette anche 524288 e 1048576.
  - Strumenti e riuso del prompt (solo come continuazione) funzionano come per
    Qwen3.6.
- **App:**
  - Qwen4 si può scegliere e installare;
  - i contesti 512K e 1M compaiono solo con Qwen4;
  - c'è la scelta del livello di ragionamento;
  - le immagini vengono rifiutate con "not available for this model".

## Decisioni tue che valgono ancora

- **Qwen3.6 non è più prioritario** (12 dicembre) ma **il suo supporto resta nel
  codice** (14 dicembre), per eventuali sessioni di confronto con Qwen4: niente
  lavori su Qwen3.6 e nessuna rimozione, nemmeno come pulizia dopo il merge. La
  race del router di Qwen3.6 resta non corretta di proposito.
- **Il merge di `qwen4-support` in `main`** è stato fatto il 14 dicembre, dopo le
  tue prove in chat (`ee55371`).
- **Passkey lunghe e benchmark di S30** li fai tu; i comandi sono nel
  [report S30](plans/qwen4-migration/reports/S30.md).
- **Regressione di Qwen3.6:** si giudica dal codice invariato, non dal confronto
  byte per byte (13 dicembre).
- **Prefetch degli expert:** acceso di default nell'app, spento in CLI e server.
- **Server:** resta su `127.0.0.1` salvo un `--host` esplicito.
- **MTP con Qwen3.6:** no.

## Cose aperte

1. **Le tue prove dopo S30.** La chat con Qwen4 è andata bene e il merge è
   fatto. Restano:
   - Passkey a 262K e 524K.
   - Benchmark di Qwen4 e Gemma, poi `docs/BENCHMARKS.md` da aggiornare.
   - Le sessioni di coding con agente, da cui riportare eventuali problemi.
2. **Test di velocità solo su richiesta: committati, gate provato a metà**
   (`11628b5`, spinto).
   - File toccati: `Tests/TurboFieldfare/Core/Runtime/Qwen4/Qwen4PerformanceBaselineTests.swift`,
     `README.md` (sezione "Test and contribute") e il report S29.
   - La suite parte solo con `TURBO_FIELDFARE_QWEN4_SPEED_TESTS=1`. Senza la
     variabile, una suite completa con Qwen4 presente torna a circa un'ora,
     invece di 3,9 ore.
   - Verificato il 14 dicembre: `swift build --build-tests` passa (0 errori) e
     `Scripts/test.sh --filter Qwen4PerformanceBaselineTests` salta la suite e
     i suoi 8 test.
   - **Non** verificato: la suite ha due condizioni, `Qwen4TestResources.hasModel`
     e la variabile. Senza Qwen4 su disco si salta già per il modello mancante,
     quindi che con la variabile parta `gpuTimestampsAreAvailable` resta da
     provare quando il modello sarà installato.
3. **Opzione 1M nell'app.** Su un Mac da 32–36 GB il controllo sulla RAM la
   accetta, il limite della GPU no. Da verificare che compaia disattivata con
   il motivo, e non che fallisca al caricamento.
4. **Commenti di `AppModelVariantTests`.** Citano ancora i byte minimi
   calcolati con la vecchia stima di 2 GiB (nota in S30).
5. **Qwen3.6.**
   - L'output greedy non è deterministico, anche su `main`. Causa probabile, non
     provata su quei prompt: la race del router, che scatta nei blocchi di
     prefill da 256 righe.
   - Il garbage nel ragionamento via Claude Code non è mai stato attribuito.
6. **Upstream.**
   - #203 non è stata provata con il modello vero.
   - #188 era aperta.
   - Il prossimo merge ritroverà gli hunk di #203.
7. **Runner dei piani.** Il prompt di ripresa dice sempre "il problema è stato
   risolto", e l'agente lo ha letto come una tua approvazione (S21, S30). Se si
   riusa il runner, scrivi la decisione nel report prima di rilanciare.
8. **Tre test di `TurboFieldfareMacPresentationTests` falliscono sempre** per il
   formato dei numeri della locale it_CH. È una baseline nota, non una
   regressione.

## Trappole note

- **Provare un modello leggendo un byte del manifest**
  (`head -c 1 scratch/qwen4.gturbo/manifest.json` deve dare `{`), non
  controllando che la cartella esista. A novembre `scratch/` si è svuotato da
  solo più volte, e il 14 dicembre era di nuovo vuota: i modelli che usa l'app
  stanno in `/Volumes/Home/TurboFieldFareModel/`.
- **`/Volumes/Home/TurboFieldFareModel/`**: a novembre era negata alle shell e i
  modelli andavano copiati con il Finder (un link simbolico non bastava). Il 14
  dicembre una shell l'ha elencata e ne ha letto un manifest senza problemi:
  provare prima di dare per scontato il divieto.
- **Una sessione avviata da un'altra lavora nello stesso checkout**, se non si
  chiede un worktree.
- **Un solo processo con il modello alla volta** (AGENTS.md): app, servizio di
  decode, CLI, server o test.
- **Controlli Ruby con `LC_ALL=en_US.UTF-8`**, per esempio
  `ruby Scripts/check_markdown_links.rb`.
- **Nominare una causa solo dopo averla riprodotta o misurata.** Un campione
  solo non è una misura.

## Dove guardare

| Argomento | Dove |
| --- | --- |
| Regole e comandi | [AGENTS.md](../AGENTS.md), [README.md](../README.md) |
| Server (Qwen4, Anthropic, metrics, props/slots, log) | [OPENAI_SERVER.md](OPENAI_SERVER.md) |
| Opzioni di runtime | [RUNTIME_CONTROLS.md](RUNTIME_CONTROLS.md) |
| Architettura | [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) |
| Benchmark | [BENCHMARKS.md](BENCHMARKS.md), protocollo in [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md) |
| Perché Qwen3.6 è fatto così | [piano](plans/qwen-migration-plan.md) e report, prima S27 |
| Perché Qwen4 è fatto così | [piano](plans/qwen4-migration-plan.md) e report, prima S29 e S30 |

Codice, per area:

| Area | File |
| --- | --- |
| Qwen4: runner, admission GPU, profiler | `Sources/TurboFieldfare/Runtime/Inference/Qwen4/` |
| Qwen4: kernel | `Sources/TurboFieldfare/Kernels/Qwen4/`, `Sources/TurboFieldfare/Metal/Qwen4/` |
| Qwen4: tokenizer, formato chat, parser | `Sources/TurboFieldfare/Tokenization/Qwen4/` |
| Qwen4: KV cache, snapshot | `Sources/TurboFieldfare/Runtime/KVCache/Qwen4/Qwen4Cache.swift` |
| Qwen4: n-gram su SSD | `Sources/TurboFieldfare/Infrastructure/Streaming/Qwen4/` |
| Qwen4: installer | `Sources/TurboFieldfareRepack/Core/` (`Qwen4RepackMap.swift`, `ArchInfoQwen4.swift`, `Qwen4NgramWriter.swift`) |
| Qwen3.6 | `Sources/TurboFieldfare/Runtime/Inference/Qwen/`, `Kernels/Qwen/`, `Metal/Qwen/`, `Tokenization/Qwen/` |
| Gemma | `Sources/TurboFieldfare/Runtime/Inference/RealForwardRunner.swift`, `Tokenization/GemmaToolCallParser.swift` |
| Ammissione e memoria | `Sources/TurboFieldfare/Runtime/Configuration/ContextAdmission.swift` |
| Catalogo dei modelli | `Sources/TurboFieldfareRepack/Core/Remote/SupportedModelVariant.swift` |
| Server | `Sources/TurboFieldfareServer/Core/` (`ServerInference.swift`, `ServerQwen4Chat.swift`, `AnthropicMessages.swift`, `LlamaServerProperties.swift`, `ServerMetrics.swift`) |
| App | `Sources/TurboFieldfareApp/` (`Core/Installation/AppModelVariant.swift`, `Core/Configuration/MacAppSettings.swift`, `Mac/History/ConversationSidebarView.swift`, `Mac/Diagnostics/InspectorView.swift`) |

## Comandi utili

Le regole prima di un run con il modello sono in AGENTS.md: disco, `memory_pressure -Q`, il byte del manifest e nessun altro processo con il modello.

```bash
swift build -c release
```

```bash
.build/release/TurboFieldfareCLI --model scratch/qwen4.gturbo --prompt "The capital of France is" --max-new 64
```

```bash
.build/release/TurboFieldfareServer --model scratch/qwen4.gturbo --port 8080 --max-context 32768
```

```bash
Scripts/test.sh
```

```bash
Scripts/build_app.sh
```

Per installare Qwen4 (31,3 GB da scaricare, solo se serve davvero):

```bash
swift run -c release TurboFieldfareRepack --variant qwen4 --output scratch/qwen4.gturbo
```
