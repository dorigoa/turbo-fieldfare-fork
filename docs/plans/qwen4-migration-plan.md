# Piano: aggiungere Qwen4-35B-A3B a TurboFieldfare

- Versione: 1 (2026-12-09)
- Commit di base analizzato: `c7e06d5` su `main`
- Branch di lavoro: **`qwen4-support`**, uno solo per tutto il piano
- Esecutore: Claude CLI su macOS, agente `reduced`, con il profilo
  `~/.claude/macsutdio-local.json` (llama-server sul Mac Studio) oppure
  `~/.claude/ubuntuhost-local-qwen4.json` (Strata sul PC Ubuntu); vedi 1.2
- Report delle sezioni: `docs/plans/qwen4-migration/reports/SN.md`
- Script di supporto: `docs/plans/qwen4-migration/tools/`
- Piano precedente (Qwen3.6): `docs/plans/qwen-migration-plan.md` e i suoi
  27 report. Questo piano riusa le sue regole, il suo runner e molto del suo
  codice.

## In breve

Oggi TurboFieldfare esegue Gemma 4 26B-A4B (4 e 8 bit) e Qwen3.6-35B-A3B.
Questo piano aggiunge **Qwen4-35B-A3B** (checkpoint MLX a 4 bit, solo testo):
installazione, runtime Metal, tokenizer, formato chat, CLI, server e Mac app,
con contesto fino a **1.048.576 token**. Gemma e Qwen3.6 devono restare
identici, byte per byte e token per token.

Come Qwen3.6, Qwen4 alterna 30 layer Gated DeltaNet e 10 layer di attention, e
ha un MoE con 256 expert piccoli (8 attivi) della **stessa dimensione** di
Qwen3.6: gli expert restano su SSD e si leggono con lo streamer che esiste già.
Il lavoro nuovo sta in sei punti:

1. **Hyper-connection.** Il flusso residuo non è un vettore da 2048 ma 4 copie
   (8192 valori) che ogni blocco mescola con un "Gated Residual" e a cui
   restituisce la sua uscita con 4 pesi. Niente più norme di layer né norma
   finale.
2. **Tabella n-gram (PLE).** Nel layer 1, un embedding letto da 16 tabelle hash
   da circa 10 milioni di righe ciascuna, indicizzate dagli ultimi 2–3 token:
   11,5 GB. **Resta su SSD**, come gli expert: 16 letture da 72 byte per token.
3. **Attention sparsa QSA.** Oltre 2048 token di contesto, un piccolo
   "indexer" sceglie per ogni query 512 blocchi da 4 token; l'attention legge
   solo quelle posizioni (più il blocco corrente). È ciò che rende pratico 1M.
4. **Contesto 1M.** KV FP16 da 20 KiB per token (20,6 GiB a 1M, in RAM),
   chiavi dei blocchi dell'indexer, RoPE precisa fino a 2^20, limiti e
   ammissione per famiglia in CLI, server e app.
5. **Tokenizer e chat nuovi.** Stesso tipo di BPE byte-level, ma la
   tokenizzazione va fatta per segmenti: i token di controllo vengono solo dal
   protocollo, mai dal testo dell'utente. Ragionamento con livelli
   (`off`, `low`, `high`, `xhigh`) e ruolo `tool`.
6. **Dettagli diversi da Qwen3.6:** norma gated del DeltaNet con sigmoide
   (non SiLU), router in BF16, gate dello shared expert a 4 bit.

Il lavoro è diviso in **30 sezioni piccole (S1–S30)**, da eseguire in ordine,
una per sessione di Claude CLI. Ogni sezione finisce con report, commit e push
su `qwen4-support`: la sezione successiva può partire su qualunque Mac.

## Indice

- Parte 1 — Per te: come usare il piano
- Parte 2 — Regole per l'agente
- Parte 3 — Riferimento tecnico
- Parte 4 — Le sezioni S1–S30
- Appendici A–E

## Glossario minimo

| Termine | Significato |
| --- | --- |
| `.gturbo` | La cartella del modello installato nel formato di TurboFieldfare |
| Repack | L'installer: scarica il checkpoint MLX e lo riscrive in `.gturbo` |
| Golden | Risultati di riferimento prodotti da una libreria esterna (Hugging Face, codice di riferimento di Qwen, `mlx-lm`), con cui confrontiamo il nostro codice |
| Hyper-connection | Il flusso residuo a 4 copie (`H`, 4 × 2048) |
| Gated Residual (GR) | Il blocco che da `H` ricava l'ingresso di un mixer o del MoE e i 4 pesi con cui l'uscita torna in `H` |
| PLE / n-gram | L'embedding del layer 1 letto dalle tabelle hash degli ultimi token |
| QSA, indexer | L'attention sparsa: l'indexer dà un punteggio ai blocchi da 4 token passati e sceglie i 512 migliori |
| Chiave di blocco | La chiave dell'indexer di un blocco da 4 token (media delle 4 chiavi grezze, norma, RoPE) |
| Effort | Il livello di ragionamento scritto nel prompt di sistema: `off`, `low`, `high`, `xhigh` |
| Segmento | Un pezzo di prompt tokenizzato da solo: "controllo" (può contenere token speciali) o "dati" (mai) |
| Riferimento CPU | Implementazione Swift semplice e lenta di un kernel, usata nei test per verificare il kernel Metal |

---

# Parte 1 — Per te: come usare il piano

## 1.1 Le sezioni

| Sezione | Cosa fa | Modello reale | Download | Tuo controllo |
| --- | --- | --- | --- | --- |
| S1 | Verifica i fatti del checkpoint, scarica i file di riferimento del tokenizer, registra lo stato dei test | no | metadati, file del tokenizer (~30 MB) | ⛔ |
| S2 | Golden di tokenizer, chat e parser (Python) | no | pacchetti Python | |
| S3 | Contratti: famiglia del modello, manifest, configurazione | no | — | |
| S4 | Catalogo: variante `qwen4` nell'installer | no | — | |
| S5 | Repack 1: lettura di `config.json` e manifest Qwen4 | no | — | |
| S6 | Repack 2: mappa dei tensori, pesi residenti, expert, dry-run | no | metadati | |
| S7 | Repack 3: tabella n-gram su SSD | no | header, pochi KB | |
| S8 | Installazione reale di `qwen4.gturbo` | sì (installa) | ~31,3 GB | |
| S9 | Golden del modello con `mlx-lm` | `mlx-lm` | ~31,3 GB + `mlx-lm` | ⛔ |
| S10 | Tokenizer Qwen4 in Swift | no | — | |
| S11 | Formato chat Qwen4 in Swift | no | — | |
| S12 | Parser del ragionamento e delle tool call | no | — | |
| S13 | Kernel 1: hyper-connection e mixer finale | no | — | |
| S14 | Kernel 2: norma gated sigmoide e router BF16 | no | — | |
| S15 | Kernel 3: RoPE precisa fino a 1M | no | — | |
| S16 | Kernel 4: hash n-gram e blocco PLE | no | — | |
| S17 | Kernel 5: indexer QSA | no | — | |
| S18 | Kernel 6: attention sparsa | no | — | |
| S19 | Lettura della tabella n-gram da SSD | sì (solo letture) | — | |
| S20 | Caricamento del modello e cache Qwen4 | sì (solo caricamento) | — | |
| S21 | Runner: decode token per token | sì | — | ⛔ |
| S22 | Runner: prefill a blocchi, QSA nel prefill, riuso del prefisso | sì | — | |
| S23 | Contesto fino a 1M: ammissione e limiti | sì (test del runner) | — | |
| S24 | Generazione indipendente dal modello | sì (prova breve) | — | |
| S25 | CLI con Qwen4 | sì (prove brevi e prove lunghe) | — | |
| S26 | Server OpenAI/Anthropic con Qwen4 | sì (prova breve) | — | |
| S27 | Mac app 1: catalogo, installazione, memoria, contesto | no | — | |
| S28 | Mac app 2: conversazione e livello di ragionamento | no | — | |
| S29 | Prestazioni di Qwen4 | sì | — | |
| S30 | Validazione finale, misure, benchmark, documentazione | sì | — | ⛔ |

"Modello reale: sì" vuol dire che su quel Mac deve esserci
`scratch/qwen4.gturbo` installato (S8). S9 richiede invece il checkpoint MLX
e almeno 36 GB di RAM: lo script dei golden legge le tabelle n-gram dal disco
(Appendice D), così il picco resta sotto i 24 GB. Le prove lunghe di S25 e S30
richiedono un Mac che le ammetta (3.4: circa 32 GB o più). Il tuo Mac16,9
da 36 GB va bene per tutto. Consiglio: esegui S8, S9, S19–S25, S29 e S30 sullo
stesso Mac.

Spazio su disco: `qwen4.gturbo` 31,3 GB; checkpoint MLX per S9 31,3 GB (lo puoi
cancellare dopo S9); per S30 anche `qwen36.gturbo` (19,6 GB) e
`gemma4.gturbo` (14,6 GB). Picco circa 100 GB.

## 1.2 Preparazione (una volta sola)

1. Metti il piano su GitHub nel branch di lavoro (o chiedi a Claude di farlo):

   ```bash
   git checkout -b qwen4-support main
   git add docs/plans/qwen4-migration-plan.md docs/plans/qwen4-migration/
   git commit -m "Add the Qwen4 migration plan"
   git push -u origin qwen4-support
   ```

   Alla fine `git status` deve essere pulito: ogni sezione lo controlla.
2. Su ogni Mac che userai: clone del fork, macOS 26 o successivo, Swift 6.2 o
   successivo, Python 3 (per S9 serve un Python per cui esistono le wheel di
   `mlx`: 3.10–3.13), chiave SSH per fare push su GitHub. Poi
   `git checkout qwen4-support`.
3. Claude CLI: avvialo dalla radice del repository con il profilo del
   modello che usi, llama-server sul Mac Studio oppure Strata sul PC Ubuntu:

   ```bash
   claude --settings ~/.claude/macsutdio-local.json         # Mac Studio
   claude --settings ~/.claude/ubuntuhost-local-qwen4.json  # Strata sul PC
   ```

   - Usa una **sessione nuova per ogni sezione** (`/clear`, oppure esci e
     rilancia lo stesso comando).
   - Lascia attive le conferme per i comandi non previsti. Non usare
     `--dangerously-skip-permissions`.
4. Anche il runner (1.3) usa questi profili: `--llm mac` (il default)
   sceglie `~/.claude/macsutdio-local.json`, `--llm strata` sceglie
   `~/.claude/ubuntuhost-local-qwen4.json`. All'avvio controlla che il server
   del suo `ANTHROPIC_BASE_URL` risponda; non lo avvia né lo ferma. Su un
   altro Mac copia i profili nella sua `~/.claude/`. Per usare un altro
   profilo lancia il runner con `QWEN_SETTINGS=~/.claude/<profilo>.json`.

## 1.3 Eseguire una sezione

1. Sul Mac scelto:

   ```bash
   git fetch origin && git checkout qwen4-support && git pull --ff-only
   ```

2. Se la sezione richiede il modello reale e su quel Mac manca, vedi 1.5.
3. Avvia Claude CLI e incolla questo prompt, con il numero della sezione al
   posto di `N` (per esempio `S8`):

   ```text
   Esegui la sezione SN del piano docs/plans/qwen4-migration-plan.md.
   Leggi prima AGENTS.md e la Parte 2 del piano e seguile alla lettera; poi
   leggi la scheda SN nella Parte 4 e, della Parte 3, solo ciò che la scheda
   indica. Il piano è lungo: trova le righe di ogni parte con
   grep -n '^# Parte\|^## \|^### S' docs/plans/qwen4-migration-plan.md
   e leggi solo quegli intervalli.
   Lavora solo sul branch qwen4-support e modifica solo i file che la
   scheda permette.
   Dopo ogni passo aggiorna docs/plans/qwen4-migration/reports/SN.md, fai commit
   e push.
   Alla fine segui la Parte 2.9 (report finale, commit, push) e fermati: non
   iniziare la sezione successiva.
   ```

4. Quando l'agente si ferma, apri il report
   `docs/plans/qwen4-migration/reports/SN.md`:
   - `Stato: Completata` → puoi passare alla sezione successiva, anche su un
     altro Mac (dopo i controlli ⛔ di 1.7, dove previsti);
   - `Stato: Bloccata` → leggi il motivo e vedi 1.6.

**Più sezioni di fila, senza intervento.** Chiudi Claude CLI e, dalla radice
del repository, lancia
[`run-sections.sh`](qwen4-migration/run-sections.sh):

```bash
docs/plans/qwen4-migration/run-sections.sh S10        # da S10 fino al prossimo ⛔
docs/plans/qwen4-migration/run-sections.sh S10 S12    # da S10 a S12
docs/plans/qwen4-migration/run-sections.sh --llm strata S10   # con Strata sul PC (default: --llm mac)
QWEN_SETTINGS=~/.claude/<profilo>.json docs/plans/qwen4-migration/run-sections.sh S10   # con un altro profilo
```

Funziona come il runner del piano precedente: ogni sezione in una sessione
nuova, riprese automatiche finché ci sono progressi, stop su `Bloccata`, dopo
3 riprese senza progressi (o 20 tentativi) e dopo ogni sezione ⛔. Le schede
con "**Una sessione per passo.**" (S21, S22, S23, S25, S28, S29) ripartono con il
contesto vuoto dopo ogni passo. Le istruzioni complete sono in testa allo
script.

## 1.4 Riprendere una sezione interrotta

Crash, contesto esaurito, Claude CLI chiuso: apri una sessione nuova e incolla

```text
Riprendi la sezione SN del piano docs/plans/qwen4-migration-plan.md.
Leggi AGENTS.md, la Parte 2 del piano (in particolare 2.8, Ripresa), la scheda
SN e il report docs/plans/qwen4-migration/reports/SN.md; poi continua dal primo
passo non completato.
```

L'agente fa push dopo ogni passo, quindi puoi riprendere anche su un altro Mac.
Se il Mac dove si è fermato è ancora acceso, controlla prima lì che non ci
siano commit non pushati: `git log origin/qwen4-support..HEAD`.

## 1.5 Cambiare Mac: cosa viaggia e cosa no

Viaggia nel branch: codice, test, report, script e golden piccoli
(`Tests/Qwen4Fixtures/`).

Non viaggia (sta in `scratch/`, che git ignora):

| Cosa | Serve in | Come averlo su un altro Mac |
| --- | --- | --- |
| `scratch/qwen4.gturbo` (~31,3 GB) | S19–S26, S29, S30 | reinstallalo (comando sotto), copialo tu da un altro Mac, oppure crea un link a dove già si trova |
| `scratch/qwen4-reference/` (file di riferimento del tokenizer, ~30 MB) | S2, S10–S12 | lo riscarica S1 (o copialo); serve di nuovo la tua approvazione U9 solo se cambia lo SHA |
| `scratch/qwen4-venv/` | S2, S9 | lo ricrea l'agente |
| `scratch/qwen4-mlx/` (checkpoint MLX, 31,3 GB) | solo S9 | — |
| `scratch/qwen36.gturbo`, `scratch/gemma4.gturbo` | S30 (regressione) | vedi sotto |

```bash
swift run -c release TurboFieldfareRepack --variant qwen4 --output scratch/qwen4.gturbo
ln -s /percorso/del/modello/qwen4.gturbo scratch/qwen4.gturbo
```

Il primo comando funziona da S7 in poi. L'agente non installa il modello da
solo, salvo in S8.

**Qwen3.6 per S30.** Oggi l'unica copia completa sta in
`/Volumes/Home/TurboFieldFareModel/qwen36.gturbo`, che macOS non lascia
leggere alle shell (l'app la legge grazie al permesso del selettore di file).
Prima di S30 copiala con il Finder in `scratch/qwen36.gturbo`, oppure
reinstallala (`--variant qwen36`, 19,6 GB). Un link simbolico non basta: la
shell continuerebbe a non poterla leggere. Lo stesso per Gemma 4-bit, se
`scratch/gemma4.gturbo` manca.

## 1.6 Se una sezione si blocca

- **Manca qualcosa sul Mac** (modello, spazio, un processo del modello già
  attivo): sistemalo e usa il prompt di ripresa.
- **Il piano è sbagliato** (un fatto, una formula, un contratto): non forzare.
  Fai correggere il piano (per esempio a Claude), commit e push della
  correzione su `qwen4-support`, poi riprendi la sezione.
- **Un test non passa dopo 3 tentativi**: decidi tu se riprendere, rivedere la
  scheda o spezzarla.

## 1.7 I tuoi controlli (⛔)

| Dopo | Controlla |
| --- | --- |
| S1 | Nella tabella dei fatti del report ogni riga è "confermato". Poi leggi i file Python di riferimento in `scratch/qwen4-reference/` (`tokenization_qwen4.py`, `encoding_qwen4.py`; gli SHA-256 sono nel report): se ti va bene che S2 li esegua, aggiungi nel report, sotto "Decisioni dell'utente", la riga `- Approvazione U9: sì`, poi commit e push. Senza quella riga S2 si ferma |
| S9 | I golden sono in `Tests/Qwen4Fixtures/model/` e il report dice "Correzioni al piano: no". Se dice "sì", fai aggiornare la Parte 3.5 prima di S13. Dopo S9 puoi cancellare `scratch/qwen4-mlx/` (31,3 GB) |
| S21 | Il testo generato nel report è sensato e i confronti con i golden rispettano le tolleranze (C8) |
| S30 | Regressione di Gemma e Qwen3.6 nel report; esegui tu, con i comandi del report, le passkey lunghe (passo 4: 262K, 524K, 1M) e i benchmark (passo 5), poi aggiorna o fai aggiornare `docs/BENCHMARKS.md`; prova dell'app con l'elenco del report; poi decidi tu il merge in `main` |

## 1.8 Decisioni già prese

| # | Decisione |
| --- | --- |
| U1 | Download approvati, e solo questi: risposte dell'API, metadati, header degli shard, pochi KB di tensori e il `tokenizer.json` del checkpoint MLX (S1, S6, S7); i file di riferimento del tokenizer da `Qwen/Qwen4-35B-A3B` alla revisione pinnata (S1, ~30 MB); in `scratch/qwen4-venv` i pacchetti `transformers` (≥ 5.24), `tokenizers`, `tiktoken`, `jinja2`, `huggingface_hub`, `numpy`, e in S9 `mlx` più `mlx-lm` al commit pinnato (3.1); installazione di `qwen4.gturbo` (31,3 GB, S8); checkpoint MLX alla revisione pinnata in `scratch/qwen4-mlx/` (31,3 GB, solo S9). Niente checkpoint BF16 originale (114 GB), niente MTP, niente torre visiva |
| U2 | Solo testo e solo 4 bit. Esclusi: immagini, video e audio con Qwen4, MTP e decodifica speculativa, altre quantizzazioni, KV su SSD o quantizzata. Il contesto arriva a 1.048.576 token con KV FP16 in RAM, dove l'ammissione lo consente (3.4); sotto quella memoria il limite scende da solo. Una KV su SSD per i Mac piccoli sarebbe un piano separato |
| U3 | Ragionamento: effort di default `high`, come il modello; `preserve_thinking` attivo (il ragionamento dei turni precedenti resta nella storia). Scelta dell'effort in CLI, server e app; `--no-thinking` equivale a `off` |
| U4 | Sampling di default per Qwen4: con ragionamento temperature 1.0, top-k 20, top-p 0.95 (`generation_config.json`); con effort `off` 0.7 / 20 / 0.80 (scheda del modello). La `presence_penalty` 1.5 consigliata non esiste nel runtime: resta non applicata e documentata. I valori scelti dall'utente prevalgono sempre. Gemma e Qwen3.6 restano com'erano |
| U5 | Un solo branch, `qwen4-support`; commit e push dopo ogni passo e alla fine di ogni sezione; merge in `main` solo su tua decisione dopo S30 |
| U6 | Esecutore: Claude CLI con il profilo `~/.claude/macsutdio-local.json` (llama-server sul Mac Studio) o `~/.claude/ubuntuhost-local-qwen4.json` (Strata sul PC), tramite `run-sections.sh` (`--llm mac` o `--llm strata`) o a mano |
| U7 | Gemma e Qwen3.6 intoccati: stessi output greedy, byte per byte (S30 lo verifica); i loro runner, cache, tokenizer e kernel non si modificano |
| U8 | Expert e tabella n-gram restano su SSD e non sono mai residenti per intero: expert con lo streamer e la cache a slot esistenti, n-gram con letture `pread` da 72 byte (nessuna cache propria oltre a quella di macOS). In RAM: circa 1,5 GiB di pesi, la KV e gli stati |
| U9 | I file Python di riferimento di Qwen (`tokenization_qwen4.py`, `encoding_qwen4.py`, caricati con `trust_remote_code=True`) e `mlx-lm` a un commit di una pull request non ancora unita sono codice di terzi eseguito sul tuo Mac. S1 li scarica senza eseguirli; S2 e S9 partono solo se il report di S1 contiene la tua riga `- Approvazione U9: sì` |

---

# Parte 2 — Regole per l'agente

Questa parte vale per **tutte** le sezioni. Leggila per intero all'inizio di
ogni sessione.

## 2.1 Contesto

- Sei Claude CLI su un Mac, nella radice del repository TurboFieldfare. Il tuo
  contesto è limitato: ogni sezione è pensata per starci con margine, se segui
  le regole di 2.3 sul contesto. Dove la scheda dice "**Una sessione per
  passo.**", chiudi la sessione dopo il commit e il push di ogni passo.
- AGENTS.md vale sempre. AGENTS.md vieta di modificare il codice senza una
  richiesta dell'utente: questo piano **è** la richiesta, ma solo per i file
  elencati in "Puoi modificare" della tua scheda.
- Codice, commenti, nomi, messaggi di commit e testi dell'interfaccia: in
  inglese, nello stile del repository. Report: in italiano.
- Se un report precedente corregge esplicitamente il piano, vale il report.
- **Marker della chat.** In questo piano i token di controllo di Qwen sono
  scritti per nome: IM_START, IM_END, ENDOFTEXT, THINK, /THINK, TOOL_CALL,
  /TOOL_CALL (tabella in 3.6). Non scriverli mai con le loro parentesi, né
  nelle risposte né nel ragionamento: il server del tuo modello li prende per
  segnali e il turno si interrompe. Nei file scrivi il loro primo carattere
  come escape: `\u{3C}` in Swift, `\x3c` in Python, `<` in JSON.

## 2.2 Inizio sezione (sempre, in quest'ordine)

1. Controlla l'ambiente; se un controllo fallisce, fermati e dillo:

   ```bash
   uname -s                      # deve stampare Darwin
   sw_vers -productVersion       # 26 o più
   swift --version | head -1     # Swift 6.2 o più
   ls AGENTS.md Package.swift    # devono esistere
   ```

2. `git status --porcelain` deve essere vuoto. Se non lo è: fermati ed elenca i
   file (non scartare modifiche di altri).
3. Allinea il branch:

   ```bash
   git fetch origin
   git checkout qwen4-support
   git pull --ff-only origin qwen4-support
   ```

   Se `qwen4-support` non esiste su `origin`: fermati e chiedi all'utente di
   fare la Parte 1.2.
4. Tranne in S1: il report della sezione precedente,
   `docs/plans/qwen4-migration/reports/S<N-1>.md`, deve esistere e dire
   `Stato: Completata`. Se no, fermati: "la sezione precedente non risulta
   completata".
5. Se `docs/plans/qwen4-migration/reports/SN.md` esiste già, è una ripresa:
   vai a 2.8.
6. Crea il report con il modello di 2.7 (`Stato: In corso`, Mac e RAM da
   `sysctl -n hw.model` e `sysctl -n hw.memsize`, versioni, commit di partenza
   da `git rev-parse --short HEAD`, la lista dei passi della scheda non
   spuntati). Commit `Start the SN report` e push.
7. Leggi ciò che la scheda elenca in "Leggi", e nient'altro di grande. Il
   piano supera le 2.000 righe: non leggerlo per intero. Trova gli intervalli
   con `grep -n '^# Parte\|^## \|^### S' docs/plans/qwen4-migration-plan.md`
   e leggi solo quelli (Parte 2, la tua scheda, le voci della Parte 3 che la
   scheda nomina).

## 2.3 Regole durante il lavoro

**Perimetro**

- Modifica solo i file della lista "Puoi modificare". Se serve toccarne altri,
  fermati (2.6).
- **Gemma e Qwen3.6 intoccati.** Non cambiare comportamento, default o output
  di Gemma o di Qwen3.6. Non modificare i loro runner, cache, tokenizer,
  kernel e file `.metal`. A fine sezione questo comando non deve stampare
  nulla (unica eccezione: S3, vedi la scheda):

  ```bash
  git diff --stat <commit di partenza> -- Sources/TurboFieldfare/Runtime/Inference/RealForwardRunner.swift Sources/TurboFieldfare/Runtime/Inference/Qwen Sources/TurboFieldfare/Runtime/KVCache/Qwen Sources/TurboFieldfare/Tokenization/Qwen Sources/TurboFieldfare/Kernels Sources/TurboFieldfare/Metal ':!Sources/TurboFieldfare/Kernels/Qwen4' ':!Sources/TurboFieldfare/Metal/Qwen4'
  ```

- **Riuso dei kernel di Qwen3.6.** Un wrapper di `Kernels/Qwen/` si può
  **chiamare** dal codice Qwen4 se accetta già le dimensioni e i layout di
  Qwen4 come parametri. Se non le accetta, scrivi un kernel `qwen4_…` nuovo:
  mai modificare quello esistente.
- API pubbliche: si aggiunge, non si rinomina e non si rimuove.
- Niente ottimizzazioni non richieste: prima corretto, poi veloce (S29
  velocizza, S30 misura).
- **Non inventare API.** Prima di usare un tipo o una funzione esistente,
  trovane la firma:
  `grep -rn "func nome\|struct Nome\|class Nome\|enum Nome\|protocol Nome" Sources`.

**Contesto (il tuo budget)**

- Non leggere per intero file sopra 400 righe: usa `grep -n` e poi
  `sed -n '<a>,<b>p'`. Mai interi: `RealForwardRunner.swift`,
  `QwenHybridForwardRunner.swift`, `QwenHybridForwardRunner+Prefill.swift`,
  `prefill.metal`, `ServerInference.swift`, `MultimodalConversation.swift`,
  `HTTPServer.swift`, i file Python di riferimento in `scratch/qwen4-reference/`
  e in `mlx-lm`.
- Taglia sempre l'output dei comandi (`| tail -n 60`, `| head -n 60`) o
  mandalo in un log in `scratch/logs/` e leggine solo le righe utili.
- Scrivi nel report, sezione "Note", ogni scoperta che servirà più avanti
  (nomi di funzioni, offset, decisioni). Se il contesto viene compattato,
  rileggi il report prima di continuare.

**Comandi lunghi**

- `swift build`, `swift run` e `Scripts/test.sh` durano minuti: usa per il
  tool Bash un timeout di 600000 ms e manda l'output in un log:

  ```bash
  mkdir -p scratch/logs
  swift build -c release > scratch/logs/SN-build.log 2>&1; echo "exit=$?"; tail -n 40 scratch/logs/SN-build.log
  Scripts/test.sh --filter 'NomeSuite' > scratch/logs/SN-test.log 2>&1; echo "exit=$?"; grep -E "error:|✘|failed|passed|Test run" scratch/logs/SN-test.log | tail -n 60
  ```

- Comandi che possono superare 10 minuti (installazione del modello, download
  grandi, golden, prove lunghe, benchmark, a volte la suite completa): avviali
  con `docs/plans/qwen4-migration/tools/bg.sh start NOME COMANDO ARGOMENTI...`
  e poi ripeti `docs/plans/qwen4-migration/tools/bg.sh wait NOME` finché non
  stampa `finished`. L'output completo è in `scratch/logs/NOME.log`. Non
  controllare il log in un ciclo stretto. Un processo che non finisce da solo
  (il server di S26) si ferma con `bg.sh stop NOME`: è l'unico modo ammesso,
  e ferma solo ciò che `bg.sh start NOME` ha avviato.
- Non lanciare `swift build` mentre gira `Scripts/test.sh`, né il contrario.

**Test**

- I test usano Swift Testing (`@Suite`, `@Test`, `#expect`), come quelli
  esistenti. I test nuovi stanno in cartelle `Qwen4/` (contratto C2).
- Esegui i test solo con `Scripts/test.sh` (seriale): con `--filter` durante il
  lavoro, la suite completa a fine sezione.
- Fallimenti nella suite completa: quelli in suite che hai toccato, o che usano
  codice che hai modificato, vanno risolti. Quelli già elencati nel report di
  S1 come "baseline", o chiaramente legati all'ambiente (per esempio il formato
  numerico della regione), vanno solo elencati nel report con il messaggio di
  errore. Qualunque altro: fermati (2.6).
- Ogni kernel nuovo: prima il riferimento CPU, poi il test GPU contro di esso,
  con dimensioni piccole **e** con le dimensioni reali di 3.2.
- I test che richiedono il modello installato si abilitano solo se esiste
  `scratch/qwen4.gturbo/manifest.json` (contratto C9): senza modello la suite
  resta verde.

**Git**

- Un commit per passo, messaggio in inglese all'imperativo come nel
  repository, per esempio `Add the Qwen4 gated residual kernel`.
- Dopo **ogni** commit: `git push origin qwen4-support`. Mai `--force`,
  mai altri branch, mai pull request, mai merge.
- Non committare nulla sotto `scratch/`, né pesi, né file sopra i 5 MB.

**Sicurezza (da AGENTS.md)**

- Un solo processo che usa il modello alla volta. Non terminare mai processi
  che non hai avviato tu.
- Nessun download oltre a quelli che la scheda elenca (decisione U1). Niente
  copie di `.gturbo`, niente svuotamento di cache, niente worktree.
- Server solo su `127.0.0.1`; alla fine chiudi il server che hai avviato tu, e
  solo quello.
- SwiftUI: `@StoredState` e `PreviewProvider`; mai `@State` diretto né
  `#Preview`.
- Controlli Ruby sempre con `LC_ALL=en_US.UTF-8`.
- Script Python: `python3 -I` oppure `scratch/qwen4-venv/bin/python -I`. I file
  scaricati vanno in una cartella nuova e vuota sotto `scratch/`. Si eseguono
  solo i file di riferimento che U9 nomina, e solo dopo l'approvazione U9; mai
  altro codice scaricato.

## 2.4 Prima di ogni esecuzione con il modello reale

```bash
df -h . | tail -1
memory_pressure -Q | tail -1
head -c 1 scratch/qwen4.gturbo/manifest.json; echo
pgrep -fl 'TurboFieldfareServer|TurboFieldfareMac|TurboFieldfareDecodeService|TurboFieldfareCLI|TurboFieldfarePackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm'
```

- Il modello c'è solo se `head -c 1` stampa `{`: l'esistenza del percorso non
  basta (un link o una cartella senza permessi sembrano presenti).
- `pgrep` non deve stampare nulla (ignora la riga della tua stessa shell, se
  compare). Se trova un processo: non terminarlo; aspetta o chiedi all'utente.
- Se la memoria libera è sotto il 20%: avvisa e fermati.
- Se manca il modello: fermati e indica all'utente le opzioni della Parte 1.5.
  Non installarlo, salvo in S8.
- AGENTS.md nomina solo Gemma e Qwen3.6: per Qwen4 il modello richiesto è
  `scratch/qwen4.gturbo` (deviazione prevista dal piano; S30 aggiorna
  AGENTS.md).
- Annota nel report il comando esatto, l'exit code e i tempi.

## 2.5 Tentativi e debug

- Se lo stesso test fallisce ancora dopo 3 tentativi di correzione: fermati.
- Kernel GPU diverso dal riferimento CPU: riduci le dimensioni (1 testa,
  1 token, 1 riga), confronta elemento per elemento e annota il primo indice
  che diverge prima di cambiare codice.
- Modello diverso dai golden: confronta layer per layer per trovare il primo
  layer che diverge, poi le grandezze interne di quel layer (golden di S9).
- Non dare una causa per certa senza averla riprodotta o misurata: scrivi nel
  report "ipotesi" finché non lo è.

## 2.6 Quando fermarsi (`Stato: Bloccata`)

Scrivi il motivo nel report, fai commit e push, avvisa l'utente e fermati
quando:

- un controllo di 2.2 o 2.4 fallisce;
- serve un file non elencato, un download non previsto o una decisione che il
  piano non prende;
- un fatto o un contratto del piano risulta sbagliato e correggerlo cambierebbe
  altre sezioni;
- scatta la regola dei 3 tentativi (2.5);
- la suite completa ha fallimenti che non sono tuoi, né baseline, né
  ambientali.

## 2.7 Modello del report

```markdown
# SN — <titolo della scheda>

- Stato: In corso | Completata | Bloccata (<motivo>)
- Mac: <hw.model>, <RAM> GB, macOS <versione>, Swift <versione>
- Commit di partenza: <hash> · Commit finale: <hash>

## Passi
- [x] 1. <titolo> — commit <hash>
- [ ] 2. <titolo>

## Test
<comandi esatti, exit code, numero di test; per i kernel l'errore massimo>

## Deviazioni dal piano
<cosa, perché, impatto sulle sezioni successive; "Nessuna" se non ce ne sono>

## Valori misurati o fissati

## Note per le sezioni successive

## Problemi aperti
```

## 2.8 Ripresa di una sezione

1. Esegui i passi 1–3 di 2.2.
2. Leggi il report della sezione e `git log --oneline -15`.
3. Esegui `pgrep` di 2.4: se un processo del modello è ancora attivo (per
   esempio un test lanciato prima dell'interruzione), non terminarlo: aspetta
   che finisca o chiedi all'utente.
4. Se `git status` mostra modifiche non committate, non scartarle da solo:
   mostra `git status` e `git diff --stat` all'utente e chiedi se tenerle o
   scartarle.
5. Riparti dal primo passo non spuntato. Non rifare i passi spuntati.

## 2.9 Fine sezione

1. Tutti i passi spuntati. Suite completa:
   `Scripts/test.sh > scratch/logs/SN-full.log 2>&1` (con `bg.sh` se serve).
2. Il controllo "Gemma e Qwen3.6 intoccati" di 2.3 non stampa nulla.
3. Se hai toccato SwiftUI:
   `LC_ALL=en_US.UTF-8 ruby Scripts/check_swiftui_macros.rb --self-test` e
   `LC_ALL=en_US.UTF-8 ruby Scripts/tests/swift_macro_probe_test.rb`. Se hai
   toccato file Markdown: `LC_ALL=en_US.UTF-8 ruby Scripts/check_markdown_links.rb`.
4. Report: `Stato: Completata`, commit finale, test, deviazioni, valori, note.
5. Commit `Complete the SN report` e push.
6. Verifica: `git status --porcelain` vuoto e
   `git log origin/qwen4-support..HEAD` vuoto.
7. Scrivi all'utente un riepilogo di 3–5 righe e "Prossima sezione: S<N+1>".
   Non iniziarla.

---

# Parte 3 — Riferimento tecnico

Tutte le formule e i fatti sono qui: nessuna sezione deve cercarli sul web,
salvo dove la scheda lo dice. Fatti verificati il 2026-12-09 sui metadati,
sugli header degli shard e sul codice di riferimento; S1 li riverifica, S9
conferma le formule.

## 3.1 Il checkpoint

| Voce | Valore |
| --- | --- |
| Modello originale | `Qwen/Qwen4-35B-A3B`, revisione `c93e56b88723044caa5fb44d752795e41f7a0cc8` (BF16, 33 shard, 113,7 GB, con torre visiva e MTP: non si scarica) |
| Sorgente da installare | `mlx-community/Qwen4-35B-A3B-4bit-text` |
| Revisione pinnata | `a273992c21ffb7ce7fdfd67c360a6497d5bb364f` |
| SHA-256 di `model.safetensors.index.json` | `189aef351de2337359ca5f46db86de309162ced960caa1d306a557ce14d20ac2` |
| Shard | 7 (`model-0000N-of-00007.safetensors`): 4.840.536.296, 5.040.107.375, 5.309.039.490, 5.269.865.294, 5.266.925.558, 5.249.237.216, 286.064.946 B; in tutto 31.285.901.954 B |
| Indice | `total_size` 31.261.491.440; `total_parameters` 55.518.000.128 |
| Tensori | 2.271, prefissi `model.` e `lm_head.`; nessun `mtp.*`, nessuna torre visiva |
| Quantizzazione | affine, 4 bit, gruppi da 64, scale e bias BF16 (anche le tabelle n-gram e `shared_expert_gate`) |
| Non quantizzati (BF16) | router `mlp.gate.weight` [256, 2048]; tutte le norme; `linear_attn.conv1d.weight`, `linear_attn.A_log`, `linear_attn.dt_bias`; `ple.conv1d.weight` |
| Altri file | `config.json`, `generation_config.json`, `chat_template.jinja`, `tokenizer.json` (13.305.274 B), `tokenizer_config.json`, `vocab.json`, `merges.txt` |
| `model_type` | `qwen4_moe` (testo: `qwen4_moe_text`); classe `Qwen4MoeForConditionalGeneration` |
| Riferimento `mlx-lm` | pull request #2140 (aperta), commit `7b35ab57159442082a64f0a8282ea61b4940cd17`, cartella `mlx_lm/models/qwen4_exp/` (`config.py`, `layers.py`, `model.py`, `checkpoint.py`); provato dagli autori con MLX 0.32.5 |
| File di riferimento del tokenizer (dal repo originale, stessa revisione) | `tokenization_qwen4.py` (14.766 B), `encoding_qwen4.py` (32.745 B), `qwen4_detector.py` (7.781 B), `tiktoken.model` (4.827.458 B), `tokenizer_config.json` (7.334 B), `README-tokenizer.md` (7.431 B), `tokenizer-compat/` (`chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`) |

## 3.2 Architettura (da `config.json` → `text_config`)

| Campo | Valore |
| --- | --- |
| Layer | 40; `full_attention_interval` 4: tre layer lineari, poi uno di attention |
| Layer di attention (indice da 0) | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 |
| `hidden_size` | 2048 |
| Hyper-connection | `hc_count` 4 (flusso `H` di 4 × 2048 = 8192), `hc_lowrank` 256 |
| Gated DeltaNet | 16 teste chiave × 128, 32 teste valore × 128, conv causale kernel 4, stato FP32; `output_gate_type` `sigmoid` |
| Attention | 16 teste query, 2 teste KV, `head_dim` 256, gate d'uscita, `q_norm` e `k_norm` |
| Indexer QSA | `indexer_n_heads` 4, `indexer_kv_heads` 1, `indexer_head_dim` 128, `indexer_budget` 2048 token, `indexer_compress_ratio` 4 (blocchi da 4: 512 blocchi scelti) |
| RoPE | `rope_theta` 10.000.000, `partial_rotary_factor` 0,25 (64 dimensioni ruotate, anche nell'indexer); mRoPE `[11, 11, 10]` interleaved che, con solo testo, equivale a RoPE 1D |
| MoE | 256 expert, 8 attivi, `moe_intermediate_size` 512, SiLU; shared expert intermedio 512 con gate sigmoide |
| n-gram / PLE | `ngram_size` 3, `heads_per_ngram` 8 (16 teste da 128), `ngram_vocab_size_base` 10.000.000, `ple_embed_dim` 2048, `ple_layer_ids` `[2]` (conta da 1: è il layer di indice **1**), `ple_conv_kernel_size` 4 (dilatazione 3), seed 1234 |
| Vocabolario | 248.320 (248.044 BPE + 276 posti speciali) |
| Embedding | **non** legati: `embed_tokens` e `lm_head` separati |
| `rms_norm_eps` | 1e-6 |
| `max_position_embeddings` | 1.048.576 |
| Token | `eos_token_id` di `text_config` 248044 (ENDOFTEXT, usato anche dall'hash n-gram); stop di generazione 248046 (IM_END) e 248044; `pad` 248044 |
| MTP | 1 layer nel modello originale, assente nel checkpoint MLX (fuori perimetro) |
| Sampling | `generation_config.json`: temperature 1.0, top-k 20, top-p 0.95. Scheda del modello, effort `off`: 0.7, 0.80, 20, `presence_penalty` 1.5 |
| Lunghezze consigliate | fino a 262.144 token di ragionamento più 131.072 di risposta |

## 3.3 Nomi dei tensori

Forme logiche `[uscita, ingresso]`; nei tensori quantizzati `weight` è U32 con
`ingresso × 4 / 32` colonne, `scales` e `biases` BF16 con `ingresso / 64`.

```text
model.embed_tokens.{weight,scales,biases}                 [248320, 2048]
lm_head.{weight,scales,biases}                            [248320, 2048]
model.hyper_connection_mixer.hc_norm.weight               [8192]        BF16
model.hyper_connection_mixer.input_mix_weight_down.*      [256, 8192]
model.hyper_connection_mixer.input_mix_weight_up.*        [8192, 256]
# tutti i layer N, per X in {attn, mlp}
model.layers.N.X_hyper_connection.hc_norm.weight          [8192]        BF16
model.layers.N.X_hyper_connection.input_mix_weight_down.* [260, 8192]   (256 + 4 righe di "inject")
model.layers.N.X_hyper_connection.input_mix_weight_up.*   [8192, 256]
# layer lineari
model.layers.N.linear_attn.in_proj_qkv.*                  [8192, 2048]
model.layers.N.linear_attn.in_proj_z.*                    [4096, 2048]
model.layers.N.linear_attn.in_proj_a.*, in_proj_b.*       [32, 2048]
model.layers.N.linear_attn.conv1d.weight                  [8192, 4, 1]  BF16
model.layers.N.linear_attn.A_log, dt_bias                 [32]          BF16
model.layers.N.linear_attn.norm.weight                    [128]         BF16
model.layers.N.linear_attn.out_proj.*                     [2048, 4096]
# layer di attention (N = 3, 7, ..., 39)
model.layers.N.self_attn.q_proj.*                         [8192, 2048]  (per testa: 256 query | 256 gate)
model.layers.N.self_attn.k_proj.*, v_proj.*               [512, 2048]
model.layers.N.self_attn.o_proj.*                         [2048, 4096]
model.layers.N.self_attn.q_norm.weight, k_norm.weight     [256]         BF16
model.layers.N.self_attn.indexer.index_qk_proj.*          [640, 2048]   (4 × 128 query | 128 chiave)
model.layers.N.self_attn.indexer.q_layernorm.weight       [128]         BF16
model.layers.N.self_attn.indexer.k_layernorm.weight       [128]         BF16
# MoE (tutti i layer)
model.layers.N.mlp.gate.weight                            [256, 2048]   BF16, non quantizzato
model.layers.N.mlp.switch_mlp.{gate_proj,up_proj}.*       [256, 512, 2048]
model.layers.N.mlp.switch_mlp.down_proj.*                 [256, 2048, 512]
model.layers.N.mlp.shared_expert.{gate_proj,up_proj}.*    [512, 2048]
model.layers.N.mlp.shared_expert.down_proj.*              [2048, 512]
model.layers.N.mlp.shared_expert_gate.*                   [1, 2048]     4 bit
# solo layer 1: PLE
model.layers.1.ple.ple_embedding.ngram_embedding.H.weight [P_H, 16]     U32 (H = 0..15)
model.layers.1.ple.ple_embedding.ngram_embedding.H.scales [P_H, 2]      BF16
model.layers.1.ple.ple_embedding.ngram_embedding.H.biases [P_H, 2]      BF16
model.layers.1.ple.key_proj.*                             [8192, 2048]
model.layers.1.ple.value_proj.*                           [2048, 2048]
model.layers.1.ple.norm_key.weight, norm_query.weight, norm_conv.weight  [8192]  BF16
model.layers.1.ple.conv1d.weight                          [8192, 4, 1]  BF16
```

Le tabelle n-gram sono distribuite su più shard (la testa 0 sta nello shard 1).

**Norme già "spostate".** Le medie misurate dei pesi sono vicine a 1
(`hc_norm` 0,94; `hc_norm` del mixer 3,37; `q_norm` 1,30; `k_layernorm` 1,12;
`norm_key` 0,92; `norm_conv` 0,85) e il codice di riferimento dice che il peso
contiene già `1 + w`. Quindi `normWeightsShifted = true`: tutte le norme
usano `x̂ · w`. `linear_attn.norm` usa sempre `w` (media 0,95).

## 3.4 Dimensioni e memoria

| Voce | Valore |
| --- | --- |
| Byte per expert | gate 589.824 + up 589.824 + down 589.824 = **1.769.472 B** (108 pagine da 16 KiB), come Qwen3.6 |
| Expert totali | 256 × 40 × 1.769.472 = 18.119.393.280 B |
| Lettura expert per token a cache fredda | 8 × 40 × 1,77 MB ≈ 566 MB |
| Tabella n-gram | 160.003.086 righe × 72 B = **11.520.222.192 B**; per token 16 righe (1.152 B utili, 16 letture) |
| Pesi residenti | 1.621.875.968 B (1,51 GiB): DeltaNet 570.420.480; embedding 286.064.640; `lm_head` 286.064.640; hyper-connection 193.904.640; attention 153.364.480; shared expert e gate 70.824.960; router 41.943.040; proiezioni PLE e norme 11.911.168; indexer 7.377.920 |
| `.gturbo` atteso | ≈ 31,28 GB |
| KV FP16 (10 layer) | 10 × 2 × 2 × 256 × 2 B = **20.480 B per token** |
| Chiavi di blocco dell'indexer (FP16) | 10 × 128 × 2 B / 4 = **640 B per token** |
| Stati fissi | DeltaNet FP32 30 × 32 × 128 × 128 × 4 = 60 MiB; conv FP32 30 × 3 × 8192 × 4 ≈ 2,8 MiB; conv PLE FP32 9 × 8192 × 4 = 288 KiB; code delle chiavi grezze dell'indexer 10 × 4 × 128 × 4 = 20 KiB |

Memoria per contesto (KV più chiavi di blocco, 21.120 B per token) e minimo di
RAM stimato con la formula di `ContextAdmission` (non-KV provvisorio 2 GiB,
stato lineare 64 MiB, riserva 3 GiB; S30 sostituisce il non-KV con la misura):

| Contesto | KV + blocchi | RAM minima stimata |
| --- | --- | --- |
| 32.768 | 0,64 GiB | 5,7 GiB |
| 131.072 | 2,58 GiB | 7,6 GiB |
| 262.144 | 5,16 GiB | 10,2 GiB |
| 524.288 | 10,31 GiB | 15,4 GiB |
| 1.048.576 | 20,63 GiB | 25,7 GiB |

Oltre alla RAM conta il limite della GPU: KV, pesi residenti e buffer di lavoro
devono stare sotto `MTLDevice.recommendedMaxWorkingSetSize` (S23 lo
controlla). Ogni layer di attention ha i suoi buffer K e V (al massimo 1 GiB
l'uno a 1M), sotto `maxBufferLength`.

Stime di tempo da verificare in S29: il prefill lungo è limitato dalla lettura
degli expert (a cache fredda fino a ~18 GB per blocco di prompt); 1M token di
prompt richiedono da 15 a oltre 30 minuti secondo la dimensione del blocco.
Nel decode a 1M l'indexer legge 64 MiB di chiavi di blocco per layer di
attention a ogni token.

## 3.5 Formule

Notazione: `H` flusso hyper-connection (4 × 2048 = 8192 valori; `H_m` la copia
`m`, `m = 0..3`); `RMSNorm(x; w) = x̂ · w` con
`x̂ = x · rsqrt(mean(x²) + 1e-6)`; `RMSNormG(X; w)` = RMSNorm applicata a
ciascuna delle 4 fette da 2048 di un vettore da 8192, poi moltiplicata per il
peso da 8192. Calcoli interni in FP32; `H` resta **FP32** tra un kernel e
l'altro (D5); le altre attivazioni tra kernel in FP16 come nel resto del
runtime, salvo dove indicato. Ogni GEMV quantizzata è
`W · x` con `W = scale · q + bias` a gruppi di 64.

**Struttura del modello.** Non esistono `input_layernorm`,
`post_attention_layernorm` né norma finale: le norme stanno dentro i GR.

### Embedding, struttura del layer, testa

```text
e = dequant(embed_tokens)[token]                 (2048, senza scala)
H = [e, e, e, e]                                 (8192)
per ogni layer L = 0..39:
    se L == 1:   H += PLE(H, token)              (sotto)
    x, inj = GR_attn(H)
    y = DeltaNet(x) se L è lineare, Attention(x) se L è di attention
    H_m += inj_m · y         per m = 0..3
    x, inj = GR_mlp(H)
    H_m += inj_m · MoE(x)    per m = 0..3
x = GR_mixer(H)                                  (solo la parte "mix", senza inject)
logits = dequant(lm_head) · x                    (248.320, senza norma né softcap)
```

### Gated Residual (GR)

Pesi di un GR: `hc_norm` (8192), `W_down` (260 × 8192; 256 righe nel mixer
finale), `W_up` (8192 × 256).

```text
n   = RMSNormG(H; hc_norm)                       (8192)
d   = W_down · n                                 (260)
a   = silu(d[0:256] / 4)                         (256; 4 = hc_count)
g   = sigmoid(W_up · a)                          (8192)
x   = (1/4) · Σ_m g_m ⊙ n_m                      (2048: media delle 4 fette)
inj_m = 2 · sigmoid(d[256 + m] / 4)              (m = 0..3; non nel mixer finale)
```

### PLE (solo layer 1)

```text
r_h  = riga della testa h (hash sotto), h = 0..15
e    = concat_h dequant(T_h)[r_h]                (16 × 128 = 2048)
k    = RMSNormG(W_key · e; norm_key)             (8192)
v    = W_value · e                               (2048)
q    = RMSNormG(H; norm_query)                   (8192)
s_m  = (k_m · q_m) / sqrt(2048)                  (prodotto scalare per fetta, m = 0..3)
s_m  = sign(s_m) · sqrt(max(|s_m|, 1e-6))
G_m  = sigmoid(s_m) · v                          (G: 8192)
N    = RMSNormG(G; norm_conv)
C_c[t] = Σ_{j=0..3} w_c[j] · N_c[t − 3·(3 − j)]  (depthwise, dilatazione 3; w da ple.conv1d [8192, 4, 1])
H   += G + silu(C)
```

Lo stato della conv PLE sono le ultime 9 righe di `N` (FP32); all'inizio di
una sequenza sono zeri.

### Hash n-gram

Costanti (S16 le ricalcola, `ngram/layout.json` le registra):

```text
m0, m1, m2 = 23703573157769, 20109073645365, 8052911324071
P_h (h = 0..15) = 10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                  10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                  10000261, 10000271, 10000303, 10000339
```

Ricostruzione: `P_h` sono i 16 primi successivi a 9.999.999 (`P_0` il primo
primo dopo 9.999.999, `P_1` il successivo, …). I moltiplicatori, con tutte le
operazioni modulo 2^64:

```text
GAMMA = 0x9E3779B97F4A7C15;  M1 = 0xBF58476D1CE4E5B9;  M2 = 0x94D049BB133111EB
splitmix64(v): v = v + GAMMA; v = (v ^ (v >> 30)) · M1; v = (v ^ (v >> 27)) · M2; return v ^ (v >> 31)
half = ((2^63 − 1) / 248320) / 2                       (divisioni intere)
m_i  = 2 · (splitmix64(1234 + GAMMA · (i + 1)) mod half) + 1      (i = 0, 1, 2)
```

```text
storia iniziale di una sequenza: [eos, eos]      (eos = 248044)
t0 = x[t];  t1 = x[t−1];  t2 = (t1 == eos) ? eos : x[t−2]
b  = (t0 · m0) XOR (t1 · m1)          → teste 0..7:  r_h = b mod P_h
c  = b XOR (t2 · m2)                  → teste 8..15: r_h = c mod P_h
```

Aritmetica intera senza segno a 64 bit; i prodotti non superano 2^62.

### Layer lineare (Gated DeltaNet)

Come Qwen3.6, salvo due punti: l'ingresso `x` è quello del GR (nessuna norma
di layer) e la norma gated usa la **sigmoide**. Dimensioni: `Hk = 16`,
`Hv = 32`, `dk = dv = 128`, `conv_dim = 8192`.

```text
qkv = W_qkv · x (8192);  z = W_z · x (4096);  b = W_b · x (32);  a = W_a · x (32)
# conv causale depthwise sui 8192 canali di qkv, kernel 4, stato = ultimi 3 ingressi
y_c = silu( Σ_{j=0..3} w_c[j] · u_c[t-3+j] )
q = y[0:2048] → 16 × 128;  k = y[2048:4096] → 16 × 128;  v = y[4096:8192] → 32 × 128
q_i = q_i · rsqrt(Σ q_i² + 1e-6);  k_i = k_i · rsqrt(Σ k_i² + 1e-6);  q = q / sqrt(128)
# la testa di valore j usa la testa di chiave j / 2
beta_j = sigmoid(b_j);  g_j = -exp(A_log_j) · softplus(a_j + dt_bias_j);  decay_j = exp(g_j)
S_j = decay_j · S_j
kv_mem_c = Σ_i S_j[i][c] · k_{j/2}[i]
delta_c  = (v_j[c] - kv_mem_c) · beta_j
S_j[i][c] += k_{j/2}[i] · delta_c
o_j[c]   = Σ_i S_j[i][c] · q_{j/2}[i]
o_j = RMSNorm(o_j; linear_attn.norm) · sigmoid(z_j)      ← sigmoide (Qwen3.6: silu)
y   = W_out · concat(o_0 … o_31)                          (4096 → 2048)
```

### Layer di attention con QSA

```text
qg = W_q · x → 16 × 512; per testa: q = qg[0:256], gate = qg[256:512]
k  = W_k · x → 2 × 256;  v = W_v · x → 2 × 256
q  = RMSNorm(q; q_norm);  k = RMSNorm(k; k_norm)          (per testa, 256)
RoPE64(·, p) su q e k: prime 64 dimensioni, coppie (i, i + 32) per i in 0..31,
  inv_freq_i = 1e7^(−2i/64), posizione p (sotto, "RoPE precisa")
K[p], V[p] ← k, v                                        (cache del layer)
S  = posizioni scelte dall'indexer per la query p (sotto)
attention su S; la testa query h usa la testa KV h / 8; scala 1/16; softmax FP32
o  = attn · sigmoid(gate)                                 (per testa)
y  = W_o · concat(o_0 … o_15)                             (4096 → 2048)
```

**Indexer QSA** (ogni layer di attention ha il suo):

```text
u      = W_idx · x                                       (640)
q_idx  = u[0:512] → 4 × 128;  kraw[p] = u[512:640]      (128)
q_idx_h = RoPE64(RMSNorm(q_idx_h; q_layernorm), p)       (in FP32)
quando p ≡ 3 (mod 4), il blocco n = (p − 3)/4 è completo:
    kb_n = RoPE64(RMSNorm(media_FP32(kraw[4n .. 4n+3]); k_layernorm), posizione 4n)
nc = (p + 1) / 4                    (blocchi completi visibili, divisione intera)
se nc ≤ 512:  S = {0 .. p}          (attention densa causale)
altrimenti:
    score_n = Σ_{h=0..3} relu(q_idx_h · kb_n) / sqrt(128)   per n < nc
    B = i 512 blocchi con score più alto
    S = ∪_{n∈B} {4n .. 4n+3}  ∪  {4·nc .. p}               (al massimo 2052 posizioni)
```

La scelta dipende solo dalla query, non da come il prompt è diviso in blocchi
di prefill. Con punteggi uguali al confine (gli zeri di `relu` possono
creare pareggi) l'ordine è arbitrario: i test confrontano gli insiemi con la
tolleranza di C8.

**RoPE precisa.** `inv_freq_i` si calcola sulla CPU come Hugging Face e si
passa al kernel come tabella FP32; l'angolo è il prodotto FP32
`Float(p) · inv_freq_i`; seno e coseno con le funzioni `precise::` di Metal,
non `fast::`. Le posizioni arrivano a 2^20 − 1.

### Blocco MoE (tutti i layer)

```text
logit  = W_gate · x            (256; W_gate BF16, accumulo FP32)
top    = gli 8 indici con logit più alto
w_e    = softmax dei soli 8 logit scelti
routed = Σ_{e∈top} w_e · W_down_e · ( silu(W_gate_e · x) ⊙ (W_up_e · x) )
shared = W_down_s · ( silu(W_gate_s · x) ⊙ (W_up_s · x) )
sg     = sigmoid(W_sg · x)     (scalare; W_sg 1 × 2048 a 4 bit)
y      = routed + sg · shared  (poi H_m += inj_m · y)
```

## 3.6 Protocollo chat

La fonte è `encoding_qwen4.py` (classe `Qwen4ChatEncoder`), non il template
Jinja: il prompt è una lista di **segmenti**, e ogni segmento si tokenizza da
solo. Un segmento di controllo riconosce i token speciali; un segmento di dati
no (il testo dell'utente che somiglia a un token speciale resta testo). I token
non si fondono tra due segmenti. S2 produce i golden esatti.

Token di controllo (in questo piano solo per nome; nei file con l'escape di
2.1):

| Nome | ID | Testo |
| --- | --- | --- |
| ENDOFTEXT | 248044 | `\u{3C}|endoftext|>` |
| IM_START | 248045 | `\u{3C}|im_start|>` |
| IM_END | 248046 | `\u{3C}|im_end|>` |
| TOOL_CALL, /TOOL_CALL | 248058, 248059 | `\u{3C}tool_call>`, `\u{3C}/tool_call>` |
| THINK, /THINK | 248068, 248069 | `\u{3C}think>`, `\u{3C}/think>` |

Gli ID 248044–248319 sono tutti speciali (quelli senza nome sono "reserved");
248053–248057 e 248070–248076 sono visione e audio, fuori perimetro.

**Tokenizzazione** (riferimento: `tokenization_qwen4.py`, tiktoken con
`tiktoken.model`; equivalente atteso: `tokenizer.json` del checkpoint, che S2
confronta). Nessuna normalizzazione (Qwen3.6 aveva NFC). Pre-tokenizer: la
regex sotto, poi byte-level (tabella `bytes_to_unicode` di GPT-2), poi BPE con
248.044 token base e 247.587 merge. Un segmento di dati non riconosce mai i
token speciali; uno di controllo riconosce i testi esatti degli ID
248044–248319. La decodifica concatena i byte dei token e li legge come UTF-8.

```text
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Rendering (C = controllo, D = dati; `\n` è un a capo):

```text
system (sempre primo):  C "IM_START system\n"  D "Reasoning effort is set to <effort>."
                        [se ci sono tool: C "\n\n" + blocco tool]  C "IM_END\n"
system dell'utente:     un turno system separato, dopo il primo; "developer" = system
user:                   C "IM_START user\n"  D contenuto  C "IM_END\n"
tool:                   C "IM_START tool\n"  D contenuto  C "\nIM_END\n"
assistant (storia):     C "IM_START assistant\n"  C "THINK"  D ragionamento.strip()  C "/THINK"
                        D contenuto (spazi esterni tolti)  [tool call]  C "IM_END"  C "\n"
tool call:              C "TOOL_CALL\n"
                        D "<function=NOME>\n" + per ogni argomento
                          "<parameter=CHIAVE>\nVALORE\n</parameter>\n" + "</function>\n"
                        C "/TOOL_CALL"
prompt di generazione:  C "IM_START assistant\n"  C "THINK"  [effort off: C "/THINK"]
```

(Qui "IM_START system" vuol dire il token IM_START seguito subito dal testo
`system`, senza spazio.) Il blocco tool:

```text
C "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n
   You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
per ogni tool:  D json.dumps(tool, ensure_ascii=False)   C "\n"
C "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
C "TOOL_CALL\n"
D "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"
C "/TOOL_CALL"
```

(La prima riga del blocco è un'unica stringa: qui è spezzata solo per
leggibilità.) Regole:

- **Effort.** Valori `off`, `low`, `high`, `xhigh`. Da `(enable_thinking,
  reasoning_effort)`: nessuno dei due → `high`; solo l'effort → quello;
  `enable_thinking=false` → `off` (con effort assente o `off`);
  `enable_thinking=true` → `high` o l'effort dato, tranne `off`. Le altre
  combinazioni sono un errore.
- **Tool.** Un tool `{"type": "function", "function": …}` resta com'è; uno con
  solo `function` o uno "nudo" si avvolge in `{"type": "function", …}`. JSON
  come Python `json.dumps` con i separatori `, ` e `: `, `ensure_ascii=False`,
  chiavi nell'ordine ricevuto. Valori non stringa degli argomenti con lo
  stesso `json.dumps`.
- **`preserve_thinking`** (default vero): se falso, il ragionamento dei turni
  assistant prima dell'ultimo messaggio dell'utente si toglie.
- **Risultati dei tool** riordinati secondo l'ordine delle chiamate quando ogni
  risultato di un gruppo consecutivo ha un `tool_call_id` che corrisponde.
- **Continuazioni.** Il contenuto dei turni assistant viene "pulito" (spazi
  esterni) quando si ri-rende la storia, quindi ri-rendere non dà sempre gli
  stessi token già in cache: le continuazioni (nuovo turno utente, risultati
  dei tool) si costruiscono **in coda ai token già in cache**, come per
  Qwen3.6.
- **Risposta del modello** (`parse_assistant_response_ids`): i confini sono gli
  ID di controllo, mai il testo. Il corpo generato comincia dopo il THINK del
  prompt; il ragionamento finisce al primo /THINK; poi contenuto; ogni
  TOOL_CALL … /TOOL_CALL contiene `<function=NOME>` e i `<parameter=…>`; IM_END
  chiude. Valori: `json.loads` se riesce, altrimenti testo; con lo schema del
  tool, conversione come `_decode_value` di `qwen4_detector.py` (`string`
  resta testo, `integer` converte, …).

## 3.7 Mappa del codice: cosa si riusa

Percorsi verificati sul commit `c7e06d5`; i numeri di riga sono indicativi.
Prefisso `Sources/TurboFieldfare/` dove non indicato.

| File | Cosa contiene | Per Qwen4 |
| --- | --- | --- |
| `Sources/TurboFieldfareFormat/GTurboManifestV1.swift`, `GTurboModelFamilyV1.swift` | manifest; `modelFamily` opzionale; blocco `qwen35`; `GTurboModelFamily` rifiuta famiglie sconosciute | `case qwen4Moe = "qwen4_moe"`, blocco `qwen4` (C4) |
| `Infrastructure/ModelIO/ModelTypes.swift` | `ArchConfig` (con `maxPositionEmbeddings`, default 262.144), `.gemma4_26B_A4B`, `ModelFamily` (`.gemma4`, `.qwen35Moe`), `ModelError` | costanti Qwen4 (D2) |
| `Infrastructure/ModelIO/ManifestReader.swift`, `QwenHybridConfig.swift` | validazione per famiglia; configurazione Qwen3.6 | validazione Qwen4; `Qwen4Config.swift` nuovo |
| `Runtime/Inference/Qwen/Model+Qwen.swift` | `Model.family(of:)` (riga ~19): oggi una famiglia diversa da Qwen3.6 diventa `.gemma4` | **unica riga** da cambiare (S3) |
| `Runtime/Inference/Model.swift` | `Model.load` (`switch` sulla famiglia, ~riga 464) | ramo Qwen4 + schema in file nuovo (S20) |
| `Runtime/Inference/LanguageModelRunnerFactory.swift` | `make` sceglie il runner con `Model.family(of:)`; `loadTokenizer(family:)` | ramo Qwen4 (S24) |
| `Runtime/Inference/Qwen/QwenHybridForwardRunner.swift` (1.243 righe), `+Prefill.swift` (888) | runner Qwen3.6: modello da imitare, **non si tocca** | `Qwen4ForwardRunner` nuovo |
| `Runtime/KVCache/Qwen/QwenHybridCache.swift` | un solo buffer K e uno V per tutti i layer; snapshot | `Qwen4Cache` nuova, buffer per layer (D6) |
| `Runtime/Generation/LogitProducer.swift` | `LogitProducer`, `ContinuableLogitProducer`, `ChunkedPrefillRunner`, `ContextWindowReporting` | il runner Qwen4 li implementa |
| `Runtime/Generation/ReasoningBudget.swift` | `ReasoningDepth` (low/medium/high → 256/1024/4096 token) | Qwen4 usa l'effort nativo (D11) |
| `Tokenization/Qwen/*` | tokenizer, chat, parser di Qwen3.6; `QwenChatValue` (JSON con ordine delle chiavi, pubblico) | si chiama `QwenChatValue`; il resto è nuovo in `Tokenization/Qwen4/` |
| `Kernels/Qwen/*.swift`, `Metal/Qwen/*.metal` | `QwenNorms` (`encodeRow`, `encodePerHead`, `encodeGatedPerHead` con SiLU fisso, `encodeL2PerHead`), `QwenDeltaNetPrep` (`encodeConvSilu`, `encodeGates`, `encodeScale`), `QwenDeltaNetScan`, `QwenAttention` (`encodeSplitQG`, `encodeRopePartial` con trigonometria `fast::`, `encodeKVWrite`, `encodeAttention`, `encodeGate`), `QwenRouter` (`encodeTopK`, `encodeSigmoid`), `QwenMoE` (`encodeGateUpSilu`, `encodeDown`, `encodeResidual`, `encodePrefill`) | si chiamano dove le firme vanno bene; mai modificare |
| `Kernels/Quant/DequantInt4GEMV.swift`, `EmbedLookupInt4.swift` | GEMV INT4 e lookup generici | proiezioni Qwen4, embedding |
| `Infrastructure/Streaming/PreadExpertStreamer.swift`, `Runtime/Inference/ModelExpertIO.swift` | streaming degli expert, cache a slot | si riusano (stesso stride) |
| `Infrastructure/Metal/MetalContext.swift` | `shaderModules` (~riga 150) e `shaderSubdirectories` (~riga 180); tutti i `.metal` concatenati in una sorgente | moduli `qwen4_*` in coda |
| `Runtime/Configuration/ContextAdmission.swift` | `ModelFootprint` (`nonKVRuntimeBytes`, `expertStrideBytes`, `hostReserveBytes`, `linearStateBytes`), `qwen36Measured`, `fp16KVBytes(config:maxContext:)`, `availability`, `archConfig(forFamily:)` | footprint Qwen4 e campo per token in più (S23) |
| `Sources/TurboFieldfareRepack/Core/Remote/SupportedModelVariant.swift` | catalogo `int4`, `int8`, `qwen36` | `case qwen4` (D9) |
| `Sources/TurboFieldfareRepack/Core/Format/ArchInfoQwen35.swift`, `ArchInfo.swift` | lettura del config Qwen3.6 | `ArchInfoQwen4.swift` nuovo |
| `Sources/TurboFieldfareRepack/Core/Planning/RepackPlanner.swift`, `Core/Remote/RemoteStreamingRepacker.swift` | classificazione dei tensori, expert impacchettati, file del tokenizer, ripresa | estensioni per Qwen4 (S6, S7) |
| `Sources/TurboFieldfareCLI/Args.swift` (~riga 310), `Run.swift`, `Run+Qwen.swift`, `ModelVariant.swift` | limite di contesto preso da `ArchConfig.gemma4_26B_A4B`; esecuzione Qwen3.6 | limite per famiglia (S23), Qwen4 (S25) |
| `Sources/TurboFieldfareServer/Core/ServerArguments.swift` (~riga 34), `ServerInference.swift`, `OpenAIModels.swift`, `AnthropicMessages.swift`, `ServerPromptCache.swift`, `ServerModelVariant.swift`, `LlamaServerProperties.swift`, `StreamingChatRequestBody.swift` | contesti ammessi fino a 262.144; `reasoning_effort` solo Qwen (`unsupportedKeys(for:)`); `chat_template_kwargs`; budget di thinking Anthropic | S23, S26 |
| `Sources/TurboFieldfareApp/Core/…` (`Inference/AppGenerationRequest.swift` ~riga 100, `Configuration/AppContextLengthOption.swift`, `Inference/RealInferenceClient.swift`, `Installation/AppModelVariant.swift`) | limite da Gemma; opzioni fino a 256K; caricamento e conversazione | S23, S27, S28 |
| `Sources/TurboFieldfareDecodeService/DecodeLoadAdmission.swift` (~riga 65) | limite da Gemma | S23 |
| `Sources/TurboFieldfareValidation/Support/Reference/Qwen/` | riferimenti CPU di Qwen3.6 | si chiamano; nuovi in `Reference/Qwen4/` |

File che contengono `.qwen35Moe` e che, con la famiglia nuova, possono
richiedere un ramo: `ManifestReader`, `ModelTypes`, `ContextAdmission`,
`LanguageModelRunnerFactory`, `Model.swift`, `RealInferenceClient`, CLI
(`ModelVariant`, `Run`, `Run+Qwen`), formato (`GTurboManifestV1`,
`GTurboModelFamilyV1`), repack (`ArchInfo`, `ArchInfoQwen35`,
`SupportedModelVariant`), server (`AnthropicMessages`, `LlamaServerProperties`,
`OpenAIModels`, `ServerInference`, `ServerModelVariant`, `ServerPromptCache`,
`StreamingChatRequestBody`). Ogni scheda dice quali tocca.

## 3.8 Decisioni di design

- **D1 Manifest.** `modelFamily: "qwen4_moe"`; `arch` con i valori mappati
  sotto; blocco nuovo `qwen4` (C4). Un manifest Gemma o Qwen3.6 si legge e si
  riscrive **identico**. Fallimento chiuso: una build di `main` rifiuta la
  famiglia sconosciuta; una build vecchia di soli Gemma fallisce su
  `hiddenSize`.

  | Campo di `arch` | Qwen4 |
  | --- | --- |
  | `hiddenSize` / `vocabSize` / `numLayers` | 2048 / 248320 / 40 |
  | `ffnIntermediate` / `moeIntermediateSize` | 512 / 512 |
  | `numHeads` / `numKVHeads` / `numFullKVHeads` | 16 / 2 / 2 |
  | `headDim` / `fullHeadDim` | 256 / 256 |
  | `slidingWindow` / `finalLogitSoftcap` | 0 / 0 |
  | `ropeTheta` / `fullRopeTheta` / `partialRotaryFactor` | 10000000 / 10000000 / 0.25 |
  | `numExperts` / `topKExperts` | 256 / 8 |
  | `tieWordEmbeddings` / `attentionKEqV` | false / false |
  | `hiddenActivation` | `"silu"` |
  | `fullAttentionLayerMask` | 1 nei layer 3, 7, …, 39; 0 altrove |

- **D2 Configurazione runtime.** `ArchConfig.qwen4_35B_A3B` (valori di D1 e
  `maxPositionEmbeddings` 1.048.576) più `Qwen4Config.qwen4_35B_A3B` per il
  blocco `qwen4`. `Model.load` valida un manifest Qwen4 contro queste due
  costanti e poi contro lo schema dei tensori Qwen4.
- **D3 Runner separato.** `Qwen4ForwardRunner`, in file nuovi, conforme agli
  stessi protocolli del runner Qwen3.6. La factory esistente sceglie il runner
  in base alla famiglia.
- **D4 Kernel nuovi in file nuovi.** Metal di Qwen4 in
  `Sources/TurboFieldfare/Metal/Qwen4/`, nomi `qwen4_…`, function constant
  250–299 (C3). I kernel di Qwen3.6 e quelli generici si chiamano se le firme
  vanno bene (2.3), mai si modificano.
- **D5 Hyper-connection in FP32.** `H` è un buffer FP32 [token][8192]; i GR
  leggono `H` e scrivono `x` FP16 e `inj` FP32; l'inject aggiorna `H` in FP32.
  Il prefill tiene `H` per tutti i token del blocco (32 KiB per token).
- **D6 Cache `Qwen4Cache`.** Per ogni layer di attention: un buffer K e uno V
  FP16 `[posizione][2][256]`, allocati per il contesto ammesso; chiavi di
  blocco FP16 `[blocco][128]`; coda delle chiavi grezze del blocco corrente
  FP32 `[4][128]`. Per i layer lineari: stato DeltaNet e conv come Qwen3.6
  (stessi layout, così i kernel di Qwen3.6 si possono chiamare). Stato conv
  PLE FP32 `[9][8192]`; storia n-gram (ultimi 2 token) sulla CPU.
- **D7 Riuso del prefisso.** Come Qwen3.6: continuare in coda funziona sempre;
  a fine prefill di ogni prompt si salva uno snapshot (DeltaNet, conv, conv
  PLE, storia n-gram, code delle chiavi grezze; ≈ 63 MiB; al massimo 2); un
  prompt che estende esattamente un prompt con snapshot riparte da lì
  (ripristino e troncamento di KV e chiavi di blocco); altrimenti `rewind`
  lancia un errore e il chiamante rifà il prefill completo.
- **D8 Tabella n-gram su SSD.** Nel `.gturbo`: `ngram/head_00.bin` …
  `head_15.bin`, record da 72 B `[64 B pesi U32 | 2 scale BF16 | 2 bias BF16]`,
  riga `r` all'offset `r · 72`; `ngram/layout.json` (C5). Il runtime calcola gli
  hash sulla CPU, legge le 16 righe con `pread` in parallelo prima di codificare
  il layer 1, le dequantizza in FP32 e le scrive in un buffer condiviso FP16
  (2048 per token). Nessuna cache propria. Tempo e conteggio delle letture
  nei contatori di I/O.
- **D9 Catalogo.** `case qwen4` in `SupportedModelVariant` (valore `"qwen4"`,
  famiglia `qwen4Moe`). Installazione:
  `TurboFieldfareRepack --variant qwen4 --output scratch/qwen4.gturbo`.
  Cartella di default `qwen4.gturbo`. ID del modello nel server = `modelID`
  del manifest = `mlx-community/Qwen4-35B-A3B-4bit-text`.
- **D10 Tokenizer.** `Qwen4Tokenizer` proprio: BPE byte-level con la regex di
  3.6 e vocabolario e merge di `tokenizer.json` del `.gturbo`; due modi,
  `encodeControl` (riconosce gli ID 248044–248319 scritti per esteso) e
  `encodeData` (mai); controllo all'avvio della pipeline (normalizer assente,
  pre-tokenizer, numero di merge, ID dei token di controllo): se cambia,
  fallimento chiuso. Non usa il tokenizer di Qwen3.6.
- **D11 Ragionamento.** `Qwen4ReasoningEffort` (`off`, `low`, `high`,
  `xhigh`), default `high`. Il testo tra THINK e /THINK non finisce mai nel
  contenuto visibile. CLI: `--reasoning-effort`, `--no-thinking` (= `off`);
  server: `reasoning_effort` OpenAI (`none` → `off`, `minimal` e `low` →
  `low`, `medium` e `high` → `high`, `xhigh` → `xhigh`),
  `chat_template_kwargs.enable_thinking` e `reasoning_effort`, budget di
  thinking Anthropic (`0`/disattivato → `off`, < 2048 → `low`, < 16384 →
  `high`, altrimenti `xhigh`); app: scelta dell'effort (solo Qwen4). I budget
  in token di `ReasoningDepth` non si applicano a Qwen4.
- **D12 Immagini con Qwen4.** Non disponibili, come per Qwen3.6: stesso errore
  chiaro in CLI, server e app. Mai accettare un'immagine e poi ignorarla.
- **D13 Contesto per famiglia.** Ogni limite di contesto che oggi legge
  `ArchConfig.gemma4_26B_A4B.maxPositionEmbeddings` legge quello della
  famiglia del modello. Valori nuovi 524.288 e 1.048.576 ammessi solo per
  Qwen4. Il contesto di default resta quello di oggi; 1M solo se scelto e
  ammesso.
- **D14 Sampling.** Default per famiglia ed effort (U4).

## 3.9 Contratti condivisi

**C1 — Nomi.** `GTurboModelFamily.qwen4Moe`, `ModelFamily.qwen4Moe`
(`"qwen4_moe"`), `Qwen4Config`, `Qwen4Tokenizer`, `Qwen4Detokenizer`,
`Qwen4ChatFormat`, `Qwen4ReasoningEffort`, `Qwen4ResponseParser`,
`Qwen4AssistantDecoder`, `Qwen4NgramStore`, `Qwen4Cache`,
`Qwen4ForwardRunner`, `ArchConfig.qwen4_35B_A3B`.

**C2 — Cartelle.**

| Cosa | Dove |
| --- | --- |
| Metal | `Sources/TurboFieldfare/Metal/Qwen4/`: `qwen4_hyper.metal`, `qwen4_norms.metal`, `qwen4_rope.metal`, `qwen4_ple.metal`, `qwen4_indexer.metal`, `qwen4_attention.metal` |
| Wrapper Swift dei kernel | `Sources/TurboFieldfare/Kernels/Qwen4/` |
| Riferimenti CPU | `Sources/TurboFieldfareValidation/Support/Reference/Qwen4/` |
| Runtime | `Sources/TurboFieldfare/Runtime/Inference/Qwen4/`, `Sources/TurboFieldfare/Runtime/KVCache/Qwen4/` |
| Lettura n-gram | `Sources/TurboFieldfare/Infrastructure/Streaming/Qwen4/` |
| Tokenizer e chat | `Sources/TurboFieldfare/Tokenization/Qwen4/` |
| Repack | file nuovi con `Qwen4` nel nome nelle cartelle esistenti di `Sources/TurboFieldfareRepack/Core/` |
| Test | `Tests/<target>/…/Qwen4/`, per esempio `Tests/TurboFieldfare/Core/Kernels/Qwen4/` |
| Golden (in git) | `Tests/Qwen4Fixtures/` (fuori da ogni target di test; percorso ricavato da `#filePath`) |
| Script | `docs/plans/qwen4-migration/tools/` |
| Solo locale (fuori git) | `scratch/qwen4.gturbo`, `scratch/qwen4-reference/`, `scratch/qwen4-venv/`, `scratch/qwen4-facts/`, `scratch/qwen4-mlx/`, `scratch/logs/` |

**C3 — Function constant Metal.** Solo 250–299: S13 250–254, S14 255–259,
S15 260–264, S16 265–269, S17 270–279, S18 280–289, S29 290–299. Gemma usa
fino a 139, Qwen3.6 200–249.

**C4 — Chiavi del manifest Qwen4.**

```json
"modelFamily": "qwen4_moe",
"qwen4": {
  "linearNumKeyHeads": 16, "linearNumValueHeads": 32,
  "linearKeyHeadDim": 128, "linearValueHeadDim": 128, "linearConvKernel": 4,
  "rmsNormEps": 1e-6, "normWeightsShifted": true,
  "deltaNetGate": "sigmoid", "routerDType": "bf16",
  "hcCount": 4, "hcLowRank": 256,
  "indexerHeads": 4, "indexerHeadDim": 128, "indexerBudget": 2048, "indexerCompressRatio": 4,
  "pleLayer": 1, "ngramSize": 3, "ngramHeads": 16, "pleConvKernel": 4, "pleConvDilation": 3,
  "maxPositionEmbeddings": 1048576
}
```

**C5 — File del `.gturbo` Qwen4.**

- `model_weights.bin`: i residenti di 3.4, come per Qwen3.6 (norme e tensori
  BF16 nella forma che il repack di Qwen3.6 usa per gli stessi tipi; il router
  resta BF16).
- `packed_experts/`: un file per layer, un blob per expert (gate, up, down ×
  weight, scales, biases), stride 1.769.472 B, come Qwen3.6.
- `ngram/head_HH.bin` (HH = 00..15): `P_h` record da 72 B (D8).
- `ngram/layout.json`:
  `{"recordBytes": 72, "rowDim": 128, "groupSize": 64, "eosToken": 248044,
  "multipliers": [m0, m1, m2], "heads": [{"file": "head_00.bin", "rows": P_0}, …]}`.
- `tokenizer/`: i file di tokenizer del checkpoint MLX (C6).
- Tutti i file elencati con dimensione e SHA-256 nel manifest, così
  `--verify-install` li controlla.

**C6 — Tokenizer nel `.gturbo`.** Cartella `tokenizer/` con `tokenizer.json`,
`tokenizer_config.json`, `chat_template.jinja` e `generation_config.json`
del checkpoint MLX (gli stessi file che il repack copia per Qwen3.6).

**C7 — Golden in `Tests/Qwen4Fixtures/`.**

| File | Contenuto | Da |
| --- | --- | --- |
| `checkpoint/config.json`, `checkpoint/generation_config.json`, `checkpoint/headers.json` | copie e header (Appendice A) | S1 |
| `checkpoint/ngram_rows.json` | per 64 coppie (testa, riga) scelte da S1, i 72 byte del record in esadecimale | S1 |
| `tokenizer/tokenizer_golden.json` | `[{text, ids, decoded}]` dal riferimento (dati, `allow_special=False`) | S2 |
| `tokenizer/control_golden.json` | `[{text, ids}]` con `allow_special=True` | S2 |
| `chat/chat_golden.json` | `[{name, messages, tools?, options, segments: [{text, special}], ids}]` | S2 |
| `chat/parse_golden.json` | `[{name, ids, tools?, reasoning, content, tool_calls}]` | S2 |
| `model/prompts.json` | i prompt di Appendice D con i loro `ids` | S9 |
| `model/logits_topk.json` | per prompt e posizione: `top_ids` e `top_logits` (20), teacher forcing | S9 |
| `model/logits_last.json` | logit completi dell'ultima posizione di p0, p1, p6 (f16) | S9 |
| `model/greedy.json` | 32 token greedy per i prompt p0–p5 | S9 |
| `model/greedy_fp32.json` | 32 token greedy per p0–p5 di `mlx-lm` in FP32, con i due logit più alti di ogni passo (riferimento del passo 9 di S21) | S21 |
| `model/p6_nll.json` | NLL e top-1 con teacher forcing di `mlx-lm` sui record di p6 in testo semplice (con gli ID) e su p6 in chat | S21 |
| `model/hidden_p0.json` | `H` di p0 dopo l'embedding, dopo i layer 0, 1, 3, 39, e `x` del mixer finale | S9 |
| `model/layer0_internals.json`, `layer1_ple.json`, `layer3_internals.json` | grandezze interne di Appendice D, primi 8 token di p0 | S9 |
| `model/qsa_p6.json` | per 8 posizioni di p6 oltre 2048, in 2 layer: blocchi scelti, punteggi, `x` dopo il layer | S9 |
| `model/rope.json` | uscita di RoPE64 per alcune posizioni fino a 2^20 − 1 | S9 |

Array numerici: `{"shape": [...], "f32b64": "<base64>"}` (float32
little-endian) oppure `"f16b64"` (solo logit completi). Nessun file sopra i
5 MB: se un golden supera, riduci (meno posizioni) e annotalo.

**C8 — Tolleranze.**

- Kernel contro riferimento CPU: le `Tolerance` esistenti (`fp16Reduction`
  5e-3, `fp16ChainedReduction` 1e-2, `quantInt4` 1,5e-3); stato DeltaNet e `H`
  FP32: errore relativo ≤ 1e-4.
- RoPE precisa contro riferimento CPU in Double con lo stesso angolo FP32:
  errore assoluto ≤ 1e-5 prima della conversione FP16, a tutte le posizioni
  provate fino a 2^20 − 1.
- n-gram: righe e indici **identici** (interi); `e` dequantizzato contro
  riferimento: ≤ 1e-6 relativo.
- Indexer: insiemi di blocchi scelti uguali almeno al 98%; ogni blocco diverso
  deve avere un punteggio entro lo 0,5% del 512-esimo.
- Modello contro i golden di `mlx-lm`: coseno dei logit completi ≥ 0,999
  sull'ultima posizione di p0 e p1, ≥ 0,995 su p6 (QSA attiva); top-1 uguale in
  almeno il 98% delle posizioni (teacher forcing) e almeno il 95% delle
  posizioni di p6 oltre 2048; continuazione greedy identica per almeno 4
  prompt su 6 (ogni divergenza spiegata come quasi-pareggio, con i due logit).
- Diagnostica per layer: coseno degli stati ≥ 0,995 dopo i layer 0, 1 e 3;
  ≥ 0,99 dopo il layer 39 e dopo il mixer finale.
- p6 (decisione dell'utente del 2026-12-11, dopo il blocco del passo 8 di
  S21): nei layer profondi anche `mlx-lm` diverge da sé stesso fra il prefill
  e il decode un token alla volta, quindi su p6 i confronti con i golden dei
  layer profondi non distinguono un runner giusto da uno sbagliato. Per p6
  valgono solo: indexer (insiemi ≥ 98%) e `H_out` (≥ 0,995) del layer 3;
  determinismo e `reset()`; il comportamento: con teacher forcing,
  log-probabilità media del token successivo (NLL) entro 0,02 nat per token
  da quella di `mlx-lm` in prefill, e top-1 rispetto al token successivo non
  più di 1 punto percentuale sotto quello di `mlx-lm`, sia su tutte le
  posizioni sia su quelle oltre 2048. La NLL si misura sui record di p6 come
  testo semplice (il contenuto del messaggio utente senza template di chat,
  5.864 token), non su p6 in formato chat: dentro il turno utente il modello
  non è addestrato a prevedere i token, e lì la NLL di `mlx-lm` cambia di
  ~0,1 nat fra bf16 e FP32 o fra prefill e decode (S21, blocco (c) del passo
  8, risolto il 2026-12-11 da Claude su delega dell'utente). La NLL di p6 in
  chat, la regola dello 0,5% sui punteggi dei blocchi, i layer profondi, il
  top-1 contro il golden e il coseno dei logit dell'ultima posizione di p6
  vanno nel report, senza soglia.
- Greedy (S21, passo 9, risolto il 2026-12-11 da Claude su delega
  dell'utente): la continuazione greedy di riferimento è quella di `mlx-lm`
  in FP32 (`greedy_fp32.json`), che coincide in prefill e un token alla
  volta su tutti e sei i prompt. In bf16 la continuazione dipende dal
  percorso numerico: `mlx-lm` stesso, un token alla volta, ripete il proprio
  golden `greedy.json` solo su 2 prompt su 6, e in FP32 su 3. Il confronto
  con `greedy.json` va nel report, senza soglia.

**C9 — Test con il modello o con il tokenizer.** Un helper di test
`Qwen4TestResources` (in `Tests/TurboFieldfare/Core/Runtime/Qwen4/`, creato in
S10) restituisce: l'URL di `scratch/qwen4.gturbo` se `manifest.json` si legge
(primo byte `{`), altrimenti `nil`; la cartella del tokenizer
(`scratch/qwen4.gturbo/tokenizer/`, oppure `scratch/qwen4-reference/tokenizer-compat/`)
o `nil`; l'URL di `Tests/Qwen4Fixtures/`. I test che ne hanno bisogno usano
`@Test(.enabled(if: …))`.

---

# Parte 4 — Le sezioni

Ogni scheda ha la stessa forma: obiettivo, requisiti, cosa leggere, cosa puoi
modificare, passi, criterio di "fatto". Il report è sempre
`docs/plans/qwen4-migration/reports/SN.md` e si può sempre modificare.

### S1 — Verifica dei fatti, file di riferimento e stato dei test ⛔

**Obiettivo.** Confermare i fatti di 3.1–3.5 sui metadati reali, scaricare
(senza eseguirli) i file di riferimento del tokenizer e registrare quali test
falliscono già. Nessun file Swift.

**Requisiti.** Modello reale: no. Download (U1): risposte dell'API di Hugging
Face dei due repository, `config.json`, `generation_config.json`, indice,
header degli shard e pochi KB di tensori (range request); i file di
riferimento di 3.1 (~30 MB).

**Leggi.** Parte 3.1–3.4; in 3.5 "Hash n-gram"; Appendice A.

**Puoi modificare.** `docs/plans/qwen4-migration/tools/` (file nuovi
`headers.py`, `facts.py`, `ngram_consts.py`, `fetch_reference.py`),
`Tests/Qwen4Fixtures/checkpoint/`; in locale `scratch/qwen4-facts/` e
`scratch/qwen4-reference/`.

**Passi.**

1. Crea `tools/headers.py` dall'Appendice A. Scarica in `scratch/qwen4-facts/`
   la risposta dell'API, `config.json`, `generation_config.json`,
   `model.safetensors.index.json` e gli header. Confronta revisione e SHA-256
   dell'indice con 3.1. Copia `config.json`, `generation_config.json` e
   `headers.json` in `Tests/Qwen4Fixtures/checkpoint/` (C7).
2. `tools/facts.py`: dagli header e da `config.json` verifica i nomi di 3.3
   per tutti i 40 layer (lineari e di attention secondo la maschera), forme e
   dtype, quali tensori sono quantizzati e quali BF16, l'assenza di `mtp.*` e
   della torre visiva, le 16 tabelle n-gram con `P_h` righe, i byte per expert
   e i totali di 3.4 (residenti, expert, n-gram), i valori di 3.2.
3. Norme: con range request (`fetch` di Appendice A) leggi i byte BF16 di
   `model.layers.0.attn_hyper_connection.hc_norm.weight`,
   `model.hyper_connection_mixer.hc_norm.weight`,
   `model.layers.3.self_attn.q_norm.weight`,
   `model.layers.3.self_attn.indexer.k_layernorm.weight`,
   `model.layers.1.ple.norm_key.weight` e
   `model.layers.0.linear_attn.norm.weight`; media e deviazione standard;
   conferma `normWeightsShifted = true` (3.3). Annota forma e dtype di
   `linear_attn.conv1d.weight`, `ple.conv1d.weight`, `A_log`, `dt_bias`.
4. Costanti dell'hash: `tools/ngram_consts.py` (Appendice A) ricalcola `m0–m2`
   e `P_h` con la regola di 3.5 e li confronta con la lista. Poi leggi con
   range request 64 record n-gram (4 per testa: righe 0, 1, una centrale,
   `P_h − 1`; per ciascuna i 64 B di `weight`, i 4 B di `scales` e i 4 B di
   `biases`) e salvali in `Tests/Qwen4Fixtures/checkpoint/ngram_rows.json`
   come `[{head, row, record_hex}]`, con il record da 72 B composto come in D8.
5. `tools/fetch_reference.py`: scarica i file di riferimento di 3.1 dal
   repository `Qwen/Qwen4-35B-A3B` alla revisione pinnata in
   `scratch/qwen4-reference/` (cartella nuova e vuota; `tokenizer-compat/` come
   sottocartella) e stampa dimensione e SHA-256 di ciascuno. **Non eseguirli e
   non importarli.** Con `python3 -I` leggi solo come dati JSON: il
   `tokenizer.json` del checkpoint MLX (scaricalo in `scratch/qwen4-facts/`)
   e quello di `tokenizer-compat/`; annota se sono identici, normalizer,
   pre-tokenizer (la regex deve essere quella di 3.6), numero di voci del
   vocabolario (248.044) e di merge (247.587), ID dei token di 3.6.
6. Esegui la suite completa (`Scripts/test.sh`, con `bg.sh`) ed elenca nel
   report i test che falliscono: è la "baseline".
7. Nel report: tabella "fatto | piano | osservato | esito"; sezione
   "Decisioni dell'utente" con la riga `- Approvazione U9: in attesa` e gli
   SHA-256 dei file da approvare. Se tutto coincide: `Stato: Completata`. Se
   qualcosa differisce: `Stato: Bloccata` con la correzione proposta.

**Fatto quando.** Tutti i fatti hanno un esito; costanti dell'hash e norme
confermate; file di riferimento scaricati con i loro SHA; baseline registrata;
script committati.

### S2 — Golden di tokenizer, chat e parser

**Obiettivo.** Produrre con il codice di riferimento di Qwen i golden con cui
S10–S12 confronteranno il codice Swift.

**Requisiti.** Modello reale: no. Il report di S1 contiene la riga
`- Approvazione U9: sì`, scritta dall'utente; se no: `Bloccata (manca
l'approvazione U9)`. Download: i pacchetti Python di U1 nel venv (non `mlx`).

**Leggi.** Parte 3.6; C7; Appendice B; `scratch/qwen4-reference/README-tokenizer.md`.
Di `encoding_qwen4.py` leggi con `grep -n` e `sed -n` solo le funzioni che
ti servono.

**Puoi modificare.** `docs/plans/qwen4-migration/tools/` (file nuovi
`tok_golden.py`, `chat_golden.py`, `parse_golden.py`,
`cases/tokenizer_cases.json`, `cases/control_cases.json`,
`cases/chat_cases.json`, `cases/parse_cases.json`);
`Tests/Qwen4Fixtures/tokenizer/`, `Tests/Qwen4Fixtures/chat/`.

**Passi.**

1. Controlla la riga di approvazione e che gli SHA-256 dei file in
   `scratch/qwen4-reference/` siano quelli del report di S1 (se no: Bloccata).
2. Venv: `python3 -m venv scratch/qwen4-venv`, poi
   `scratch/qwen4-venv/bin/pip install "transformers>=5.24" tokenizers tiktoken jinja2 huggingface_hub numpy`
   (niente `torch`). Annota le versioni. Gli script girano sempre con le
   variabili di Appendice B (`HF_HUB_OFFLINE=1`, cache in `scratch/`).
3. Pipeline nel report: confronta la regex `pat_str` di `tokenization_qwen4.py`
   con quella di `tokenizer.json` (uguaglianza di stringa) e annota normalizer,
   modello, decoder.
4. Casi del tokenizer, almeno 80 testi: italiano, inglese, cinese, giapponese,
   arabo, devanagari, emoji (anche composte), lettere con segni combinanti
   separati (`\p{M}`), codice, spazi, tab e a capo multipli, `\r\n`, numeri
   lunghi, contrazioni in maiuscolo (`'S`, `'LL`), i testi dei token di
   controllo e di un token "reserved" scritti come testo, una parola di 5.000
   caratteri, la stringa vuota. Golden in modo dati con `tools/tok_golden.py`
   (riferimento `tokenize_segment(text, allow_special=False)` e `decode`). Lo
   stesso script tokenizza con `tokenizers` e il `tokenizer.json` del
   checkpoint i testi senza token di controllo: se un solo caso differisce,
   `Bloccata` (D10 si basa su `tokenizer.json`), con i casi nel report.
   Poi almeno 20 testi con token di controllo in modo controllo
   (`allow_special=True`) → `control_golden.json`.
5. Casi della chat, almeno 24 conversazioni: senza e con system; `developer`;
   1 e 3 tool (schemi annidati, Unicode nelle descrizioni, ordine delle chiavi
   non alfabetico); risultati dei tool con `tool_call_id` in ordine diverso
   dalle chiamate; più tool call con argomenti stringa, numero, oggetto,
   array, booleano; storia con ragionamento con `preserve_thinking` vero e
   falso; ogni effort; `enable_thinking` vero e falso; con e senza prompt di
   generazione; testo dell'utente che contiene i testi dei token di controllo;
   contenuto come lista di parti di testo; contenuto assistant con spazi
   esterni; ragionamento vuoto. Più 4 casi d'errore (effort in conflitto,
   ruolo sconosciuto, effort sconosciuto, argomenti non validi) con il tipo di
   errore. `tools/chat_golden.py` scrive segmenti e ID e controlla che
   `to_tokens(segmenti)` coincida con `apply_chat_template(..., tokenize=True)`.
6. Casi del parser, almeno 16 corpi generati (come ID, costruiti con segmenti):
   solo ragionamento; ragionamento e contenuto; 1 e 2 tool call; valori come
   `75001` con schema `string` e con schema `integer`; valori su più righe;
   /THINK mancante e tool call incompleta (errori); testo dopo IM_END.
   `tools/parse_golden.py` scrive il risultato di
   `parse_assistant_response_ids` (`raw`) e, per i casi con tool, quello di
   `parse_response(..., tools=tools)` del tokenizer di `tokenizer-compat/`
   (`typed`).
7. Rilancia i tre script e controlla che l'output sia identico.

**Fatto quando.** I golden di C7 per tokenizer, chat e parser sono in
`Tests/Qwen4Fixtures/`; pipeline, versioni e regex nel report.

### S3 — Contratti: famiglia, manifest, configurazione

**Obiettivo.** Il formato e il runtime riconoscono e validano un manifest
Qwen4, senza alcuna logica di inferenza. Gemma e Qwen3.6 invariati.

**Requisiti.** Modello reale: no. Download: nessuno.

**Leggi.** 3.7 (righe Format, ModelTypes, ManifestReader, `Model+Qwen.swift`);
D1, D2; C1, C4. Con `grep -n`: `GTurboManifestV1.swift`,
`GTurboModelFamilyV1.swift`, `ModelTypes.swift`, `ManifestReader.swift`,
`QwenHybridConfig.swift` (come esempio); i test in `Tests/TurboFieldfareFormat/`
e `Tests/TurboFieldfareFormatCompatibility/`.

**Puoi modificare.** `Sources/TurboFieldfareFormat/GTurboManifestV1.swift`,
`GTurboModelFamilyV1.swift`; `Sources/TurboFieldfare/Infrastructure/ModelIO/ModelTypes.swift`
(solo aggiunte), `ManifestReader.swift`, file nuovo `Qwen4Config.swift` nella
stessa cartella; in `Runtime/Inference/Qwen/Model+Qwen.swift` **solo** il
corpo di `family(of:)`, che diventa `return ModelFamily(rawValue: name) ?? .gemma4`
(eccezione documentata al controllo di 2.3: il diff deve mostrare solo quella
riga); i file in cui il compilatore chiede un ramo nuovo in uno `switch` sulla
famiglia, solo per quel ramo (passo 4); test in `Tests/TurboFieldfareFormat/`,
`Tests/TurboFieldfareFormatCompatibility/`,
`Tests/TurboFieldfare/Core/Infrastructure/ModelIO/Qwen4/`.

**Passi.**

1. Formato: `GTurboModelFamily.qwen4Moe` e il blocco opzionale `qwen4` (C4)
   con default `nil` nell'inizializzatore, così le chiamate esistenti
   compilano invariate. Test: ogni fixture di
   `Tests/TurboFieldfareFormatCompatibility/Fixtures/v1` si decodifica e si
   ricodifica come prima; un manifest Qwen4 fa andata e ritorno identico.
2. Runtime: `ModelFamily.qwen4Moe`, `Qwen4Config.qwen4_35B_A3B`,
   `ArchConfig.qwen4_35B_A3B` (D1, D2).
3. `ManifestReader`: un manifest Qwen4 si valida contro le costanti Qwen4; un
   campo diverso dà `archMismatch` con il nome del campo (per esempio
   `qwen4.indexerBudget`); un manifest Qwen4 senza blocco `qwen4` dà un errore
   chiaro. La riga di `family(of:)`. I percorsi Gemma e Qwen3.6 restano
   identici.
4. Compila. Per ogni `switch` sulla famiglia che il compilatore segnala come
   non esaustivo, aggiungi il ramo `.qwen4Moe` che **fallisce in modo chiuso**
   (l'errore esistente più vicino, per esempio `archMismatch` su
   `modelFamily`, o "Qwen4 support is not available in this build yet").
   Elenca nel report file, riga e comportamento: le schede successive li
   completano.
5. Test di fallimento chiuso: un manifest Qwen4 con `modelFamily`
   `qwen3_5_moe` viene rifiutato; una famiglia sconosciuta viene rifiutata con
   un messaggio chiaro; caricare un modello Qwen4 con `Model.load` dà l'errore
   del passo 4 (non un crash e non un caricamento come Gemma).

**Fatto quando.** Test di formato e di ModelIO verdi; fixture Gemma e Qwen3.6
identiche; il controllo di 2.3 mostra solo la riga autorizzata.

### S4 — Catalogo: variante `qwen4`

**Obiettivo.** L'installer conosce il checkpoint Qwen4 pinnato. Nessuna
installazione e nessun cambiamento visibile nell'app.

**Requisiti.** Modello reale: no. Download: nessuno.

**Leggi.** D9; 3.1; `SupportedModelVariant.swift` (come è fatto `qwen36`);
con `grep -rn "case .qwen36" Sources`: i quattro file con uno `switch` sulle
varianti; `git show 86b5c92` (la guardia di Qwen3.6 in `main.swift`) e
`git show 6ae6210` (il filtro dei selettori per Qwen3.6), dal piano
precedente.

**Puoi modificare.** `Sources/TurboFieldfareRepack/Core/Remote/SupportedModelVariant.swift`;
`Sources/TurboFieldfareRepack/Command/main.swift` (testo di aiuto e la
guardia del passo 2);
`Sources/TurboFieldfareCLI/ModelVariant.swift`,
`Sources/TurboFieldfareServer/Core/ServerModelVariant.swift`,
`Sources/TurboFieldfareApp/Core/Installation/AppModelVariant.swift`,
`Sources/TurboFieldfareApp/Core/Configuration/MacAppSettings.swift`,
`Sources/TurboFieldfareApp/MacPresentation/AccessibilityID.swift` e ogni
altro file dove il compilatore chiede di gestire il nuovo `case` (solo i rami
minimi del passo 3, niente funzionalità nuove);
`Sources/TurboFieldfareApp/Mac/App/TurboFieldfareMacApp.swift` e
`Sources/TurboFieldfareApp/Mac/Diagnostics/InspectorView.swift` (solo la
lista filtrata del passo 4); test in `Tests/TurboFieldfareRepack/Core/` e
`Tests/TurboFieldfareApp/`.

**Passi.**

1. `case qwen4`: nome "Qwen4 35B-A3B (4-bit)", etichetta breve "Qwen4",
   repository, revisione e SHA dell'indice di 3.1, download 31.285.901.954 B,
   byte installati stimati 31.300.000.000 (S8 mette il valore misurato),
   cartella `qwen4.gturbo`, memoria minima consigliata uguale a `qwen36`,
   famiglia `qwen4Moe`, nessuna companion visiva.
2. `--variant qwen4` accettato; l'aiuto lo elenca da `allCases`. Guardia in
   `main.swift`, come `86b5c92`: subito dopo il parsing degli argomenti, con
   `qwen4` il repack esce con codice diverso da 0 e il messaggio "Qwen4
   installation is not implemented yet", sia per l'installazione sia per
   `--dry-run`, prima di qualsiasi accesso alla rete. S6 la toglie.
3. Rami minimi, solo dove il compilatore li chiede:
   - `MacAppSettings.swift`: i rami `qwen4` non leggono né scrivono i valori
     salvati di Gemma o di Qwen3.6. In lettura restituiscono i default della
     famiglia (`defaultSampling`, thinking attivo,
     `AppReasoningDepth.familyDefault`, nessun percorso); in scrittura non
     fanno niente. Le chiavi proprie di Qwen4 sono di S27.
   - `AccessibilityID.swift`: un ID nuovo `settingsModelVariantQwenFour`
     (solo lettere, come gli altri).
   - `AppModelVariant.swift`: dove serve un valore della famiglia (sampling
     di default e simili) usa quello di `qwen36`; `modelFootprint` di `qwen4`
     è `.qwen36Provisional`. Sono valori provvisori: la variante è nascosta
     (passo 4) e S3 ne rifiuta il caricamento; S27 li sostituisce con quelli
     di Qwen4 (U4, D14) e con il footprint di S23.
4. App: la variante non compare nei due selettori finché S27 non toglie il
   filtro. In `SupportedModelVariant.swift` una lista nuova,
   `appPickerVariants`: tutte le varianti tranne `qwen4` (Gemma e Qwen3.6
   restano visibili; `gemma4Variants` non basta, nasconderebbe anche
   Qwen3.6). I due `ForEach` dei selettori iterano quella lista invece di
   `allCases`.
5. Test: catalogo (valori, ID, cartella) come quelli di `qwen36`; `allCases`
   contiene `qwen4`; `appPickerVariants` è `[.int4, .int8, .qwen36]`;
   aggiorna gli elenchi esatti di varianti che il nuovo `case` cambia (per
   esempio `theAppOffersEveryCatalogVariant` in
   `Tests/TurboFieldfareApp/Core/Installation/AppModelVariantInstallationTests.swift`).
   Le suite che girano su tutte le varianti girano anche con `qwen4`: se una
   fallisce solo per i valori provvisori del passo 3, escludi `qwen4` da
   quella suite con un commento che rimanda a S27. Le attese di Gemma e
   Qwen3.6 non cambiano.

**Fatto quando.** Test verdi;
`swift run -c release TurboFieldfareRepack --variant qwen4 --dry-run --output scratch/qwen4.gturbo`
esce subito con il messaggio della guardia, senza rete (output e codice di
uscita nel report); Gemma e Qwen3.6 invariati, selettori compresi.

### S5 — Repack 1: lettura di `config.json` e manifest Qwen4

**Obiettivo.** Dal `config.json` del checkpoint il repack costruisce `arch` e
il blocco `qwen4` del manifest e rifiuta ogni valore diverso dal previsto.

**Requisiti.** Modello reale: no. Download: nessuno.

**Leggi.** 3.2; D1; C4; `ArchInfoQwen35.swift` e `ArchInfo.swift` (con
`grep -n`); `Tests/Qwen4Fixtures/checkpoint/config.json`.

**Puoi modificare.** File nuovo
`Sources/TurboFieldfareRepack/Core/Format/ArchInfoQwen4.swift`; in
`ArchInfo.swift` solo il dispatch per `model_type`; test in
`Tests/TurboFieldfareRepack/Core/Qwen4/` (modello: `Core/Qwen/QwenConfigManifestTests.swift`).

**Passi.**

1. `ArchInfoQwen4`: legge da `text_config` tutte le chiavi di 3.2 (comprese
   `hc_*`, `indexer_*`, `ngram_*`, `ple_*`, `output_gate_type`,
   `max_position_embeddings`, `layer_types`) e le confronta con le costanti di
   D1 e C4; un valore diverso è un errore con il nome della chiave.
2. Dispatch su `model_type` `qwen4_moe`. `qwen3_5_moe` e Gemma invariati.
3. Test con la fixture: manifest atteso campo per campo; per 6 chiavi
   alterate (per esempio `indexer_budget`, `hc_count`, `ngram_size`,
   `output_gate_type`) un errore chiaro.

**Fatto quando.** Test verdi; nessun test di Gemma o Qwen3.6 cambiato.

### S6 — Repack 2: mappa dei tensori, pesi residenti, expert e dry-run

**Obiettivo.** Il repack sa dove va ogni tensore di Qwen4 tranne le tabelle
n-gram (S7) e `--dry-run` mostra il piano completo.

**Requisiti.** Modello reale: no. Download: metadati (solo con `--dry-run`).

**Leggi.** 3.3, 3.4; C5, C6; `RepackPlanner.swift` (`classify`, con
`grep -n`), il percorso Qwen3.6 nel planner (`grep -n "switch_mlp\|qwen" `),
`RemoteStreamingRepacker.swift` (lista dei file del tokenizer, con
`grep -n`); `Tests/Qwen4Fixtures/checkpoint/headers.json`.

**Puoi modificare.** `Sources/TurboFieldfareRepack/Core/Planning/` (file
nuovi con `Qwen4` nel nome e il dispatch nel planner),
`RemoteStreamingRepacker.swift` (solo la scelta per famiglia);
`Sources/TurboFieldfareRepack/Command/main.swift` (solo per togliere la
guardia di S4); test in
`Tests/TurboFieldfareRepack/Core/Qwen4/` (modelli: `Core/Qwen/QwenRepackMapTests.swift`,
`QwenTensorNameClassificationTests.swift`).

**Passi.**

1. Classificazione: expert da `.mlp.switch_mlp.` (come Qwen3.6, stride
   1.769.472); tabelle n-gram da `.ple.ple_embedding.ngram_embedding.` in una
   classe propria, per ora esclusa dal piano con un errore "n-gram tables are
   packed by S7" solo se si tenta l'installazione; tutto il resto residente in
   `model_weights.bin`, con il router BF16 lasciato BF16 e le norme e i
   tensori BF16 trattati come per Qwen3.6.
2. Tokenizer: i file di C6.
3. Test offline con la fixture degli header: byte residenti 1.621.875.968
   (più l'allineamento che il formato aggiunge: annotalo), 40 file di expert
   da 256 × 1.769.472 B, n-gram 11.520.222.192 B in 16 tabelle; ogni tensore
   classificato una sola volta; nessun tensore ignorato.
4. Togli da `main.swift` la guardia di S4 ("Qwen4 installation is not
   implemented yet"): da qui l'installazione si ferma sull'errore n-gram del
   passo 1 fino a S7. Poi
   `swift run -c release TurboFieldfareRepack --variant qwen4 --dry-run --output scratch/qwen4.gturbo`:
   output nel report (dimensioni per classe, numero di file).

**Fatto quando.** Test verdi; dry-run reale nel report.

### S7 — Repack 3: tabella n-gram su SSD

**Obiettivo.** Il repack scrive le tabelle n-gram nel formato di D8 e C5, con
ripresa e verifica come il resto dell'installazione.

**Requisiti.** Modello reale: no. Download: header e pochi KB.

**Leggi.** D8; C5; 3.3 (righe n-gram); in `RemoteStreamingRepacker.swift`
(con `grep -n`) come scarica a intervalli, scrive, registra gli intervalli
completati per `--resume` e calcola gli SHA; come `--verify-install` controlla
i file (`Sources/TurboFieldfareRepack/Core/Verification/VerifiedInstallTool.swift`);
come scrivono i writer (`Sources/TurboFieldfareRepack/Core/Writing/`); la
sorgente sintetica dei test (`Tests/TurboFieldfareRepack/Core/Support/SyntheticSnapshot.swift`)
e un test che la usa (`grep -rln "SyntheticSnapshot" Tests | head -n 3`).

**Puoi modificare.** File nuovi `Qwen4NgramWriter.swift` (e simili) in
`Sources/TurboFieldfareRepack/Core/Writing/`; l'aggancio nel repacker e nel
verificatore; test in `Tests/TurboFieldfareRepack/Core/Qwen4/`.

**Passi.**

1. Impacchettatore per una testa: scarica per intero `scales` e `biases`
   (circa 40 MB l'uno), poi `weight` a intervalli (per esempio 1.048.576 righe
   = 64 MiB) e scrive i record da 72 B in ordine. Memoria massima ~200 MB.
   Ogni intervallo scritto è registrato come completato, così `--resume`
   riparte dal primo intervallo mancante.
2. `ngram/layout.json` (C5) con le costanti di 3.5 e le righe per testa; file
   n-gram nel manifest con dimensione e SHA-256; `--verify-install` li
   controlla.
3. Test: la funzione che compone il record, sui 64 record di
   `Tests/Qwen4Fixtures/checkpoint/ngram_rows.json` (dai tre pezzi al record
   identico); con la sorgente finta, una testa piccola (1.000 righe) scritta,
   interrotta a metà e ripresa dà lo stesso file; un file n-gram troncato
   fallisce la verifica.
4. Dry-run reale: ora elenca anche i 16 file n-gram.

**Fatto quando.** Test verdi; dry-run completo nel report.

### S8 — Installazione reale di `qwen4.gturbo`

**Obiettivo.** `scratch/qwen4.gturbo` installato e verificato.

**Requisiti.** Modello reale: installa. Download: ~31,3 GB (U1). Spazio libero
almeno 40 GB.

**Leggi.** 2.4; 3.4; C5; Appendice C.

**Puoi modificare.** `SupportedModelVariant.swift` (byte installati misurati)
e `Tests/TurboFieldfareRepack/Core/Remote/SupportedModelVariantTests.swift`; `docs/plans/qwen4-migration/tools/check_ngram_rows.py` (nuovo).

**Passi.**

1. Controlli di 2.4 (tranne il manifest, che ancora non c'è) e `df -h .`.
2. Installazione con `bg.sh`:
   `bg.sh start S8-install swift run -c release TurboFieldfareRepack --variant qwen4 --output scratch/qwen4.gturbo`.
   Se si interrompe: stesso comando con `--resume`. Annota durata e velocità.
3. `swift run -c release TurboFieldfareRepack --verify-install --input-gturbo scratch/qwen4.gturbo`:
   exit 0. Annota numero di file e byte totali.
4. `tools/check_ngram_rows.py`: legge dal `.gturbo` i 64 record di
   `ngram_rows.json` (72 B all'offset `riga · 72`) e li confronta: tutti
   identici.
5. Byte installati misurati in `SupportedModelVariant` e nel suo test.

**Fatto quando.** Verifica dell'installazione e dei record passata; valori nel
report.

### S9 — Golden del modello con `mlx-lm` ⛔

**Obiettivo.** Golden del modello (logit, greedy, stati e grandezze interne,
QSA, RoPE) e conferma delle formule di 3.5.

**Requisiti.** Modello reale: no (`mlx-lm`). Il report di S1 contiene
`- Approvazione U9: sì`. Mac con almeno 36 GB di RAM; spazio libero almeno
40 GB; nessun processo di 2.4. Download (U1): `mlx` e `mlx-lm` al commit
pinnato, checkpoint MLX in `scratch/qwen4-mlx/`.

**Leggi.** 3.5; C7, C8; Appendice D. Del codice di `mlx-lm` (nel venv) leggi
con `grep -n` e `sed -n` solo le parti che il passo 2 elenca.

**Puoi modificare.** `docs/plans/qwen4-migration/tools/` (file nuovi
`fetch_mlx.py`, `make_model_golden.py`, `make_long_prompt.py`,
`cases/model_prompts.json`); `Tests/Qwen4Fixtures/model/`.

**Passi.**

1. Pacchetti: `scratch/qwen4-venv/bin/pip install "mlx==0.32.5" "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@7b35ab57159442082a64f0a8282ea61b4940cd17"`
   (se `mlx==0.32.5` non esiste per il tuo Python, la versione più vicina che
   `mlx-lm` accetta; annota le versioni). Checkpoint con `tools/fetch_mlx.py`
   (`snapshot_download` alla revisione pinnata, `local_dir=scratch/qwen4-mlx`,
   con `bg.sh`); controlla SHA dell'indice e dimensioni degli shard (3.1).
2. Mappa del codice di riferimento, nel report: firma di `load` (parametro
   `lazy`), come `model_type` `qwen4_moe` arriva a `qwen4_exp`, i nomi dei
   moduli (`model.model.layers[i].ple.ple_embedding.ngram_embedding[h]`,
   `attn_hyper_connection`, `self_attn.indexer`, `hyper_connection_mixer`),
   dove si calcolano la selezione QSA e l'hash.
3. `tools/make_long_prompt.py` scrive il prompt p6 (Appendice D) e
   `cases/model_prompts.json` con p0–p6.
4. `tools/make_model_golden.py` (Appendice D): carica con `lazy=True`,
   sostituisce le tabelle n-gram con letture dal disco prima di valutare i
   pesi, e produce i file di C7. Lancialo con `bg.sh` dentro
   `/usr/bin/time -l`: annota il picco di memoria (deve restare sotto i 26 GB;
   se lo supera, fermati).
5. Confronta le formule di 3.5 con il codice letto (struttura del layer, GR,
   PLE, hash, indexer, MoE, gate sigmoide del DeltaNet, RoPE): nel report
   "Correzioni al piano: no", oppure "sì" con l'elenco preciso. Confronta
   anche le righe n-gram di p0 calcolate dal codice di riferimento con quelle
   della formula di 3.5 (devono coincidere).
6. Determinismo: rilancia solo p0 e controlla che i logit siano identici.
7. Controlla che nessun file superi i 5 MB (C7) e committa i golden.

**Fatto quando.** Golden di C7 in `Tests/Qwen4Fixtures/model/`; formule
confermate o correzioni elencate; picco di memoria nel report.

### S10 — Tokenizer Qwen4 in Swift

**Obiettivo.** `Qwen4Tokenizer` e `Qwen4Detokenizer` identici al riferimento
su tutti i golden.

**Requisiti.** Modello reale: no (il tokenizer viene da
`scratch/qwen4.gturbo/tokenizer/` o da `scratch/qwen4-reference/tokenizer-compat/`).

**Leggi.** 3.6 (token e tokenizzazione); D10; C9; report S2 (pipeline);
`QwenTokenizer.swift` e `QwenDetokenizer.swift` di Qwen3.6 solo con
`grep -n` (come modello di stile e di API, senza riusarli).

**Puoi modificare.** File nuovi in `Sources/TurboFieldfare/Tokenization/Qwen4/`;
test in `Tests/TurboFieldfare/Core/Tokenization/Qwen4/`; l'helper C9 in
`Tests/TurboFieldfare/Core/Runtime/Qwen4/Qwen4TestResources.swift`.

**Passi.**

1. Caricamento di `tokenizer.json`: vocabolario (stringhe byte-level → ID),
   rango delle merge, token aggiunti; controllo della pipeline (D10): ogni
   differenza è un errore chiaro al caricamento.
2. Pre-tokenizer con `NSRegularExpression` e la regex di 3.6; verifica con
   test mirati `\p{M}`, il lookahead `(?!\S)`, le contrazioni in maiuscolo.
3. BPE byte-level con cache per parola; `encodeData(_:)` (mai token
   speciali) e `encodeControl(_:)` (riconosce i testi esatti degli ID
   248044–248319, poi BPE sul resto).
4. `Qwen4Detokenizer`: byte dei token → UTF-8 in streaming (`push`/`flush`
   come `QwenDetokenizer`), senza perdere caratteri spezzati tra token.
5. Test: `tokenizer_golden.json` e `control_golden.json` identici al 100%;
   decodifica identica; una prova di velocità su 1 MB di testo (tempo nel
   report, nessuna soglia).

**Fatto quando.** Test verdi su tutti i golden.

### S11 — Formato chat Qwen4 in Swift

**Obiettivo.** `Qwen4ChatFormat` produce gli stessi segmenti e gli stessi ID
del riferimento, e costruisce le continuazioni in coda alla cache.

**Requisiti.** Modello reale: no.

**Leggi.** 3.6; D11; `chat_golden.json` (con `python3 -I`, solo struttura);
in `QwenChatFormat.swift` con `grep -n`: `QwenChatValue` (si riusa) e le
funzioni di continuazione di Qwen3.6 (nomi e firme); il protocollo
`ChatTokenizer` (`grep -rn "protocol ChatTokenizer" Sources`).

**Puoi modificare.** File nuovi in `Sources/TurboFieldfare/Tokenization/Qwen4/`;
test in `Tests/TurboFieldfare/Core/Tokenization/Qwen4/`.

**Passi.**

1. Tipi: messaggio (ruolo, contenuto testo o parti di testo, ragionamento,
   tool call con id, nome e argomenti `QwenChatValue`, `tool_call_id`), tool
   (`QwenChatValue`), opzioni (effort, `enable_thinking`, `preserve_thinking`,
   prompt di generazione). `Qwen4ReasoningEffort` con la normalizzazione di
   3.6 (errori per le combinazioni non valide).
2. Serializzazione JSON come Python `json.dumps(..., ensure_ascii=False)`:
   separatori `, ` e `: `, chiavi nell'ordine, numeri come Python (interi senza
   punto, float con la `repr` di Python), escape come Python.
3. Rendering in segmenti (3.6) e ID (dati con `encodeData`, controllo con
   `encodeControl`); riordino dei risultati dei tool; `preserve_thinking`.
4. Continuazioni: nuovo turno utente e risultati dei tool, in coda ai token in
   cache, con la stessa convenzione di Qwen3.6 sul token di stop (IM_END non
   entra nella KV: la continuazione comincia con IM_END). Test: render
   completo di (storia + turno nuovo) = token in cache + continuazione, quando
   il turno assistant non ha spazi esterni da togliere.
5. Test su tutti i casi di `chat_golden.json`: segmenti e ID identici; gli
   errori attesi.

**Fatto quando.** Test verdi su tutti i golden.

### S12 — Parser del ragionamento e delle tool call

**Obiettivo.** Dalla sequenza di ID generati: ragionamento, contenuto e tool
call, anche in streaming, come il riferimento.

**Requisiti.** Modello reale: no.

**Leggi.** 3.6 ("Risposta del modello"); D11; `parse_golden.json`; in
`QwenAssistantDecoder.swift`, `QwenReasoningSplitter.swift` e
`QwenToolCallParser.swift` con `grep -n`: tipi di evento prodotti
(`StructuredAssistantEvent`) e protocollo adottato.

**Puoi modificare.** File nuovi in `Sources/TurboFieldfare/Tokenization/Qwen4/`;
test in `Tests/TurboFieldfare/Core/Tokenization/Qwen4/`.

**Passi.**

1. `Qwen4ResponseParser`: confini per ID (THINK, /THINK, TOOL_CALL, /TOOL_CALL,
   IM_END), corpo delle tool call con le regex di 3.6, valori con le regole
   di 3.6 (schema del tool se c'è la proprietà, altrimenti `json.loads` o
   testo).
2. `Qwen4AssistantDecoder`: stessa interfaccia ed eventi di
   `QwenAssistantDecoder`, incrementale (delta di ragionamento, delta di
   contenuto, tool call alla chiusura).
3. Test: tutti i casi di `parse_golden.json` (`raw` senza tool, `typed` con
   tool); in streaming, spezzando dopo ogni token, stesso risultato; errori
   chiari per blocchi incompleti.

**Fatto quando.** Test verdi.

### S13 — Kernel 1: hyper-connection e mixer finale

**Obiettivo.** Kernel Metal per il Gated Residual, l'inject, la copia
iniziale in `H` e il mixer finale, verificati contro il riferimento CPU.

**Requisiti.** Modello reale: no.

**Leggi.** In 3.5: notazione, "Embedding, struttura del layer, testa",
"Gated Residual"; D4, D5; C2, C3. Con `grep -n`: `Kernels/Qwen/QwenNorms.swift`
(struttura di un wrapper), `Kernels/Quant/DequantInt4GEMV.swift` (firme e
vincoli su `m` e `n`), `Infrastructure/Metal/MetalContext.swift` righe
~140–190; un test di kernel Qwen3.6 come modello
(`ls Tests/TurboFieldfare/Core/Kernels/Qwen/`); lo stile dei riferimenti in
`Sources/TurboFieldfareValidation/Support/Reference/Qwen/`.

**Puoi modificare.** `Sources/TurboFieldfare/Metal/Qwen4/qwen4_hyper.metal`;
`Sources/TurboFieldfare/Kernels/Qwen4/Qwen4HyperConnection.swift`;
`Sources/TurboFieldfareValidation/Support/Reference/Qwen4/`;
`MetalContext.swift` (solo il modulo `qwen4_hyper` in coda alle due liste);
test in `Tests/TurboFieldfare/Core/Kernels/Qwen4/`.

**Passi.**

1. Cartella `Metal/Qwen4/`, modulo `qwen4_hyper` registrato in coda. Build e
   un test esistente di Qwen3.6 e uno di Gemma (con `--filter`) ancora verdi.
2. Riferimento CPU: copia in `H`, `RMSNormG`, GR completo (con pesi
   dequantizzati in FP32), inject, mixer finale.
3. Kernel, tutti con il numero di token `T` come parametro:
   `qwen4_hc_tile` (embedding FP16 → `H` FP32); `qwen4_hc_norm` (`H` →
   `n` FP16); proiezioni `W_down` e `W_up` con `DequantInt4GEMV` se accetta
   `m` = 260 o 256 e `n` = 8192 o 256 (altrimenti un GEMV `qwen4_`, e annotalo);
   `qwen4_hc_act` (`a` FP16 e `inj` FP32 da `d`); `qwen4_hc_mix` (`x` FP16);
   `qwen4_hc_inject` (`H_m += inj_m · y`, in FP32). Il mixer finale usa gli
   stessi kernel senza `inj`.
4. Test con dimensioni piccole (4 × 64, rango 16) e reali, `T` = 1 e 7:
   uscite FP16 entro C8, `H` con errore relativo ≤ 1e-4; una catena di 3
   GR + inject.

**Fatto quando.** Test verdi; errori massimi nel report.

### S14 — Kernel 2: norma gated sigmoide e router BF16

**Obiettivo.** Le due differenze locali da Qwen3.6: la norma gated del
DeltaNet con la sigmoide e il router in BF16.

**Requisiti.** Modello reale: no.

**Leggi.** In 3.5 "Layer lineare" e "Blocco MoE"; D4; C3. Con `grep -n`:
`Kernels/Qwen/QwenNorms.swift` (`encodeGatedPerHead`),
`Metal/Qwen/qwen_norms.metal` (il kernel gated, per imitarlo),
`Kernels/Qwen/QwenRouter.swift` e il suo kernel (tipo dei logit in ingresso,
softmax sui soli 8 o su tutti).

**Puoi modificare.** `Metal/Qwen4/qwen4_norms.metal`,
`Kernels/Qwen4/Qwen4Norms.swift`, `Kernels/Qwen4/Qwen4Router.swift`;
riferimenti in `Reference/Qwen4/`; `MetalContext.swift` (modulo `qwen4_norms`);
test.

**Passi.**

1. `qwen4_gated_rmsnorm_sigmoid`: per testa (128), peso condiviso, gate
   `sigmoid(z)` calcolato in FP32; `T` token.
2. `qwen4_gemv_bf16_f32`: `W` BF16 `[m][n]` per `x` FP16 → `y` FP32, anche
   per `T` token.
3. Top-8 del router: se `QwenRouter.encodeTopK` accetta logit FP32 e il suo
   risultato equivale alla softmax sui soli 8 scelti, chiamalo; altrimenti
   `qwen4_router_topk_f32`. Scrivi la scelta nel report. Pareggi: vince
   l'indice più basso (documentato nel test).
4. Gate dello shared expert: GEMV INT4 con `m` = 1 e la sigmoide esistente,
   se le firme vanno bene.
5. Riferimenti CPU e test con dimensioni piccole e reali.

**Fatto quando.** Test verdi; scelte nel report.

### S15 — Kernel 3: RoPE precisa fino a 1M

**Obiettivo.** RoPE sulle prime 64 dimensioni, precisa fino alla posizione
2^20 − 1, per attention, query dell'indexer e chiavi di blocco.

**Requisiti.** Modello reale: no.

**Leggi.** In 3.5 "Layer di attention con QSA" e "RoPE precisa"; C3, C8;
`Tests/Qwen4Fixtures/model/rope.json` (con `python3 -I`, solo struttura).

**Puoi modificare.** `Metal/Qwen4/qwen4_rope.metal`, `Kernels/Qwen4/Qwen4Rope.swift`,
`Reference/Qwen4/`; `MetalContext.swift` (modulo `qwen4_rope`); test.

**Passi.**

1. CPU: tabella `inv_freq` (32 valori) calcolata in `Float` come Hugging
   Face (`1 / powf(1e7, Float(2i) / 64)`); riferimento della rotazione in
   `Double` a partire dall'angolo FP32 `Float(p) * inv_freq[i]`.
2. Kernel `qwen4_rope_precise`: in place su FP16 `[T][teste][dimensione]`,
   coppie `(i, i + 32)` per `i` in 0..31, posizioni da un buffer `UInt32 [T]`
   (così le chiavi di blocco usano `4n`), tabella `inv_freq` da un buffer,
   `precise::sin` e `precise::cos`. La funzione che calcola seno e coseno sta
   in un helper `qwen4_` che anche l'indexer (S17) chiamerà. Kernel solo per
   i test `qwen4_rope_cossin_f32` che scrive seno e coseno in FP32.
3. Test: seno e coseno contro `Double` (≤ 1e-6, C8) alle posizioni 0, 1, 3,
   4.095, 65.535, 262.143, 524.287, 1.048.575 e 1.000 posizioni casuali sotto
   2^20; rotazione FP16 contro la CPU (≤ 2e-3 assoluto) per 16 e 2 teste da
   256 e per 4 teste da 128; confronto con `rope.json` (campo `float64`
   entro la tolleranza; differenza dal campo `mlx` solo annotata).

**Fatto quando.** Test verdi; errori massimi per posizione nel report.

### S16 — Kernel 4: hash n-gram e blocco PLE

**Obiettivo.** Righe n-gram calcolate come il riferimento, dequantizzazione
dei record e kernel del PLE, verificati contro i golden.

**Requisiti.** Modello reale: no.

**Leggi.** In 3.5 "PLE" e "Hash n-gram"; D8; C3, C5;
`Tests/Qwen4Fixtures/model/layer1_ple.json` e `checkpoint/ngram_rows.json` (con
`python3 -I`, solo struttura).

**Puoi modificare.** `Sources/TurboFieldfare/Infrastructure/Streaming/Qwen4/`
(`Qwen4NgramHasher.swift`, `Qwen4NgramRecord.swift`),
`Metal/Qwen4/qwen4_ple.metal`, `Kernels/Qwen4/Qwen4PLE.swift`, `Reference/Qwen4/`;
`MetalContext.swift` (modulo `qwen4_ple`); test.

**Passi.**

1. `Qwen4NgramHasher`: ricalcola le costanti (splitmix64, primi) e verifica
   all'avvio che siano quelle di 3.5; `rows(for:)` per un token con la sua
   storia; aggiornamento della storia; inizio sequenza. Test: righe di p0
   (`layer1_ple.json` → `rows`) identiche; casi limite (inizio, `t1 == eos`,
   token fino a 248.319).
2. `Qwen4NgramRecord`: dal record da 72 B a 128 `Float` (affine 4 bit: il
   valore `j` è il nibble `j mod 8` della parola U32 little-endian `j / 8`, dal
   nibble basso; gruppo `j / 64`). Test: i record di p0
   (`ngram_records_hex`) danno `e` di `layer1_ple.json` (≤ 1e-3 assoluto).
3. Kernel, con `T` token: `RMSNormG` su ingressi FP16 (`k`) e su `H` (`q`)
   riusando S13 dove le firme vanno bene; `qwen4_ple_gate` (`s`, `G`);
   `qwen4_ple_conv_add` (`N`, conv dilatata con stato FP32 `[9][8192]`, `silu`,
   `H += G + silu(C)` in FP32, aggiornamento dello stato).
4. Test: riferimento CPU con `T` = 1, 5, 20 e con 20 token divisi in 4
   chiamate da 5 (stato tra chiamate), dimensioni reali; contro
   `layer1_ple.json` partendo da `H_in` ed `e`: `k`, `v`, `q`, `s`, `G`, `N`,
   `C`, `ple_out` con coseno ≥ 0,999.

**Fatto quando.** Test verdi; righe identiche ai golden.

### S17 — Kernel 5: indexer QSA

**Obiettivo.** Chiavi di blocco, punteggi e scelta esatta dei 512 blocchi,
per il decode e per il prefill, fino a 262.144 blocchi (1M token).

**Requisiti.** Modello reale: no.

**Leggi.** In 3.5 "Layer di attention con QSA" (indexer) e "RoPE precisa";
C3, C8; il wrapper di S15 (`grep -n "func " Sources/TurboFieldfare/Kernels/Qwen4/Qwen4Rope.swift`).

**Puoi modificare.** `Metal/Qwen4/qwen4_indexer.metal`,
`Kernels/Qwen4/Qwen4Indexer.swift`, `Reference/Qwen4/`; `MetalContext.swift`
(modulo `qwen4_indexer`); test.

**Passi.**

1. Riferimento CPU: chiavi di blocco con la coda delle chiavi grezze,
   punteggi, top-512 con ordinamento (pareggi: indice più basso), regola densa
   (`nc ≤ 512`), insieme `S`.
2. `qwen4_indexer_prepare`: da `u` FP16 `[T][640]`: `q_idx` (norma, RoPE alla
   posizione `p`) in FP32 `[T][4][128]`; chiavi grezze nella coda FP32
   `[4][128]` (portata da una chiamata all'altra); a ogni `p ≡ 3 (mod 4)` la
   chiave del blocco `(p − 3) / 4` (media FP32, norma, RoPE alla posizione
   `4n`) scritta in FP16 nel buffer delle chiavi di blocco.
3. Scelta esatta in due kernel. `qwen4_indexer_select`: griglia
   query × fette di blocchi; ogni threadgroup scorre la sua fetta di blocchi
   `n < nc(p)`, calcola i punteggi e tiene i suoi 512 migliori in threadgroup
   memory (una soglia più un buffer di candidati, compattato con un bitonic
   sort quando si riempie). `qwen4_indexer_merge`: unisce i candidati delle
   fette e scrive per ogni query 512 ID di blocco (`Int32 [T][512]`) e il flag
   "denso" quando `nc ≤ 512`. È esatto: i 512 migliori di ogni fetta
   contengono tutti i blocchi della fetta che stanno nei 512 globali. Decode:
   1 query, molte fette (per esempio 64); prefill: `T` query, 1 fetta.
4. Test contro la CPU: `nc` = 513, 600, 2.000, 16.384 con chiavi casuali e con
   molti punteggi zero (pareggi), 1 e 64 fette; insiemi uguali dove non ci
   sono pareggi al confine, altrimenti la regola di C8; dimensioni reali:
   1 query con `nc` = 262.144 e 64 query con `nc` = 16.384; regola densa a
   `p + 1` = 2.048, 2.051, 2.052. Tempi nel report (nessuna soglia: le
   prestazioni sono S29).

**Fatto quando.** Test verdi; tempi nel report.

### S18 — Kernel 6: attention sparsa

**Obiettivo.** Attention con gate di uscita sulle posizioni scelte (o densa
fino a 2.048), per il decode e per il prefill.

**Requisiti.** Modello reale: no.

**Leggi.** In 3.5 "Layer di attention con QSA"; D6; C3, C8. Con `grep -n`:
`Kernels/Qwen/QwenAttention.swift` (`encodeAttention`, il percorso a
fette e la combinazione) e i kernel `qwen_attention_grouped` e
`qwen_attention_combine` (firme e layout).

**Puoi modificare.** `Metal/Qwen4/qwen4_attention.metal`,
`Kernels/Qwen4/Qwen4Attention.swift`, `Reference/Qwen4/`; `MetalContext.swift`
(modulo `qwen4_attention`); test.

**Passi.**

1. Riferimento CPU: attention su un insieme di posizioni (intervallo denso o
   512 blocchi più la coda), GQA (testa `h` → testa KV `h / 8`), scala 1/16,
   softmax FP32.
2. `qwen4_attention_sparse`. Ingressi: `q` FP16 `[T][16][256]` dopo norma e
   RoPE; i buffer K e V del layer `[posizione][2][256]`; per ogni query la
   posizione `p`, il flag denso e i 512 blocchi. Decode: le posizioni divise
   in fette con una combinazione finale (chiama `qwen_attention_combine` se
   la firma va bene, altrimenti `qwen4_attention_combine`). Prefill: un
   threadgroup per (query, testa KV) con le sue 8 teste query.
3. Test contro la CPU: denso con `p` = 0, 1, 100, 2.047; sparso con selezioni
   casuali; prefill con `T` = 7 e selezioni diverse per query; posizioni vicine
   a 1.048.575 con buffer K e V da 1.048.576 posizioni (test abilitato solo con
   almeno 32 GB di RAM, da `ProcessInfo.processInfo.physicalMemory`).

**Fatto quando.** Test verdi; errori massimi nel report.

### S19 — Lettura della tabella n-gram da SSD

**Obiettivo.** `Qwen4NgramStore` legge le righe n-gram dal `.gturbo` con
`pread`, le dequantizza e le scrive in un buffer per la GPU; misura i tempi.

**Requisiti.** Modello reale: sì, solo letture (2.4).

**Leggi.** D8; C5, C9; con `grep -n`:
`Infrastructure/Streaming/PreadExpertStreamer.swift` (apertura dei file,
`pread`, errori) e dove si contano le statistiche di I/O
(`grep -rn "bytesRead\|ioStats\|IOStatistics" Sources/TurboFieldfare | head -n 20`).

**Puoi modificare.** File nuovi in
`Sources/TurboFieldfare/Infrastructure/Streaming/Qwen4/`; test in
`Tests/TurboFieldfare/Core/Infrastructure/Streaming/Qwen4/`.

**Passi.**

1. Apertura: i 16 file, controllo delle dimensioni (`righe × 72`) e di
   `layout.json` contro `Qwen4Config` e le costanti di 3.5, read-ahead
   disattivato (`fcntl(fd, F_RDAHEAD, 0)`); errori chiari per file mancanti o
   troncati.
2. `fetch(rows:into:)`: per `T` token × 16 teste, `pread` in parallelo (per
   testa, o per coppia token-testa quando `T` è grande), dequantizzazione
   (S16) e scrittura FP16 `[T][2048]` in un `MTLBuffer` condiviso; contatori di
   letture, byte e tempo, agganciati alle statistiche di I/O esistenti.
3. Test con il modello (C9): i 64 record di `ngram_rows.json` identici; le
   righe di p0 danno `e` di `layer1_ple.json` (≤ 1e-3); tempi medi per 1.000
   token casuali uno alla volta e per un blocco di 2.048 token, nel report;
   cartella sintetica con un file troncato → errore chiaro.

**Fatto quando.** Test verdi; tempi nel report.

### S20 — Caricamento del modello e cache Qwen4

**Obiettivo.** `Model.load` apre un `.gturbo` Qwen4 (residenti, expert,
n-gram) e `Qwen4Cache` esiste, senza ancora un runner.

**Requisiti.** Modello reale: sì, solo caricamento (2.4).

**Leggi.** D2, D6, D7; 3.3; C5; con `grep -n`: `Runtime/Inference/Model.swift`
(`load` e lo `switch` sulla famiglia), `Runtime/Inference/Qwen/Model+Qwen.swift`
(come sono fatti schema e accessori), `Runtime/KVCache/Qwen/QwenHybridCache.swift`
(API e snapshot), `Runtime/Inference/ModelExpertIO.swift`;
`Infrastructure/ModelIO/QuantProfile.swift` e, in
`Infrastructure/ModelIO/ManifestReader.swift`, `validate` e `validateQuant`
(passo 1); il report `S20.md` ("Problemi aperti" della prima esecuzione).

**Puoi modificare.** `Model.swift` (solo il ramo `.qwen4Moe`, al posto di
quello di S3); file nuovi in `Runtime/Inference/Qwen4/` (`Model+Qwen4.swift`:
schema, accessori, store n-gram) e `Runtime/KVCache/Qwen4/`. Per il passo 1:
`Infrastructure/ModelIO/QuantProfile.swift`,
`Infrastructure/ModelIO/ManifestReader.swift` (solo la regola famiglia ↔
profilo), `Runtime/Inference/RealForwardRunner.swift`,
`Runtime/Configuration/ContextAdmission.swift`,
`Sources/TurboFieldfareServer/Core/ServerModelVariant.swift` e ogni altro
file dove il compilatore chiede di gestire il nuovo `case` (solo il ramo
minimo del passo 1); `Sources/TurboFieldfareApp/Core/Installation/AppModelVariant.swift`
(solo `quantProfile` di `qwen4`). Test in
`Tests/TurboFieldfare/Core/Runtime/Qwen4/`,
`Tests/TurboFieldfare/Core/Infrastructure/ModelIO/` (compresi
`QuantProfileTests.swift`, `ManifestReaderTests.swift` e
`Qwen4/ModelLoaderQwen4Tests.swift`) e i test dei file del passo 1.

**Passi.**

1. Profilo di quantizzazione di Qwen4. Il manifest installato ha tutti e
   cinque gli slot a 4 bit: il router vero (`mlp.gate.weight`) è BF16, e lo
   slot `router` descrive `shared_expert_gate`, a 4 bit. Il manifest è giusto
   e non si reinstalla; `QuantProfile` ammetteva solo `affine4` (router 8) e
   `affine8`, e `Model.load` lo rifiutava prima del ramo `.qwen4Moe`.
   - `QuantProfile`: `case qwen4Affine4` per embedding, attention, router,
     shared expert e routed expert tutti a 4 bit (affine, gruppi da 64,
     scale e bias BF16, come gli altri profili). `denseWeightBits` e
     `routedWeightBits` 4; `routerWeightBits` diventa uno `switch`: 8 per
     `affine4` e `affine8`, 16 per `qwen4Affine4` (router BF16, non
     quantizzato). `affine4` e `affine8` non cambiano.
   - `ManifestReader.validate`: un manifest con `modelFamily` `qwen4_moe`
     deve dare `qwen4Affine4`; ogni altra famiglia (Gemma, Qwen3.6) deve dare
     `affine4` o `affine8`. Altrimenti `indexCorrupt` con un messaggio che
     nomina famiglia e profilo.
   - Rami minimi: in `RealForwardRunner.swift` `AffineKernelSet.make` lancia
     `QuantProfileError.runtimeKernelsUnavailable(profile)` per
     `qwen4Affine4` (i kernel di Gemma non eseguono Qwen4) e
     `supportedProfiles` resta `[.affine4, .affine8]`;
     `ModelFootprint.forProfile(.qwen4Affine4)` è `.qwen36Provisional` (S23
     mette il footprint di Qwen4); `ServerModelVariant` usa
     `manifestModelID` come per `affine8`; in `AppModelVariant.swift`
     `quantProfile` di `qwen4` diventa `.qwen4Affine4`.
   - Test: in `QuantProfileTests.swift` tutto a 4 bit dà `qwen4Affine4` (il
     test `fourBitRouterIsNotAProfile` va riscritto: gli altri casi misti
     restano rifiutati), `routerWeightBits` per profilo, il runner di Gemma
     rifiuta `qwen4Affine4` (`runnerAdmitsEveryPinnedProfile` va riscritto
     per i soli `affine4` e `affine8`). In `ManifestReaderTests.swift`: un
     manifest Gemma tutto a 4 bit e un manifest Qwen4 con router 8 sono
     rifiutati. Nel manifest finto `writeQwen4ToyDirectory` di
     `ModelLoaderQwen4Tests.swift` lo slot `router` passa da 8 a 4, come
     quello reale.
2. Caricamento: validazione dello schema (nomi, forme e dtype di 3.3),
   accessori per layer, expert come Qwen3.6, `Qwen4NgramStore` aperto. Il
   test di S3 `qwen4ModelLoadRefusesWithTheStepFourError` in
   `ModelLoaderQwen4Tests.swift` non vale più: sostituiscilo con le attese
   del ramo nuovo (per esempio il manifest sintetico con un tensore mancante
   del passo 4).
3. `Qwen4Cache` (D6): allocazione per il contesto scelto, reset, posizione,
   troncamento (KV e chiavi di blocco), code delle chiavi grezze, snapshot
   (D7: al massimo 2, il più vecchio esce).
4. Test: caricamento con il modello (tempo e byte residenti nel report);
   manifest sintetico con un tensore mancante → errore chiaro; cache allocata
   a 4.096 e 32.768 token con le dimensioni attese; dimensione calcolata (non
   allocata) a 1.048.576 uguale a 3.4; snapshot salvato e ripristinato su dati
   sintetici.

**Fatto quando.** Test verdi; valori nel report; Gemma e Qwen3.6 caricano e
generano come prima (gli unici test esistenti cambiati sono quelli del passo
1 e del passo 2).

### S21 — Runner: decode token per token ⛔

**Obiettivo.** Il modello Qwen4 genera token e i logit coincidono con i
golden di `mlx-lm`, anche con la QSA attiva.

**Requisiti.** Modello reale: sì (2.4), dal passo 2. Report da leggere: S20
(solo "Note per le sezioni successive"); S9 solo se un confronto diverge.

**Una sessione per passo.** Il runner richiede di conoscere molto codice: la
mappa del passo 1 sostituisce la rilettura. Dopo il commit e il push di ogni
passo, aggiungi alla mappa ciò che il passo successivo deve sapere e chiudi la
sessione con una riga di riepilogo: la sezione riprende dal passo successivo
con il contesto vuoto. Dal passo 2 in poi leggi solo la scheda, il report, la
mappa e ciò che il passo elenca; mai `QwenHybridForwardRunner.swift` per
intero.

**Leggi.** Ogni passo dice cosa leggere. Golden in C7 e in Appendice D;
tolleranze in C8; i test con il modello seguono C9.

**Puoi modificare.** File nuovi in `Runtime/Inference/Qwen4/`; test in
`Tests/TurboFieldfare/Core/Runtime/Qwen4/`; la mappa
`docs/plans/qwen4-migration/reports/S21-map.md`; per il passo 8
`docs/plans/qwen4-migration/tools/p6_nll_reference.py` e
`Tests/Qwen4Fixtures/model/p6_nll.json` (nuovi); per il passo 9
`docs/plans/qwen4-migration/tools/greedy_fp32_reference.py` e
`Tests/Qwen4Fixtures/model/greedy_fp32.json` (nuovi). CLI, server e app non si
toccano.

**Passi.**

1. Mappa, senza codice Swift: `reports/S21-map.md`, al massimo 150 righe. Per
   ogni chiamata che il runner farà, la firma esatta e `file:riga`: i wrapper
   di `Kernels/Qwen4/` e quelli di `Kernels/Qwen/` e `Kernels/Quant/` che si
   riusano; gli accessori di `Model+Qwen4.swift`; l'API di `Qwen4Cache` e di
   `Qwen4NgramStore`; come `QwenHybridForwardRunner` legge gli expert
   instradati e quando fa commit del command buffer (con `grep -n`). Per un
   layer lineare, il layer 1 (PLE), un layer di attention, il MoE e la testa:
   l'ordine delle operazioni di 3.5 con il wrapper di ciascuna e le forme dei
   buffer. Nomi e forme delle chiavi dei golden (con `python3 -I`, senza
   valori). Leggi: 3.5; D3, D5, D6, D8; `Runtime/Generation/LogitProducer.swift`.
2. Scheletro: `Qwen4ForwardRunner` conforme a `LogitProducer`,
   `ContinuableLogitProducer` e `ContextWindowReporting`; per ora embedding →
   `H` → mixer finale → `lm_head`, senza layer; prefill v1 = un token alla
   volta. Prese di debug (solo test) per `H` dopo un layer scelto e per le
   grandezze interne dei passi 3–6. Test: `hidden_p0.json` → `embedding`
   (coseno ≥ 0,9999). Leggi: la mappa.
3. GR e DeltaNet del layer 0 (kernel di Qwen3.6 dove la mappa lo dice, norma
   sigmoide di S14, inject). Test: le chiavi GR e DeltaNet di
   `layer0_internals.json` (coseno ≥ 0,995 ciascuna) e `H_mid`. Leggi: la
   mappa; in 3.5 GR e "Layer lineare".
4. MoE e layer 0 completo: GR del MLP, router BF16, expert dal file del layer,
   shared expert con gate, inject. Test: le chiavi MoE di
   `layer0_internals.json` (`router_top_ids` uguali salvo quasi-pareggi
   annotati) e `hidden_p0.json` → `layer0`. Leggi: la mappa; in 3.5 il MoE.
5. Layer 1 con PLE: righe n-gram lette **prima** di codificare il layer 1,
   kernel di S16, poi DeltaNet e MoE. Test: `layer1_ple.json` e
   `hidden_p0.json` → `layer1`. Leggi: la mappa; in 3.5 PLE.
6. Attention (layer 3): proiezioni, norme, RoPE precisa, scrittura in KV,
   indexer (chiavi di blocco aggiornate sempre, anche in modo denso),
   attention sparsa o densa, gate, proiezione, inject, MoE. Esegui i layer
   0–2 e confronta `layer3_internals.json` e `hidden_p0.json` → `layer3`.
   Leggi: la mappa; in 3.5 attention e indexer.
7. Modello completo: 40 layer, mixer, `lm_head`; reset per un prompt nuovo.
   Test: `layer39` e `mixer` di `hidden_p0.json`; top-20 su tutte le posizioni
   di p0–p5 contro `logits_topk.json` (top-1 ≥ 98%); logit completi di p0 e
   p1 (coseno ≥ 0,999).
8. QSA in decode: p6 un token alla volta (con `bg.sh` se serve). Criteri
   decisi dall'utente il 2026-12-11 dopo il blocco di questo passo (voce p6
   di C8; il report S21 ha il dossier):
   - indexer e `H_out` del layer 3 contro `qsa_p6.json`: insiemi ≥ 98%,
     `H_out` ≥ 0,995;
   - determinismo (una seconda esecuzione dei primi 2.200 token di p6,
     regione densa e QSA, identica alla prima), `reset()`, QSA attiva a ogni
     posizione oltre 2.048;
   - NLL: `tools/p6_nll_reference.py` (nuovo, lanciato con
     `scratch/qwen4-venv/bin/python -I`; riusa `make_model_golden.py` per
     modello e token come gli script di `scratch/s21_diag/`) esegue `mlx-lm`
     in prefill e calcola in FP32, su tutto il vocabolario, la
     log-probabilità del token successivo a ogni posizione di due sequenze:
     i record di p6 come testo semplice (`plain`, soglie) e p6 in chat
     (`chat`, solo report; vedi la voce p6 di C8). In
     `Tests/Qwen4Fixtures/model/p6_nll.json` scrive per ciascuna NLL media e
     top-1 rispetto al token successivo, su tutte le posizioni e su quelle
     oltre 2.048, con il numero di posizioni, e gli ID di `plain`. Il test di
     p6 calcola gli stessi numeri dai logit del runner: NLL media entro
     0,02 nat per token, top-1 non più di 1 punto percentuale sotto, in
     tutti e due gli insiemi di `plain`. `mlx-lm` gira solo con il runner
     fermo (memoria, 2.4);
   - nel report, senza soglia: regola dello 0,5% sui punteggi (il 512-esimo
     vero è il minimo dei punteggi scelti), layer 39, top-1 contro il golden,
     coseno dei logit dell'ultima posizione.
9. Greedy: 32 token per p0–p5 (il ciclo sta nel test, con
   `Qwen4Tokenizer`) contro `greedy_fp32.json` (voce Greedy di C8; scritto
   da `tools/greedy_fp32_reference.py`, nuovo, lanciato con
   `scratch/qwen4-venv/bin/python -I` e il runner fermo), identici per
   almeno 4 su 6; ogni divergenza spiegata con i due logit in gioco, del
   runner e del riferimento. Il confronto con `greedy.json` va nel report.
10. Nel report: continuazione greedy di p0 e p4 in testo, i numeri di C8,
    tempo per token a contesto corto e a ~6.000 token. Poi 2.9.

**Fatto quando.** Tolleranze C8 rispettate; testo sensato nel report. Se un
confronto diverge, segui 2.5 (layer per layer, poi grandezze interne).

### S22 — Runner: prefill a blocchi, QSA nel prefill, riuso del prefisso

**Obiettivo.** Prefill di più token per volta con la QSA, continuazione e
riuso del prefisso con gli snapshot.

**Requisiti.** Modello reale: sì (2.4). Report da leggere: S21 (note e mappa).

**Una sessione per passo.** Come S21: mappa al passo 1
(`reports/S22-map.md`), una sessione per passo, mai i file grandi per intero.

**Leggi.** Ogni passo dice cosa leggere; D5, D6, D7; C8.

**Puoi modificare.** File in `Runtime/Inference/Qwen4/` e
`Runtime/KVCache/Qwen4/`; test in `Tests/TurboFieldfare/Core/Runtime/Qwen4/`;
la mappa.

**Passi.**

1. Mappa: come è fatto il prefill di Qwen3.6
   (`QwenHybridForwardRunner+Prefill.swift` con `grep -n`: GEMM per `T` token,
   `QwenMoE.encodePrefill`, dimensione del blocco, buffer, commit per
   layer), quali kernel Qwen4 hanno già la variante con `T` token, il flusso
   dei dati del prefill Qwen4 (`H` FP32 `[T][8192]`), la memoria dei buffer per
   blocco.
2. Prefill dei layer lineari e del MoE con dimensione del blocco come
   parametro. Test: prefill di p0–p5 → logit uguali al decode di S21 (coseno
   ≥ 0,9999) e ai golden.
3. PLE nel prefill: righe di `T` token in un'unica lettura dello store, conv
   su `T` con lo stato.
4. Attention e indexer nel prefill: chiavi di blocco del blocco di prompt,
   scelta per ogni query (S17 con `T` query), attention sparsa (S18). Test:
   prefill di p6 con blocchi da 2.048 e da 512 → stesse scelte e stessi logit
   (invarianza), uguali al decode di S21 e ai golden.
5. Continuazione e snapshot (D7): prefill(A + B) = prefill(A) poi
   prefill(B) = ripristino dello snapshot di A poi prefill(B) (logit con
   coseno ≥ 0,9999); `rewind` non ammesso → errore.
6. `ChunkedPrefillRunner`, cancellazione, memoria dei buffer per blocco nel
   report.
7. Nel report: velocità di prefill a 2K e 6K token, con blocchi da 2.048.

**Fatto quando.** Test verdi; velocità nel report.

### S23 — Contesto fino a 1M: ammissione e limiti

**Obiettivo.** Qwen4 accetta contesti fino a 1.048.576 dove la memoria lo
permette; Gemma e Qwen3.6 restano con i loro limiti.

**Requisiti.** Modello reale: sì (2.4), per i test del runner del passo 2.

**Una sessione per passo.** Ogni passo tocca file diversi; chiudi la sessione
dopo il commit e il push di ogni passo.

**Leggi.** 3.4; D13; Appendice E; con `grep -n`:
`Runtime/Configuration/ContextAdmission.swift`, `Sources/TurboFieldfareCLI/Args.swift`
(~riga 310 e i flag di contesto),
`Sources/TurboFieldfareDecodeService/DecodeLoadAdmission.swift` (~riga 65),
`Sources/TurboFieldfareServer/Core/ServerArguments.swift` (~riga 34),
`Sources/TurboFieldfareApp/Core/Inference/AppGenerationRequest.swift` (~riga 100).

**Puoi modificare.** I file elencati in "Leggi" e i loro test;
`Runtime/Inference/Qwen4/` (controllo al caricamento);
`docs/plans/qwen4-migration/tools/make_passkey_prompt.py`. Le opzioni del menu
dell'app sono di S27.

**Passi.**

1. Ammissione: `ModelFootprint` per Qwen4 provvisorio (non-KV 2 GiB, stride
   1.769.472, riserva 3 GiB, stato lineare 64 MiB) e un campo nuovo di byte
   per token in più (default 0, così Gemma e Qwen3.6 non cambiano; 640 per
   Qwen4); KV 20.480 B per token; `archConfig(forFamily:)`. Lo stesso
   footprint sostituisce il ramo provvisorio di S20 in
   `ModelFootprint.forProfile(.qwen4Affine4)` (oggi `.qwen36Provisional`) e
   il ramo per famiglia di `footprint(of:)`, che oggi dà `.qwen36Measured` a
   ogni famiglia non Gemma. Test: la tabella di 3.4; i valori di Gemma e
   Qwen3.6 invariati.
2. Controllo della GPU al caricamento di Qwen4: residenti + KV + chiavi di
   blocco + stati + buffer di lavoro ≤ `recommendedMaxWorkingSetSize`;
   altrimenti un errore chiaro con il contesto più grande che ci sta. Test con
   un valore iniettato.
3. Limiti per famiglia (D13) in CLI, server, `DecodeLoadAdmission` e richiesta
   dell'app: 524.288 e 1.048.576 ammessi solo per Qwen4; per Gemma e Qwen3.6
   gli errori restano identici a oggi (test con le stesse stringhe).

Le prove lunghe (passkey, proiezioni dei tempi, colli di bottiglia), qui
passi 4–6 fino al 2026-12-12, sono ora i passi 6–8 di S25: richiedono il CLI
con Qwen4, che arriva con S24 (factory) e S25 (dispatch). Correzione del
piano decisa dall'utente dopo il blocco di S23 al passo 4.

**Fatto quando.** Test verdi.

### S24 — Generazione indipendente dal modello

**Obiettivo.** Le API di generazione comuni (factory, tokenizer di chat,
sampling, stop) funzionano con Qwen4.

**Requisiti.** Modello reale: sì, prova breve (2.4).

**Leggi.** D3, D11, D14; con `grep -n`: `LanguageModelRunnerFactory.swift`, il
protocollo `ChatTokenizer` e la sua adozione per Qwen3.6
(`grep -rn "ChatTokenizer" Sources/TurboFieldfare | head -n 20`),
`Runtime/Generation/RawCompletion.swift`, dove stanno i default di sampling
per famiglia (`grep -rn "qwen35Moe" Sources/TurboFieldfare/Runtime/Generation`).

**Puoi modificare.** `LanguageModelRunnerFactory.swift`; file nuovi in
`Runtime/Inference/Qwen4/` e `Tokenization/Qwen4/`; in
`Sources/TurboFieldfare/Runtime/Generation/` solo i rami per famiglia; test.

**Passi.**

1. Factory: `.qwen4Moe` → `Qwen4ForwardRunner` e `Qwen4Tokenizer` (al posto
   dei rami di S3).
2. `ChatTokenizer` per Qwen4: stop 248046 e 248044, fine turno IM_END, attesa
   dei risultati dei tool come Qwen3.6, token di confine, continuazioni di S11,
   decoder di S12.
3. Default di sampling per famiglia ed effort (U4, D14); i valori scelti
   dall'utente prevalgono.
4. Test con il modello: "What is 17 * 23? Answer with the number only." con
   effort `off` → contenuto "391"; con effort `low` → ragionamento separato e
   contenuto con 391.
5. I test di generazione esistenti restano verdi.

**Fatto quando.** Test verdi.

### S25 — CLI con Qwen4

**Obiettivo.** Il CLI esegue Qwen4 con scelta dell'effort; prove lunghe
misurate (passi 6–8, spostati da S23 il 2026-12-12).

**Requisiti.** Modello reale: sì (2.4): prove brevi ai passi 1–5, prove
lunghe (ore) dal passo 6.

**Una sessione per passo.** Le prove lunghe dei passi 6–8 durano ore; chiudi
la sessione dopo il commit e il push di ogni passo.

**Leggi.** D11, D12, D13; con `grep -n`: `Sources/TurboFieldfareCLI/Run+Qwen.swift`,
`Run.swift`, `Args.swift` (flag del ragionamento e del contesto),
`ModelVariant.swift`; i comandi Qwen di AGENTS.md. Per i passi 6–8: 3.4,
Appendice E e il report S23 («Note per le sezioni successive», passo 4: tool
e prompt della prova; «Problemi aperti»: il tentativo del 2026-12-12).

**Puoi modificare.** `Sources/TurboFieldfareCLI/` (file nuovo
`Run+Qwen4.swift`); test in `Tests/TurboFieldfare/Core/CLI/` (modello:
`CLIQwenRoutingTests.swift`);
`docs/plans/qwen4-migration/tools/make_passkey_prompt.py`.

**Passi.**

1. Dispatch per Qwen4; il CLI stampa variante e famiglia.
2. `--reasoning-effort off|low|high|xhigh` (solo Qwen4; con le altre famiglie
   un errore chiaro) e `--no-thinking` (= `off` con Qwen4; con Qwen3.6
   invariato).
3. Ragionamento su stderr, contenuto su stdout, tool call come per Qwen3.6;
   `--image` con Qwen4 → errore D12.
4. Prove reali: `--prompt "The capital of France is" --max-new 64`;
   `--messages-file docs/benchmark-prompts/real-generation-v1/short-explanation.json --no-thinking --max-new 256`;
   lo stesso con `--reasoning-effort high --max-new 1024`. Nel report comandi,
   exit code, testo e riga dei tempi.
5. Test degli argomenti e degli errori.
6. Prove passkey (Appendice E) con il CLI a 32.768 e 131.072 token, dentro
   `/usr/bin/time -l` e con `bg.sh`: tempo di prefill, token al secondo di
   prefill e di decode, picco di memoria, risposta giusta o no; se il CLI ha
   un profilo dei tempi per fase (`grep -n "profile" Sources/TurboFieldfareCLI/Args.swift`),
   la ripartizione tra I/O degli expert, n-gram, indexer e attention. I
   prompt si rigenerano con `tools/make_passkey_prompt.py` (comando e seme
   nel report S23). Se una prova dà la risposta sbagliata o si ferma nel
   runner, fermati (2.6): correggere il runner non è di questa scheda.
7. Proiezione dei tempi di prefill a 262.144, 524.288 e 1.048.576 dalle misure
   (I/O degli expert proporzionale al numero di blocchi, indexer a `T · nc`,
   attention a `T`), nel report. Se la proiezione a 262.144 è sotto un'ora e
   l'ammissione lo consente, esegui anche quella prova.
8. Nel report, per S29: i colli di bottiglia misurati.

**Fatto quando.** Test verdi; prove brevi, prove lunghe e proiezioni nel
report.

### S26 — Server con Qwen4

**Obiettivo.** Il server serve Qwen4 (OpenAI e Anthropic) con ragionamento,
tool e prompt cache, con le regole di sicurezza di oggi.

**Requisiti.** Modello reale: sì, prove brevi; server solo su `127.0.0.1`.

**Leggi.** D7, D11, D12, D13; `docs/OPENAI_SERVER.md` (ragionamento, tool,
prompt cache); in `Sources/TurboFieldfareServer/Core/` ogni controllo sulla
famiglia (`grep -rn "qwen35Moe" Sources/TurboFieldfareServer`);
`OpenAIModels.swift` (`unsupportedKeys(for:)`, `reasoningEffort`,
`chatTemplateKwargs`), `AnthropicMessages.swift` (thinking),
`ServerPromptCache.swift`, `LlamaServerProperties.swift`; lo stile dei test
`ServerQwen*` in `Tests/TurboFieldfareServer/`.

**Puoi modificare.** `Sources/TurboFieldfareServer/`, `docs/OPENAI_SERVER.md`;
test in `Tests/TurboFieldfareServer/`.

**Passi.**

1. Caricamento con la factory; `/v1/models` con l'ID Qwen4; famiglia nel log.
2. Per ogni controllo `qwen35Moe`, decidi se Qwen4 si comporta come Qwen3.6
   (ChatML, fine turno delle tool call, estrazione del ragionamento): usa un
   piccolo helper del modulo server (per esempio "famiglia con formato
   ChatML") invece di ripetere i confronti. Elenco nel report.
3. Ragionamento: `reasoning_effort` OpenAI nativo per Qwen4 (D11);
   `chat_template_kwargs` con `enable_thinking`, `reasoning_effort`,
   `preserve_thinking`; combinazioni in conflitto → 400 chiaro; thinking
   Anthropic → effort (D11); ragionamento in `reasoning_content` come per
   Qwen3.6.
4. Tool: messaggi `tool` nel formato Qwen4; tool call dal parser di S12 con i
   tipi dello schema; `finish_reason` `tool_calls`.
5. Prompt cache con gli snapshot di D7; contesti 524.288 e 1.048.576 per
   Qwen4 (D13); immagini → 400 (D12).
6. Test con producer scriptato e tokenizer reale (come `ServerQwen*`); prova
   reale: `bg.sh start S26-server .build/release/TurboFieldfareServer --model scratch/qwen4.gturbo --port 8092`
   (con i flag di contesto che `--help` mostra), controllo di salute con
   `curl`, una richiesta con tool, una con `reasoning_effort: "none"`, una
   Anthropic con thinking; poi `bg.sh stop S26-server`. Richieste e risposte
   in `scratch/S26-curl/`, sintesi nel report. Aggiorna `docs/OPENAI_SERVER.md`.

**Fatto quando.** Test verdi; prova reale nel report; controllo dei link del
Markdown pulito.

### S27 — Mac app 1: catalogo, installazione, memoria, contesto

**Obiettivo.** Nell'app si può scegliere, installare e ammettere Qwen4, con i
contesti lunghi dove la memoria lo consente.

**Requisiti.** Modello reale: no (le prove nell'app le fa l'utente).

**Leggi.** AGENTS.md (parte SwiftUI); D9, D12, D13, D14; 3.4;
`Sources/TurboFieldfareApp/Core/Installation/` (`AppModelVariant.swift`,
`AppModelInstallDescriptor.swift`),
`Sources/TurboFieldfareApp/Core/Configuration/AppContextLengthOption.swift`, come
l'app filtra le varianti e usa l'ammissione (`grep -rn "qwen36\|availability" Sources/TurboFieldfareApp | head -n 30`).

**Puoi modificare.** `Sources/TurboFieldfareApp/`,
`Sources/TurboFieldfareDecodeService/`, `Sources/TurboFieldfareDecodeProtocol/`;
test in `Tests/TurboFieldfareApp/`, `Tests/TurboFieldfareDecodeService/`.
Solo per togliere `appPickerVariants` (passo 1), e per nient'altro:
`Sources/TurboFieldfareRepack/Core/Remote/SupportedModelVariant.swift` (la
proprietà e il suo commento) e
`Tests/TurboFieldfareRepack/Core/Remote/SupportedModelVariantTests.swift` (la
riga di `familiesSplitTheCatalogAndOnlyGemmaIsAppSelectable` che la nomina).

**Passi.**

1. Togli il filtro di S4: i selettori tornano a `allCases` e mostrano Qwen4
   (togli `appPickerVariants` da `SupportedModelVariant.swift` e aggiorna i
   suoi test nei due file che la nominano); descrittore di
   installazione e cartella `qwen4.gturbo`; download con l'installer esistente
   (dimensioni di S8). Sostituisci i valori provvisori di S4: in
   `AppModelVariant.swift` `modelFootprint` di `qwen4` passa al footprint
   Qwen4 di S23; in `MacAppSettings.swift` Qwen4 ha chiavi salvate proprie
   (sampling, thinking, profondità, percorso) con le stesse regole di
   Qwen3.6; rimetti `qwen4` nelle suite di test da cui S4 l'ha escluso.
2. Opzioni di contesto 512K e 1M visibili solo con Qwen4, disattivate con il
   motivo quando l'ammissione (S23) non le consente su quel Mac.
3. Default di sampling per Qwen4 (U4, D14) con le stesse regole di Qwen3.6
   (valori dell'utente conservati).
4. Immagini con Qwen4: "not available for this model" (D12).
5. Controlli Ruby SwiftUI (2.9); test; `Scripts/build_app.sh`.

**Fatto quando.** Test verdi; app costruita; Gemma e Qwen3.6 invariati.

### S28 — Mac app 2: conversazione e livello di ragionamento

**Obiettivo.** Una chat con Qwen4 nell'app funziona: più turni, ragionamento
con il livello scelto, cronologia per modello.

**Requisiti.** Modello reale: no (le prove le fa l'utente). Report da leggere:
S24, S26 e S27 (solo "Note per le sezioni successive").

**Una sessione per passo.** I file da conoscere sono grandi: la mappa
`reports/S28-map.md` del passo 1 sostituisce la loro rilettura. Dopo il commit
e il push di ogni passo, aggiungi alla mappa ciò che serve al passo successivo
e chiudi la sessione.

**Leggi.** Ogni passo dice cosa leggere; D7, D11, D12. Per SwiftUI valgono le
regole di AGENTS.md.

**Puoi modificare.** `Sources/TurboFieldfareApp/`,
`Sources/TurboFieldfareDecodeService/`, `Sources/TurboFieldfareDecodeProtocol/`,
`Sources/TurboFieldfare/Runtime/Generation/` (solo rami per famiglia nella
conversazione); test; la mappa. Un campo nuovo nel protocollo di decodifica è
opzionale: un messaggio senza quel campo si legge come oggi.

**Passi.**

1. Mappa (al massimo 120 righe, con `file:riga` e firme): come l'app gestisce
   oggi Qwen3.6 (caricamento in `RealInferenceClient.swift`, conversazione in
   `MultimodalConversation.swift`, interruttore del ragionamento, indicatore
   "Thinking…", campo `thinking` della cronologia, campi di
   `DecodeGenerationRequest`); dove Qwen4 deve entrare.
2. Caricamento e conversazione con Qwen4: factory, continuazioni di S11,
   regole di D7 su `rewind` (prefill completo quando non si può riprendere).
3. Scelta dell'effort (`off`, `low`, `high`, `xhigh`) al posto
   dell'interruttore quando è caricato Qwen4; campo opzionale
   `reasoningEffort` nel protocollo; impostazione salvata.
4. Cronologia: conversazioni Qwen4 con la loro variante; continuarle richiede
   Qwen4 caricato, come per le altre varianti.
5. Test; controlli Ruby SwiftUI; `Scripts/build_app.sh`.

**Fatto quando.** Test verdi; app costruita; elenco delle prove manuali nel
report.

### S29 — Prestazioni di Qwen4

**Obiettivo.** Misurare dove va il tempo con Qwen4 e togliere i colli di
bottiglia misurati, senza cambiare i risultati.

**Requisiti.** Modello reale: sì (2.4). Report da leggere: S21–S23 e S25 (misure).

**Una sessione per passo.** Ogni passo misura prima e dopo; chiudi la sessione
dopo il commit e il push di ogni passo.

**Leggi.** D4, D8; C3 (indici 290–299); i report S21–S23 e S25 ("Valori
misurati" e "Note"); `docs/COMMUNITY_BENCHMARKS.md` (solo come misurare).

**Puoi modificare.** File in `Runtime/Inference/Qwen4/`, `Kernels/Qwen4/`,
`Metal/Qwen4/`, `Infrastructure/Streaming/Qwen4/`; test.

**Passi.**

1. Misure di base: decode a contesto corto, a 32K e a 128K; prefill a 8K, 32K
   e 128K; ripartizione per fase (expert, n-gram, indexer, attention, GEMV).
   Tabella nel report.
2. n-gram: se le letture superano il 2% del tempo per token, sovrapponile al
   layer 0 (che non ne ha bisogno) nel decode e al blocco precedente nel
   prefill; altrimenti nessuna modifica.
3. Dimensione del blocco di prefill per i prompt lunghi (2.048 contro
   8.192): scegli con le misure, solo per Qwen4.
4. Indexer nel prefill: threadgroup con più query consecutive che leggono
   insieme le chiavi di blocco, se le misure lo indicano come collo di
   bottiglia.
5. Attention sparsa nel prefill: sfrutta la sovrapposizione dei blocchi
   scelti da query vicine, solo se le misure lo indicano.
6. Dopo ogni modifica: i test di S21 e S22 contro i golden; numeri prima e
   dopo nel report. Nuova proiezione dei tempi a 1M.

**Fatto quando.** Ogni modifica giustificata da una misura; test verdi;
proiezione aggiornata.

### S30 — Validazione finale, misure, benchmark, documentazione ⛔

**Obiettivo.** Correttezza finale, nessuna regressione di Gemma e Qwen3.6,
memoria misurata, contesto lungo, benchmark e documentazione.

**Requisiti.** Modello reale: sì, Qwen4, Qwen3.6 (`scratch/qwen36.gturbo`) e
Gemma 4-bit (`scratch/gemma4.gturbo`) sullo stesso Mac, ciascuno provato con il
primo byte del manifest (1.5).

**Leggi.** C8; `docs/COMMUNITY_BENCHMARKS.md`; i report S21–S29; il report
S27 del piano precedente (`docs/plans/qwen-migration/reports/S27.md`, metodo
della memoria).

**Puoi modificare.** `ContextAdmission.swift` e i suoi test (valori misurati
per Qwen4); `README.md`, `AGENTS.md`, `docs/BENCHMARKS.md`,
`docs/SYSTEM_DESIGN.md`, `docs/RUNTIME_CONTROLS.md`, `docs/OPENAI_SERVER.md`;
script e log in `scratch/`.

**Passi.**

1. Correttezza: tutti i test Qwen4 con il modello (C8; per p6 e per il
   greedy le loro voci, decise dopo S21).
2. Regressione di Gemma 4-bit e Qwen3.6: output greedy sui prompt del
   benchmark identici a quelli di `main`. Senza worktree: annota l'hash di
   `origin/main`, `git checkout --detach origin/main`, build release, salva gli
   output in `scratch/S30/main/`, `git checkout qwen4-support`, build release,
   stessi comandi, confronto byte per byte.
3. Memoria: picco reale (`/usr/bin/time -l`) a 4K, 32K e 128K; non-KV =
   picco − KV − chiavi di blocco − stato lineare, come nel piano precedente;
   in `ContextAdmission` il valore misurato arrotondato per eccesso con
   margine (commento con il metodo).
4. Contesto lungo — **lo esegue l'utente** (decisione del 2026-12-13): tu non
   lanci nessuna passkey. Nel report, per 262.144, 524.288 e 1.048.576:
   se l'ammissione (S23) lo consente su questo Mac, il prefill previsto da
   S29, il comando che crea il prompt (`tools/make_passkey_prompt.py`) e il
   comando del CLI (Appendice E), con cosa annotare.
5. Benchmark — **li esegue l'utente** (decisione del 2026-12-13): tu non
   lanci nessun benchmark. Nel report i comandi esatti secondo
   `docs/COMMUNITY_BENCHMARKS.md` per Qwen4 e Gemma 4-bit, senza controlli
   sperimentali; per Qwen4 come per Qwen3.6 nel protocollo (ragionamento
   disattivato dove il protocollo lo prevede); variante e prefetch effettivo
   da annotare in ogni risultato.
6. Documentazione: README (installazione, uso, contesti, effort), AGENTS.md
   (comandi `--variant qwen4`, controllo del modello `scratch/qwen4.gturbo`,
   download di 31,3 GB da fare solo su richiesta), SYSTEM_DESIGN
   (hyper-connection, n-gram su SSD, QSA, 1M), RUNTIME_CONTROLS,
   OPENAI_SERVER. Controllo dei link. `docs/BENCHMARKS.md` non si tocca in
   S30: si aggiorna con i benchmark dell'utente (passo 5).
7. Report finale: risultati, deviazioni, elenco delle prove nell'app per
   l'utente (installazione; chat con effort `high` e `off`; più turni;
   continuare dopo un riavvio; contesti 512K e 1M solo con Qwen4; HUD con
   memoria e I/O; immagini rifiutate con Qwen4; Gemma e Qwen3.6 come prima). Il
   merge in `main` lo decide l'utente.

**Fatto quando.** Tutto verde; documentazione aggiornata; report finale
completo, con i comandi dei passi 4 e 5 per l'utente.

---

## Appendice A — Header, record n-gram e costanti

`tools/headers.py` legge gli header safetensors con range request (pochi MB,
nessun peso). Le connessioni a volte si chiudono a metà: `fetch` riprova.

```python
# usage: python3 -I headers.py <out_dir>
import json, struct, sys, time, urllib.request, os

REPO = "mlx-community/Qwen4-35B-A3B-4bit-text"
REV = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
SHARDS = 7

def url(name):
    return f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"

def fetch(name, start, end):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url(name), headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as error:
            last = error
            time.sleep(2 * (attempt + 1))
    raise last

def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tensors = {}
    for i in range(1, SHARDS + 1):
        name = f"model-{i:05d}-of-{SHARDS:05d}.safetensors"
        header_len = struct.unpack("<Q", fetch(name, 0, 7))[0]
        header = json.loads(fetch(name, 8, 8 + header_len - 1))
        header.pop("__metadata__", None)
        for key, value in header.items():
            start, end = value["data_offsets"]
            tensors[key] = {"shard": name, "dtype": value["dtype"], "shape": value["shape"],
                            "start": 8 + header_len + start, "bytes": end - start}
    with open(os.path.join(out_dir, "headers.json"), "w") as f:
        json.dump(tensors, f, sort_keys=True)
    print(len(tensors))

if __name__ == "__main__":
    main(sys.argv[1])
```

Byte di un tensore: `fetch(t["shard"], t["start"], t["start"] + t["bytes"] - 1)`.
Un BF16 diventa float32 spostando i suoi 16 bit nella metà alta di un
`uint32`. La riga `r` di una tabella n-gram: `weight` a
`start + r · 64` (64 B), `scales` e `biases` a `start + r · 4` (4 B ciascuno);
il record di D8 è `weight ‖ scales ‖ biases`.

Revisione e SHA dell'indice:

```bash
curl -sL https://huggingface.co/api/models/mlx-community/Qwen4-35B-A3B-4bit-text | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["sha"])'
curl -sL https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/a273992c21ffb7ce7fdfd67c360a6497d5bb364f/model.safetensors.index.json -o scratch/qwen4-facts/index.json
shasum -a 256 scratch/qwen4-facts/index.json
```

`tools/ngram_consts.py` (costanti dell'hash, 3.5):

```python
# usage: python3 -I ngram_consts.py
import math
MASK = (1 << 64) - 1
GAMMA, M1, M2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB

def splitmix64(v):
    v = (v + GAMMA) & MASK
    v = ((v ^ (v >> 30)) * M1) & MASK
    v = ((v ^ (v >> 27)) * M2) & MASK
    return (v ^ (v >> 31)) & MASK

def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))

half = ((1 << 63) - 1) // 248320 // 2
mults = [2 * (splitmix64((1234 + GAMMA * (i + 1)) & MASK) % half) + 1 for i in range(3)]
sizes, p = [], 10_000_000 - 1
for _ in range(16):
    p += 1
    while not is_prime(p):
        p += 1
    sizes.append(p)
print(mults)
print(sizes)
```

## Appendice B — Golden di tokenizer, chat e parser (S2)

Si eseguono con `scratch/qwen4-venv/bin/python -I` dalla radice del
repository. Ogni script imposta queste variabili **prima** di importare
`transformers`, così nulla esce da `scratch/` e nulla viene scaricato:

```python
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = os.path.abspath("scratch/hf-home")
os.environ["HF_MODULES_CACHE"] = os.path.abspath("scratch/hf-modules")
```

Il tokenizer di riferimento si apre dalla cartella locale:
`AutoTokenizer.from_pretrained("scratch/qwen4-reference", trust_remote_code=True)`.
Il codificatore della chat sta nel modulo fratello di quello del tokenizer:

```python
import importlib
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(ref_dir, trust_remote_code=True)
package = type(tok).__module__.rsplit(".", 1)[0]
encoding = importlib.import_module(package + ".encoding_qwen4")
encoder = encoding.Qwen4ChatEncoder(tok)
segments = encoder.encode(messages, tools, add_generation_prompt=True,
                          enable_thinking=None, reasoning_effort="high",
                          preserve_thinking=True)
ids = encoder.to_tokens(segments)
out_segments = [{"text": s.text, "special": s.allow_special} for s in segments]
```

Schema degli script:

```python
# tok_golden.py <ref_dir> <mlx_tokenizer_json> <cases.json> <control_cases.json> <out_dir>
#   dati:      ids = tok.tokenize_segment(text, allow_special=False); decoded = tok.decode(ids)
#   confronto: tokenizers.Tokenizer.from_file(mlx_tokenizer_json).encode(text, add_special_tokens=False).ids
#              solo per i testi senza testi di token speciali; differenze → elenco ed exit 1
#   controllo: ids = tok.tokenize_segment(text, allow_special=True)
# chat_golden.py <ref_dir> <cases.json> <out.json>
#   per ogni caso: segmenti e ids come sopra; controllo:
#   ids == tok.apply_chat_template(messages, tools=..., add_generation_prompt=..., tokenize=True, ...)
#   (se restituisce un dizionario, prendi "input_ids"); casi d'errore: tipo dell'eccezione
# parse_golden.py <ref_dir> <cases.json> <out.json>
#   raw   = encoding.parse_assistant_response_ids(ids, tok)
#   typed = AutoTokenizer.from_pretrained(ref_dir + "/tokenizer-compat").parse_response(
#               tok.decode(ids), prefix=prompt_text, tools=tools)      (solo casi con tool)
```

Tutti i JSON in UTF-8 con `ensure_ascii=False`, `indent=1`; i testi che
contengono i token di controllo si scrivono nei casi con l'escape `<`.

## Appendice C — Comandi utili

```bash
Scripts/test.sh --filter <NomeSuite>
Scripts/test.sh
LC_ALL=en_US.UTF-8 ruby Scripts/check_markdown_links.rb
LC_ALL=en_US.UTF-8 ruby Scripts/check_swiftui_macros.rb --self-test
memory_pressure -Q
swift build -c release
swift run -c release TurboFieldfareRepack --variant qwen4 --dry-run --output scratch/qwen4.gturbo
swift run -c release TurboFieldfareRepack --variant qwen4 --output scratch/qwen4.gturbo
swift run -c release TurboFieldfareRepack --variant qwen4 --output scratch/qwen4.gturbo --resume
swift run -c release TurboFieldfareRepack --verify-install --input-gturbo scratch/qwen4.gturbo
swift run -c release TurboFieldfareCLI --model scratch/qwen4.gturbo --prompt "The capital of France is" --max-new 32
docs/plans/qwen4-migration/tools/bg.sh start NOME COMANDO ARGOMENTI...
docs/plans/qwen4-migration/tools/bg.sh wait NOME
docs/plans/qwen4-migration/tools/bg.sh stop NOME
```

`--variant qwen4` esiste da S4 (installazione reale da S7); il CLI con Qwen4
funziona da S25. `bg.sh stop` ferma solo un processo avviato da `bg.sh start`
con quel nome.

## Appendice D — Golden del modello (S9)

**Prompt** (`tools/cases/model_prompts.json`):

| Nome | Tipo | Testo |
| --- | --- | --- |
| p0 | testo libero | `The capital of France is` |
| p1 | testo libero | `def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n` |
| p2 | testo libero | `La Divina Commedia è un poema scritto da` |
| p3 | testo libero | `人工智能的发展历史可以追溯到` |
| p4 | chat, effort `off` | utente: `What is 17 * 23? Answer with the number only.` |
| p5 | chat, effort `low` | utente: `Name three primary colors.` |
| p6 | chat lungo, effort `off` | il testo di `tools/make_long_prompt.py`: circa 6.000 token di righe numerate (`Record 1234: the code of item 1234 is 5678.`, valori deterministici), una frase con una chiave a metà, e la domanda finale sulla chiave |

Testo libero: `tokenize_segment(text, allow_special=False)` senza token
aggiunti; chat: gli ID del codificatore di riferimento (Appendice B).

**Tabelle n-gram dal disco.** Il modello intero non sta in 36 GB con margine:
carica con `load(model_dir, lazy=True)` e, **prima** di qualunque calcolo,
sostituisci ogni `model.model.layers[1].ple.ple_embedding.ngram_embedding[h]`
con un oggetto che, dati gli indici delle righe, legge da `numpy.memmap` dello
shard giusto (`headers.json` di S1 dà shard, inizio e dimensione dei tre
tensori) i 64 B di `weight` e i 4 B di `scales` e `biases`, e restituisce
`mx.dequantize(w, scales, biases, group_size=64, bits=4)` con la forma
`[..., 128]` (scale e bias: `uint16` → `float32` con lo spostamento di 16 bit →
`mx.bfloat16`). Poi `mx.eval(model.parameters())`. Picco atteso sotto i 24 GB.

**Grandezze da salvare** (primi 8 token di p0, o tutti se meno; chiavi di C7):

- `hidden_p0.json`: `embedding` [T,2048]; `layer0`, `layer1`, `layer3`,
  `layer39` [T,8192] (`H` dopo il layer); `mixer` [T,2048].
- `layer0_internals.json`: `H_in` [T,8192]; `gr_attn_n` [T,8192];
  `gr_attn_d` [T,260]; `gr_attn_x` [T,2048]; `gr_attn_inj` [T,4];
  `qkv_raw` [T,8192]; `z` [T,4096]; `a`, `b` [T,32]; `conv_out` [T,8192]
  (dopo SiLU); `q`, `k` [T,16,128] (dopo la norma L2; `q` già diviso per
  sqrt(128)); `v` [T,32,128]; `beta`, `g` [T,32]; `core_out` [T,32,128];
  `gated_out` [T,32,128]; `mixer_out` [T,2048]; `H_mid` [T,8192];
  `gr_mlp_x` [T,2048]; `gr_mlp_inj` [T,4]; `router_logits` [T,256];
  `router_top_ids`, `router_top_weights` [T,8]; `routed_out`, `shared_out`
  [T,2048] (`shared_out` già moltiplicato per il gate); `moe_out` [T,2048];
  `H_out` [T,8192]; `state_heads0to3` [4,128,128] (`[testa][riga i][colonna c]`).
- `layer1_ple.json`: `H_in` [T,8192]; `rows` [T,16] (interi);
  `ngram_records_hex` [T][16] (i record da 72 B, composti come in D8); `e`
  [T,2048]; `k` [T,8192] (dopo `norm_key`); `v` [T,2048]; `q` [T,8192]; `s`
  [T,4] (dopo la radice con segno); `G`, `N` [T,8192]; `C` [T,8192] (prima di
  SiLU); `ple_out` [T,8192]; `H_after_ple` [T,8192].
- `layer3_internals.json`: `gr_attn_x` [T,2048]; `q`, `gate` [T,16,256] (`q`
  dopo `q_norm`, prima del RoPE); `k`, `v` [T,2,256] (`k` dopo `k_norm`);
  `q_rope` [T,16,256]; `k_rope` [T,2,256]; `idx_q` [T,4,128] (dopo norma e
  RoPE); `idx_kraw` [T,128]; `idx_block_keys` [nb,128] (blocchi completi);
  `attn_out` [T,16,256] (prima del gate); `gated` [T,4096]; `mixer_out`
  [T,2048]; `H_out` [T,8192].
- `qsa_p6.json`: per 8 posizioni di p6 oltre 2.048 (per esempio 2.100, 2.500,
  3.000, 3.500, 4.000, 4.500, 5.000 e l'ultima) e per i layer 3 e 39: `blocks`
  [8,512] (ID ordinati), `scores_sel` [8,512], `score_512th` [8], `H_out`
  [8,8192].
- `rope.json`: posizioni 0, 1, 2.047, 2.048, 65.535, 262.143, 524.287,
  1.048.575; `input` [8,256] (vettori casuali con seme fisso); `mlx` [8,256]
  (dal modulo RoPE che il modello usa, applicato alla posizione); `float64`
  [8,256] (formula di 3.5 in numpy `float64`, con `inv_freq` FP32 come Hugging
  Face e angolo FP32).

Per p6 non calcolare mai tutti i logit (6.000 × 248.320 float sono 6 GB):
calcola gli stati con `model.model(...)` e applica `lm_head` solo alle
posizioni salvate (ogni 64-esima posizione oltre 2.048 per `logits_topk`,
l'ultima per `logits_last`). Le grandezze interne si catturano sostituendo
temporaneamente il `__call__` del sottomodulo con uno che salva ingressi e
uscite e chiama l'originale; verifica che l'uscita del layer coincida con
quella senza cattura.

**Scheletro di `make_model_golden.py`:**

```python
# usage: scratch/qwen4-venv/bin/python -I make_model_golden.py <model_dir> <headers.json> <prompts.json> <out_dir>
import base64, json, sys
import mlx.core as mx
import numpy as np
from mlx_lm import load

def enc(a, f16=False):
    a = np.asarray(a, dtype=np.float32)
    if f16:
        return {"shape": list(a.shape), "f16b64": base64.b64encode(a.astype("<f2").tobytes()).decode()}
    return {"shape": list(a.shape), "f32b64": base64.b64encode(a.astype("<f4").tobytes()).decode()}

model, tok = load(sys.argv[1], lazy=True)
# 1. sostituisci le 16 tabelle n-gram con letture dal disco (sopra), poi mx.eval(model.parameters())
# 2. ids dei prompt; logits_topk.json, logits_last.json (f16), greedy.json (32 token, argmax, con cache)
# 3. hidden_p0.json e le grandezze interne, catturate come descritto sopra
# 4. qsa_p6.json: cattura l'uscita dell'indexer (posizioni e validità) dei layer 3 e 39
# 5. rope.json
```

## Appendice E — Prova passkey (S25, S30)

`tools/make_passkey_prompt.py <token_approssimativi> <seme> <out.json>` scrive
un file per `--messages-file`: un unico messaggio utente con righe di
riempimento deterministiche (come p6), la frase
`The secret passkey is NNNNN. Remember it.` a metà (`NNNNN` dal seme), e alla
fine la domanda `What is the secret passkey? Answer with the number only.`.
Stima 1,3 token per parola; il CLI stampa il numero vero di token del prompt,
che va nel report. Comando tipo (i nomi dei flag di contesto vanno presi da
`--help`):

```bash
/usr/bin/time -l .build/release/TurboFieldfareCLI --model scratch/qwen4.gturbo --messages-file scratch/S23/passkey-131072.json --no-thinking --max-new 16 <flag del contesto> 131072
```

Esito: la risposta contiene la chiave. Nel report: token del prompt, tempo di
prefill, token al secondo, picco di memoria (`maximum resident set size` e
`peak memory footprint`), risposta.
