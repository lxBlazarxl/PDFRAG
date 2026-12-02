# Enterprise Document RAG

Retrieval-Augmented Generation over a folder of internal PDFs. Questions are
answered only from the indexed documents, and every answer cites the file and
page it came from.

## How it works

```
INDEX (once)    data/*.pdf -> chunks -> embeddings -> ChromaDB (storage/)
                  ingest.py

ASK (per query) question -> embedding -> top-k chunks -> LLM -> cited answer
                  chain.py  ->  retrieve.py      ->  answer.py
```

The model never sees the whole corpus — only the handful of chunks retrieved
for that question. That is what makes answers attributable, keeps documents
current without retraining, and lets the system say "not in the documents"
instead of inventing something.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # then add AICREDITS_API_KEY
python make_sample_docs.py   # writes 3 synthetic policy PDFs to data/
```

The default backend is **AICredits**, an OpenAI-compatible gateway that serves
both chat and embeddings, so a single key covers the whole system:

| Purpose | Model | Notes |
|---|---|---|
| LLM | `mistralai/mistral-nemo` | Change via `AICREDITS_MODEL` |
| Embeddings | `openai/text-embedding-3-small` | Change via `AICREDITS_EMBED_MODEL` |

Swap `AICREDITS_MODEL` freely — the catalogue has 440 models. Browse it free
(public, unauthenticated, no credit used):

```bash
curl https://api.aicredits.in/api/models
```

Want no gateway at all? Set `EMBEDDING_PROVIDER=local` and install
`sentence-transformers` — no network, no per-chunk cost, but it pulls in torch.
Other backends (`groq`, `openai`, `ollama`) are available by changing
`LLM_PROVIDER` / `EMBEDDING_PROVIDER`.

### Cost

Every call is billable: indexing embeds each chunk once, and each question
embeds the question plus generates an answer. Indexing is a one-off cost
(18 chunks for the sample corpus, effectively free). Re-running `evaluate.py`
costs 25 questions' worth of generation — that's the step worth doing
deliberately rather than on every code change.

## Use

```bash
python cli.py index                      # build the index (run after any doc change)
python cli.py ask "How many annual leave days do I get?"
python cli.py ask "..." --debug          # also show retrieved chunks
python cli.py ask "..." --source it_security_policy.pdf   # restrict to one doc
python cli.py chat                       # interactive
```

### Web interface (single file)

```bash
python webapp.py                         # upload, index and ask, in one page
```

Opens on `http://<server-ip>:8000`. One self-contained `index.html`, no build
step, no dependencies beyond the project itself — it uses Python's `http.server`
rather than a framework.

Three steps on the page:

1. **Add documents** — drag PDFs in, or click to choose. Each file is validated
   and its page count read back, so a scan with no text layer is reported
   immediately rather than silently producing an empty index. Files can be
   deleted from the list.
2. **Build the index** — confirms first, since it calls the embedding API once
   per chunk. Runs in the background with a progress indicator.
3. **Ask a question** — answer, sources, and the retrieved passages.

The sidebar shows which files are actually in the index, so a newly uploaded
file is visibly "not indexed" until you re-run step 2.

| Endpoint | Purpose |
|---|---|
| `GET /` | the page |
| `GET /api/status` | corpus, index state, config |
| `POST /api/upload` | multipart PDF upload |
| `POST /api/index` | start a rebuild |
| `POST /api/ask` | `{question, k, source}` |
| `DELETE /api/doc` | remove one PDF |

Uploads are capped at 50 MB, must carry a real `%PDF` header, and are written by
**basename only** — a name like `../../config.py` becomes `config.py.pdf`, so an
upload cannot escape `data/` or overwrite project code.

This writes to disk and can spend money, so it binds to `0.0.0.0` only because
the project lives on a home server. Anyone on the LAN can upload and trigger a
paid rebuild. Use `--host 127.0.0.1` to restrict it, and do not expose it to the
internet.

### Web interface (Gradio)

```bash
python app.py                            # listening on all interfaces
```

Prints the LAN URLs to open, e.g. `http://192.168.29.150:7860`. Useful when the
project lives on a home server and you browse from another machine.

Shows the answer, its sources, and an expandable panel with **the exact
passages the model was given** — open the PDF and verify any claim in seconds.

Sidebar has the live config and a `k` slider. Tick **Offline** to replay recorded
answers with no network and no API cost, so a presentation cannot fail on wifi.

Flags:

| Flag | Default | Effect |
|---|---|---|
| `--host` | `0.0.0.0` | `127.0.0.1` to restrict to the server itself |
| `--port` | `7860` | Change if the port is taken |
| `--share` | off | Public Gradio link. Avoid — see below |

**Security note.** Binding to `0.0.0.0` means anyone who can reach your network
can query the interface, and live mode spends your API credit. Keep it on a
trusted home LAN, run in offline mode for demonstrations, and never expose it to
the public internet. Gradio's `--share` creates a public URL — not recommended
here. `--host 127.0.0.1` restricts access to the server if that matters.

## Demonstrating it to an examiner

Prepare once, beforehand:

```bash
python cli.py index        # build the index
python demo.py --record    # capture 4 answers to cache/ (costs ~Rs 0.01)
```

Then, in front of the examiner:

```bash
python demo.py             # instant, offline, free, cannot fail
```

Four scripted demos, chosen to show four different behaviours: a plain lookup
with a page citation, a two-section composite question, an **unanswerable**
question that must refuse, and a **prohibition** question where the interesting
part is what the policy does *not* allow.

Each demo prints the answer, its sources, **and the exact chunks the model was
given**. That last part is the strongest evidence available that the system
reads the documents rather than guessing — worth pausing on.

`demo.py` replays from `cache/` and never touches the network, so wifi failure,
rate limits or an empty wallet cannot break the demonstration. Verified by
running it with a deliberately invalid API key.

If the examiner wants to ask their own questions, use `python cli.py chat` —
but note each answer takes ~3-4 s and needs the network, so keep that as the
follow-up, not the opening.

### Demo-day checklist

- [ ] `storage/` index built — a missing index fails immediately
- [ ] `python demo.py` run through once, unattended, before you walk in
- [ ] **`python app.py` opened once** if you plan to use the web UI, and left in
      offline mode
- [ ] **`.env` closed and not visible.** It contains a live paid API key. Do not
      screen-share a desktop with it open, and never commit it.
- [ ] Terminal font large enough to read from a distance
- [ ] `python evaluate.py` results ready in `eval/RESULTS.md`, in case they ask
      how it was measured

## Feeding your own PDFs

```bash
cp ~/Downloads/policy.pdf data/
python cli.py index
python cli.py ask "..."
```

Only `.pdf` files in `data/` are read, and they must contain a text layer —
scanned documents have none and will be skipped with a message. Word tables
extract without their row/column structure, which can produce confident but
wrong pairings of values and rows. Check a document with
`python cli.py ask "..." --debug` before trusting it in a demo.

## Evaluate

```bash
python evaluate.py                       # deterministic metrics, 25 questions
python evaluate.py --ragas               # + LLM-judged metrics
```

Writes `eval/RESULTS.md`. Five metrics, no LLM judge required:

- **Retrieval hit rate** — did the correct document appear in the top-k?
- **Citation accuracy** — were all cited pages from the right document?
- **Key-fact coverage** — did the answer contain the expected facts?
- **Refusal accuracy** — on unanswerable questions, did it decline?
- **Latency**

These are the numbers for the report. RAGAS is optional and version-fragile; it
never blocks a run.

## Layout

| File | Role |
|---|---|
| `config.py` | All tunables; builds embedding + LLM backends from env |
| `loaders.py` | pypdf -> `Document`, with page metadata |
| `ingest.py` | Load, chunk, embed, persist. `--append` to add incrementally |
| `retrieve.py` | Similarity search, source filtering, scores |
| `answer.py` | Grounded prompt; citation tags are pre-baked into the context |
| `chain.py` | `DocumentAssistant.ask()`; opens the index once |
| `evaluate.py` | Metrics + report generation |
| `cli.py` | `index` / `ask` / `chat` |
| `demo.py` | Scripted examiner demo, replays offline from `cache/` |
| `app.py` | Gradio web interface (read-only: ask + inspect) |
| `webapp.py` | Single-file web app on `http.server`: upload, index, ask |
| `index.html` | Its UI — self-contained, no build step |
| `make_sample_docs.py` | Synthetic corpus generator |

`storage/` holds the index and is gitignored — it is always regenerable from
the PDFs, never the source of truth.

## Tuning

Change these in `.env` and re-run `python cli.py index` (chunking changes
require a rebuild; `TOP_K` does not):

```
CHUNK_SIZE=800     # smaller = more precise, more chunks, more embedding cost
CHUNK_OVERLAP=120  # guards against a sentence being cut at a boundary
TOP_K=4            # chunks handed to the LLM
```

Phase 3 in `PLAN.md` covers hybrid retrieval, rerankers and structure-aware
chunking — each to be validated against `evaluate.py`, keeping only changes
that move the numbers.
