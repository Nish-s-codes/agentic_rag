# Agentic Hybrid RAG over PDF Libraries

A question-answering system for a local library of PDF documents (built with research papers in mind). It combines **hybrid retrieval** (dense + BM25), **cross-encoder reranking**, and a **LangGraph agent** that routes questions, splits multi-part questions, checks whether the retrieved evidence is good enough, retries with rewritten queries, and answers with page-level citations.

## Features

- **Hybrid search**: `bge-small-en-v1.5` dense vectors plus BM25 sparse vectors in Qdrant, fused with Reciprocal Rank Fusion (RRF).
- **Reranking**: a `ms-marco-MiniLM-L-6-v2` cross-encoder re-scores the fused candidates.
- **Smart routing**: each message goes to one of five paths: chat, summary, docs (RAG), or general knowledge.
- **Query decomposition**: multi-part questions are split into up to 3 sub-questions and searched separately.
- **Self-correcting retrieval**: an LLM grader checks coverage per sub-question; uncovered parts are rewritten and retried (max 2 retries), unless reranker scores suggest the topic is simply not in the library.
- **Honest answers**: parts not covered by the documents are explicitly reported as missing instead of guessed.
- **Citations**: answers cite `(file.pdf, p.N)`, and the source list printed afterwards is verified against retrieved chunks.
- **Conversation memory**: follow-up questions ("what about the second paper?") are rewritten into standalone questions.
- **Prompt-injection hardening (soft)**: excerpts are wrapped in `<excerpt>` tags and the model is told to treat them as data only.
- **Resumable, idempotent ingestion**: content hashing, deterministic chunk IDs, batch checkpoints, and stale chunk removal.
- **Provider-agnostic LLM**: any OpenAI-compatible endpoint (defaults to Groq with `openai/gpt-oss-120b`).

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline indexing"]
        P[("docs/*.pdf")] --> I["ingest.py"]
        P --> S["summarize.py"]
        I --> C[("Qdrant: docs_hybrid<br/>dense + sparse")]
        S --> D[("Qdrant: doc_summaries<br/>dense")]
    end

    subgraph Online["Online querying"]
        U([User]) --> A["Agent (LangGraph)"]
        A <--> C
        A <--> D
        A <--> L["LLM (OpenAI-compatible)"]
        A --> R([Answer + sources])
    end
```

## Agent workflow

```mermaid
flowchart TD
    Q([Question]) --> SA["standalone():<br/>resolve follow-up references"]
    SA --> RT{"route()"}

    RT -->|greeting / arithmetic| DIR["direct<br/>LLM answers"]
    RT -->|summary of a named doc| SUM["summary<br/>return stored summary"]
    RT -->|library unrelated| GEN["general<br/>LLM answer + disclaimer"]
    RT -->|answerable from docs| RET["retrieve<br/>decompose, hybrid search, rerank"]

    RET --> GR["grade<br/>which sub-questions are covered?"]
    GR --> AG{"after_grade()"}
    AG -->|"all covered, OR missing parts look absent, OR retries exhausted"| GENR["generate<br/>answer with citations"]
    AG -->|"retryable gaps and retries left"| RW["rewrite<br/>new search queries"]
    RW --> RET

    DIR --> E([END])
    SUM --> E
    GEN --> E
    GENR --> E
```

### Routing decision order

```mermaid
flowchart TD
    A[Message] --> B{"Matches CHAT_RE?<br/>greeting / simple math"}
    B -->|yes| DIRECT[direct]
    B -->|no| C{"Looks like a summary request,<br/>12 words or fewer,<br/>and names a known doc?"}
    C -->|yes| SUMMARY[summary]
    C -->|no| D["Fetch 5 closest doc summaries"]
    D --> E{Any summaries?}
    E -->|no| DOCS[docs]
    E -->|yes| F["LLM classifies:<br/>CHAT / SUMMARY / DOCS / GENERAL"]
    F --> DIRECT
    F --> SUMMARY
    F --> DOCS
    F --> GENERAL[general]
```

### Retrieval pipeline (per query)

```mermaid
flowchart LR
    Q[Query] --> DE["Dense embed<br/>(with BGE prefix)"]
    Q --> SE["BM25 sparse embed"]
    DE --> DS["Top 40 dense"]
    SE --> SS["Top 40 BM25"]
    DS --> RRF["RRF fusion<br/>keep 20"]
    SS --> RRF
    RRF --> CE["Cross-encoder rerank"]
    CE --> TOP["Top-k chunks<br/>(6 / 4 / 3 depending on sub-question count)"]
```

### Ingestion pipeline

```mermaid
flowchart TD
    A["docs/*.pdf"] --> B{"Hash in manifest?"}
    B -->|same hash| SKIP1[Skip: already ingested]
    B -->|new name, same hash as another file| SKIP2[Skip: duplicate content]
    B -->|new or changed| C["Parse pages (PyMuPDF)"]
    C --> D["Split: 1000 chars, 200 overlap"]
    D --> E{"is_noisy()?"}
    E -->|"yes: chart labels, numbers, tiny lines"| X[Drop]
    E -->|no| F["Deterministic chunk ID<br/>uuid5(source, page, text hash)"]
    F --> G["Compare with IDs stored in Qdrant"]
    G --> H["Embed new chunks in batches of 128<br/>dense + BM25, upsert (checkpoint)"]
    G --> I["Delete stale chunks"]
    H --> J["Record hash in manifest"]
    I --> J
```

## Project structure

> File names for the agent script are not fixed by the code; this README calls it `agent.py`. Rename as you like.

```
.
├── agent.py             # LangGraph agent + CLI chat loop (retrieval, routing, generation)
├── ingest.py            # PDF -> chunks -> dense + BM25 vectors -> Qdrant (docs_hybrid)
├── summarize.py         # LLM title + summary per PDF -> Qdrant (doc_summaries)
├── llm.py               # OpenAI-compatible chat model configuration
├── docs/                # your PDFs (git-ignored)
├── manifest_hybrid.json # ingestion state (git-ignored, auto-generated)
├── summaries.json       # summarization state (git-ignored, auto-generated)
├── .env                 # secrets (git-ignored)
└── qdrant_storage/      # Qdrant data volume (git-ignored)
```

## Prerequisites

- Python 3.10+
- Docker (for Qdrant), or any reachable Qdrant instance
- An API key for an OpenAI-compatible LLM provider (Groq by default)

## Installation

```bash
git clone <your-repo-url>
cd <your-repo>

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install langgraph langchain-openai langchain-text-splitters \
            sentence-transformers fastembed qdrant-client \
            pymupdf python-dotenv
```

Start Qdrant:

```bash
docker run -d --name qdrant -p 6333:6333 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
```

Create a `.env` file:

```env
LLM_API_KEY=your_api_key_here
# Optional overrides
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
```

Verify the LLM connection:

```bash
python llm.py
```

## Usage

### 1. Add PDFs

Put your PDFs in `docs/`.

### 2. Build the chunk index

```bash
python ingest.py
```

Safe to re-run at any time. Unchanged files are skipped, changed files are updated incrementally, and an interrupted run resumes from the last saved batch.

### 3. Build the document summaries

```bash
python summarize.py
```

This powers routing and "summarize paper X" requests. It sleeps 6 seconds between documents to respect free-tier rate limits. If you skip this step, the agent still works but routes everything non-chat to the document search path.

### 4. Ask questions

```bash
python agent.py
```

```
Question (or 'quit'): How does the paper on LoRA reduce trainable parameters, and how does it compare with adapters?

[route] -> docs
[retrieve] queries: ['How does LoRA reduce trainable parameters?', 'How does LoRA compare with adapters?']
[grade] covered: [True, True]
ANSWER:
 ... (lorapaper.pdf, p.4) ...

SOURCES:
 - lorapaper.pdf p.4
 - lorapaper.pdf p.7
```

Example message types:

| You type | Route |
|---|---|
| `hello`, `2 + 2` | direct |
| `summarize <paper name>` | summary (stored summary, no LLM call) |
| `What loss function does X use?` | docs (retrieve, grade, generate) |
| `Who won the 2018 World Cup?` | general (with a disclaimer) |
| `and what about its limitations?` | rewritten using history, then routed |

### Programmatic use

```python
from agent import run_turn

history = []
out = run_turn("What datasets were used in the BERT paper?", history)
print(out["answer"], out["sources"])
```

## Configuration

Tunables at the top of the agent script:

| Constant | Default | Meaning |
|---|---|---|
| `MAX_RETRIES` | `2` | Max rewrite-and-retrieve loops |
| `NOT_IN_LIBRARY` | `-8.0` | Reranker score below which a missing sub-question is treated as absent (no retry) |
| `MIN_CHUNK_SCORE` | `0.0` | Minimum reranker score for a chunk to be kept as evidence |
| `HISTORY_TURNS` | `3` | Past turns used to resolve follow-ups |
| `PER_QUERY` | `{1: 6, 2: 4, 3: 3}` | Chunks kept per query, by number of sub-questions |
| `PREFETCH` | `40` | Candidates from each of dense and BM25 before fusion |
| `CANDIDATES` | `20` | Fused candidates sent to the reranker |

Ingestion (`ingest.py`): `chunk_size=1000`, `chunk_overlap=200`, `BATCH=128`.

## Tech stack

| Component | Tool |
|---|---|
| Orchestration | LangGraph |
| Vector DB | Qdrant (named dense + sparse vectors, RRF fusion) |
| Dense embeddings | `BAAI/bge-small-en-v1.5` (384-dim) |
| Sparse embeddings | `Qdrant/bm25` via FastEmbed |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| PDF parsing | PyMuPDF |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| LLM | Any OpenAI-compatible API (default: Groq, `gpt-oss-120b`) |

## Limitations

**Document handling**
- **No OCR.** Scanned PDFs yield no text and are skipped with a "no text (scanned?)" message.
- **Tables, figures and equations are weak.** PyMuPDF plain-text extraction loses structure, and `is_noisy()` deliberately drops number-heavy or short-line chunks, so some legitimate table or formula content is never indexed.
- **Chunks are page-bound.** Text is split per page, so passages spanning a page break are cut and cross-page context is lost.
- **English only.** Both embedding models and the BM25 setup are English-oriented.
- **Deleted PDFs are not removed.** Removing a file from `docs/` does not delete its chunks or summary from Qdrant.

**Summaries and routing**
- Summaries use only the **first ~4,000 characters** of each PDF, so they reflect the abstract and introduction, not the whole paper. The prompt also assumes the document is a research paper.
- `summarize.py` tracks files by name only. If a PDF changes, its summary is not regenerated unless you delete its entry from `summaries.json`.
- Named-document detection (`find_named_doc`) is a substring match on the file name or the part of the title before a colon. Short or generic names can mis-trigger, and different phrasing will miss.
- The summary route only fires for short queries (12 words or fewer) or when the LLM router picks it; it returns the stored summary rather than reading the full document.
- Routing, grading and decomposition depend on the LLM following output formats. Malformed output falls back to safe defaults, but those defaults can reduce quality (for example, if the grader's JSON cannot be parsed, all parts are assumed covered and no retry happens).

**Retrieval and answering**
- `NOT_IN_LIBRARY = -8.0` and `MIN_CHUNK_SCORE = 0.0` are heuristics tied to the MS MARCO MiniLM score scale. If you change the reranker, retune them.
- Decomposition is capped at 3 sub-questions, and each gets only 3 to 6 chunks, so very broad questions get shallow evidence.
- Grading is LLM-judged on the retrieved text and can be wrong in either direction.
- Citation verification only checks that a cited `(file, page)` was among retrieved chunks. It does not verify that the claim is actually supported. If no valid citation is found, the source list falls back to all positively-scored chunks.
- Prompt-injection protection is a prompt-level mitigation only and is not a security guarantee.
- There is no streaming; the full answer prints once the graph finishes.

**Conversation and operations**
- History is **in memory only** (lost on exit) and uses just the last 3 turns, with answers truncated to 300 characters.
- Follow-up detection is regex-based (pronouns, "what about", very short messages). Some implicit follow-ups will not be rewritten.
- The chat regex handles only simple arithmetic; anything more complex goes through the LLM.
- Models are loaded at import time, so startup is slow and memory use is noticeable (three local models).
- Free-tier LLM rate limits can cause slow summarization and occasional retries (the `ask()` helper uses exponential backoff, 3 tries).
- Single-user, single-process CLI: no auth, no multi-tenant isolation, and Qdrant runs without an API key by default.
- No automated tests or evaluation set are included, so retrieval quality changes are not measured.

## Ideas for improvement

- Add OCR (for example Tesseract or OCRmyPDF) for scanned PDFs.
- Layout-aware parsing for tables and figures.
- Streaming responses and a web UI (FastAPI, Streamlit or Gradio).
- Persistent conversation memory.
- Retrieval evaluation (hit rate, MRR) and answer faithfulness checks.
- Sync step to remove deleted PDFs from Qdrant.
- Regenerate summaries when a file's hash changes.
- Sentence-level citation checking.

## License
MIT