# BarPal.ai — Local-First Legal Document AI (Rust)

**A single-binary Rust legal RAG workspace for 100% offline contract analysis with hybrid vector-keyword search, verifiable clause citations, and claim-level hallucination scoring.**

BarPal.ai helps founders, solo practitioners, and startup teams review NDAs, MSAs, employment contracts, and bylaws completely on `localhost`—with zero cloud APIs, zero data egress, and zero hosting costs.

---

## Key Features

- **100% Air-Gapped Local Execution:** Runs locally in a single **12 MB** compiled Rust binary (`Axum` + `Tokio`) with the frontend embedded via `rust-embed`, `SQLite` persistence (`~/.barpal/barpal.db`), and local **Ollama** inference (`gemma4:12b` + `nomic-embed-text`).
- **Legal-Only Domain Enforcement:**
  - **Upload Gate:** Multi-signal deterministic scorer rejects non-legal documents in `< 1 ms` and uses a lightweight LLM verification pass on borderline excerpts so recipes, resumes, and general prose are never indexed.
  - **Query Gate:** Strict system guardrails and low-relevance retrieval short-circuiting refuse off-topic, non-legal prompts across `/query`, `/query/stream`, and `/evaluate`.
- **Legal-Grade Parsing & Chunking:**
  - **PDF:** Page-by-page extraction (`pdftotext` → `lopdf` → `pdf-extract`) with automatic local **Tesseract OCR** fallback (`pdftoppm` + `tesseract`) on scanned pages.
  - **DOCX:** Parses `word/document.xml` directly to extract both paragraphs and tables (fee schedules, liability caps, notice periods).
  - **Parent-Child Recursive Chunker:** Splits cleanly on UTF-8 boundaries, indexing 480-char child chunks while passing expanded clause windows + detected section headings to the LLM.
- **Hybrid Search (`sqlite-vec` + `FTS5` + RRF):** Combines dense cosine similarity (`sqlite-vec`) with BM25 lexical search (`SQLite FTS5`) using Reciprocal Rank Fusion and span-overlap deduplication—so exact identifiers like `Section 7.2` or `$250,000` are never missed.
- **Real-Time Streaming & Source Verification:** Live SSE token streaming, persistent multi-turn conversation context, and clickable citation chips that open a slide-over source inspector showing the exact retrieved clause text.
- **Claim-Level RAGAS Evaluation:** Decomposes answers into atomic factual claims to verify *Faithfulness*, scores per-passage *Context Precision* and *Answer Relevance* concurrently, and reports their harmonic mean.
- **Native Monochrome Workspace:** Clean light/dark UI (synced to OS preference) with native system typography, copy actions, click-to-filter document library, and offline block-level markdown rendering.

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    Single Rust Binary (barpal, ~12 MB)                  │
│                  (frontend/ embedded via rust-embed)                    │
├─────────────────────────────────────────────────────────────────────────┤
│  Axum HTTP + SSE Server (http://127.0.0.1:8000)                         │
│   ├── Ingestion: PDF (pdftotext/lopdf + Tesseract OCR) & DOCX (XML)     │
│   ├── Domain Guard: Multi-signal scorer + borderline LLM check          │
│   ├── Chunking: Recursive UTF-8 Parent-Child Clause Splitter            │
│   ├── Hybrid Search: SQLite FTS5 (BM25) + sqlite-vec (Cosine) + RRF     │
│   ├── Storage: documents (SHA-256), chunks, conversations, messages       │
│   └── SSE Streaming Q&A + Claim-Level RAGAS Evaluator                   │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ localhost HTTP
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       Local Ollama Runtime                              │
│   ├── Embeddings: nomic-embed-text                                      │
│   └── Legal Reasoning LLM: gemma4:12b (or --model qwen3:8b)             │
└─────────────────────────────────────────────────────────────────────────┘
```

### Engineering Evolution & Trade-Offs
BarPal.ai originally started as a Python `FastAPI` + `ChromaDB` app, moved to `NVIDIA Inference API + Pinecone Serverless` to fit cloud free-tier memory caps, and was ultimately **re-architected into Local-First Rust + SQLite + Ollama** because:
1. **Legal confidentiality requires local-first execution:** Real users cannot upload sensitive NDAs to shared cloud demos.
2. **Single-binary distribution:** Shipping one native binary (`rust-embed` + bundled `SQLite`) eliminates Python virtual environments, Docker setups, and external vector DB services.
3. **16 GB Apple Silicon tuning:** Disabling hidden thinking-token generation (`think: false`), quantizing Ollama's KV cache (`q8_0` + Flash Attention), capping `num_ctx: 4096`, and deduplicating overlapping spans cut local inference latency significantly while preserving `gemma4:12b` reasoning.

---

## Quick Start

### 1. Prerequisites
- **Rust** (`1.80+`)
- **Ollama**
- Optional (for complex layouts and scanned PDF OCR): **Poppler** (`pdftotext`, `pdftoppm`) and **Tesseract** (`tesseract`)

On macOS (Homebrew):
```bash
brew install rust ollama poppler tesseract
```

### 2. Start Ollama & Pull Local Models
For 16 GB RAM machines (recommended with Flash Attention and `q8_0` KV cache):
```bash
OLLAMA_FLASH_ATTENTION="1" OLLAMA_KV_CACHE_TYPE="q8_0" ollama serve
```
In another terminal:
```bash
ollama pull gemma4:12b
ollama pull nomic-embed-text
```

### 3. Build & Run
```bash
cd backend-rs
cargo run --release
```
BarPal starts at `http://127.0.0.1:8000` and opens your browser automatically.

### CLI Options
```text
--port <PORT>            Local server port [default: 8000]
--host <HOST>            Bind address [default: 127.0.0.1]
--data-dir <PATH>        SQLite storage directory [default: ~/.barpal]
--ollama-url <URL>       Ollama base URL [default: http://127.0.0.1:11434]
--model <MODEL>          Ollama chat model [default: gemma4:12b]
--embed-model <MODEL>    Ollama embed model [default: nomic-embed-text]
--num-ctx <TOKENS>       Context window size [default: 4096]
--top-k <N>              Retrieved passages per query [default: 3]
--dev-frontend <PATH>    Serve frontend from disk during UI development
--no-open                Do not auto-open browser on startup
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Returns service status, SQLite doc count, and Ollama model readiness. |
| `POST` | `/upload` | Queues async PDF/DOCX extraction, legal check, chunking, and embedding. |
| `GET` | `/upload/status/{job_id}` | Polls ingestion job (`queued` → `processing` → `done` / `error`). |
| `POST` | `/query/stream` | Streams SSE `sources`, `token`, and `done` events using hybrid search + Ollama. |
| `POST` | `/query` | Non-streaming JSON Q&A endpoint. |
| `DELETE` | `/conversations/{conv_id}` | Clears stored turns for a conversation. |
| `POST` | `/evaluate` | Queues claim-level RAGAS evaluation (`Faithfulness`, `Answer Relevance`, `Context Precision`). |
| `GET` | `/evaluate/status/{job_id}` | Polls evaluation job status. |
| `GET` | `/documents` | Lists indexed documents from SQLite. |
| `DELETE` | `/documents/{doc_id}` | Deletes a document and all associated chunks/vectors. |
| `GET` | `/debug/query?q=...` | Returns raw hybrid RRF, cosine, and BM25 scores for diagnostics. |

---

## Testing & CI

```bash
cd backend-rs
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

GitHub Actions CI (`.github/workflows/ci.yml`) runs formatting, Clippy (`-D warnings`), and all unit + `wiremock` HTTP integration tests.

GitHub Actions CI (`.github/workflows/ci.yml`) runs formatting, Clippy (`-D warnings`), and all unit + `wiremock` HTTP integration tests.

---

## Current Scope & Roadmap
- Designed today as a **single-user local workstation tool** (no multi-tenant auth, client/matter workspaces, or side-by-side PDF bounding-box highlighting yet).
- Planned next steps: client/matter workspace isolation, defined-term & cross-reference resolution (`"Subject to Section X"`), and batch contract CSV extraction.

---

*Disclaimer: BarPal.ai provides informational document analysis only and is not a substitute for professional legal counsel.*
