# BarPal.ai — Enterprise-Grade Legal RAG System

BarPal.ai is a highly performant, production-ready Retrieval-Augmented Generation (RAG) system designed to help startups and SMEs analyze legal documents (NDAs, contracts, bylaws).

Moving beyond a basic AI wrapper, this project demonstrates technical rigor through **cloud-native embeddings** via the NVIDIA Inference API, persistent vector storage on **Pinecone Serverless**, seamless integration with **Gemma 4 (31B)**, and a robust **LLM-as-judge evaluation framework** inspired by RAGAS — all deployable for free on Render.

---

## ✨ Core Capabilities

- **Cloud-Native Embeddings**: Documents are embedded using NVIDIA's `nv-embedqa-e5-v5` model (1024-dim vectors) via the NVIDIA Inference API — no local GPU or PyTorch required.
- **Persistent Vector Storage**: Pinecone Serverless free tier stores all vector embeddings. Data **survives Render restarts and redeploys** — unlike ephemeral local databases.
- **Advanced Ingestion**: Parses PDFs (`pdfplumber`) and DOCX files (`python-docx`). Uses recursive character text splitting (500 char size, 50 char overlap) to preserve semantic clause boundaries.
- **Non-Blocking Async Pipeline**: Both document ingestion and RAGAS evaluation run as **background tasks** with a job-ID polling pattern — avoiding Render's 30-second HTTP proxy timeout.
- **Gemma 4 Powered Analysis**: Leverages Google's `gemma-4-31b-it` model via the NVIDIA Inference API for sophisticated legal reasoning, risk flagging, and contract summarization.
- **RAGAS Evaluation Framework**: Built-in concurrent evaluation pipeline measuring *Faithfulness*, *Answer Relevance*, and *Context Precision* using LLM-as-a-judge techniques.
- **Modern Architecture**: FastAPI backend coupled with a vanilla, zero-dependency HTML/JS/CSS frontend. The frontend polls job status endpoints for real-time progress updates without SSE.
- **Ultra-Low RAM Footprint**: By offloading embeddings to the NVIDIA API and vectors to Pinecone, the app uses **< 80 MB RAM** — well within Render's 512 MB free tier limit.

---

## 🏗️ Technical Architecture

```text
┌─────────────────┐       REST / JSON        ┌────────────────────────────────┐
│                 │ ◄───────────────────── ► │           FastAPI Backend      │
│  Vanilla JS UI  │                          │                                │
│ (app.js, CSS)   │  ┌────────────────┐      │ ┌────────────────────────────┐ │
│                 ├──► File Upload    ├──────┼─► PDF/DOCX Parsing           │ │
│  Job Polling    │  └────────────────┘      │ │ Recursive Chunking (500c)  │ │
│  (status API)   │                          │ └──────────────┬─────────────┘ │
└─────────────────┘                          │                ▼               │
                                             │ ┌────────────────────────────┐ │
                                             │ │ NVIDIA Embeddings API      │ │
                                             │ │ nv-embedqa-e5-v5 (1024-dim)│ │
                                             │ └──────────────┬─────────────┘ │
                                             │                ▼               │
┌─────────────────────┐    Upsert / Query    │ ┌────────────────────────────┐ │
│  Pinecone Serverless│ ◄────────────────────┼─┤ Vector Store (persistent)  │ │
│  (Cloud, Free Tier) │                      │ └────────────────────────────┘ │
└──────────┬──────────┘                      │                                │
           │ Top-K Chunks                    │ ┌────────────────────────────┐ │
           ▼                                 │ │ Gemma 4 31B API Client     │ │
┌─────────────────────┐  System Prompt +     │ │ (SSE Stream Parsing)       │ │
│  NVIDIA Inference   │ ◄─Context + Query────┼─┤ Retry + Exponential Backoff│ │
│  API (Gemma 4 31B)  │                      │ └────────────────────────────┘ │
└─────────────────────┘                      └────────────────┬───────────────┘
                                                              ▼
                                             ┌────────────────────────────────┐
                                             │   RAGAS Evaluator (LLM Judge)  │
                                             │   Faithfulness · Relevance     │
                                             │   Context Precision            │
                                             └────────────────────────────────┘
```

---

## 🛠️ Key Engineering Decisions

1. **NVIDIA Embeddings over Local Models**: Replaced `sentence-transformers` + `all-MiniLM-L6-v2` with NVIDIA's `nv-embedqa-e5-v5` via API. This drops RAM from ~800 MB to < 80 MB, making the app deployable on Render's free tier without OOM crashes. Embeddings use `input_type="passage"` for indexing and `"query"` for retrieval — matching the model's asymmetric training.

2. **Pinecone Serverless over ChromaDB**: ChromaDB stores data on the local disk, which is wiped on every Render restart. Pinecone Serverless (free tier) provides 2 GB of persistent, globally available vector storage with no credit card required. Data survives redeploys.

3. **Async Background Jobs with Polling**: Long-running operations (PDF ingestion with NVIDIA embedding calls, RAGAS evaluation with 3 concurrent LLM calls) are offloaded to FastAPI `BackgroundTasks`. The client receives a `job_id` immediately and polls `/upload/status/{job_id}` or `/evaluate/status/{job_id}` — completely avoiding Render's 30-second proxy timeout.

4. **Parallel Batch Embedding**: During ingestion, all document chunks are embedded in parallel batches of 50 (NVIDIA's hard limit), with a `asyncio.Semaphore(5)` to cap concurrent API calls and avoid rate-limit errors. This makes large documents significantly faster to ingest.

5. **Cosine Score Fallback**: `nv-embedqa-e5-v5` produces cosine scores in the 0.20–0.65 range for legal documents. A `MIN_SIMILARITY_SCORE=0.20` filter removes clear noise, but if ALL results fall below this threshold, the top-3 results are returned anyway — ensuring the LLM always has context to work with.

6. **Recursive Text Splitting**: Legal documents rely heavily on paragraph structure. The chunking strategy attempts to split on `\n\n`, then `\n`, then `. ` to avoid severing legal clauses mid-sentence. Chunk size is 500 characters with 50-character overlap.

7. **LLM-as-a-Judge (RAGAS)**: Evaluating RAG systems is notoriously difficult. By implementing a RAGAS-style evaluation module, the system quantitatively measures its own hallucinations and retrieval accuracy. The harmonic mean penalizes the overall score heavily if any single metric drops.

---

## 🚀 Quick Start (Local Development)

### 1. Prerequisites
- Python 3.10+
- An **NVIDIA Inference API key** — sign up at [build.nvidia.com](https://build.nvidia.com) (free credits included)
- A **Pinecone API key** — create a free account at [app.pinecone.io](https://app.pinecone.io) (no credit card required)

### 2. Environment Setup
Clone the repository and set up your backend environment:

```bash
cd "legal llm/backend"
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create your environment file:
```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:
```env
# NVIDIA Inference API (embeddings + Gemma 4 LLM)
NVIDIA_API_KEY=nvapi-<your-key>

# Pinecone (persistent vector database)
PINECONE_API_KEY=<your-pinecone-key>
PINECONE_INDEX=legal-docs
```

> **No model download required.** Embeddings are computed via the NVIDIA API — there is no local model (~90 MB) to download.

### 3. Start the Server
```bash
python main.py
```
The FastAPI server will start on `http://localhost:8000` and automatically serve the frontend UI.

---

## 💻 Usage Guide

1. **Access the UI**: Navigate to `http://localhost:8000` in your browser.
2. **Upload Documents**: Drag and drop your legal PDFs or DOCX files into the sidebar. The system will extract text, chunk it, embed via NVIDIA API, and upsert into Pinecone — all asynchronously with a live progress indicator.
3. **Query**: Ask domain-specific questions such as:
   - *"What are the intellectual property assignment clauses?"*
   - *"Is there a non-compete? If so, what is the geographic scope and duration?"*
   - *"Under what conditions can this contract be terminated?"*
4. **Evaluate (RAGAS)**: Switch to the **Evaluate** tab, enter a question, and let Gemma 4 objectively score the RAG pipeline's Faithfulness, Answer Relevance, and Context Precision.
5. **Debug Scores**: Use `GET /debug/query?q=<your+query>` to inspect raw Pinecone cosine scores before threshold filtering — useful for tuning `MIN_SIMILARITY_SCORE`.

---

## 🔌 API Reference

The backend exposes a clean RESTful API (documented interactively at `http://localhost:8000/docs`).

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | Returns service status and active Pinecone index name. |
| `POST` | `/upload` | Queues async ingestion of a PDF/DOCX. Returns `job_id` immediately. |
| `GET`  | `/upload/status/{job_id}` | Poll ingestion job: `queued` → `processing` → `done` / `error`. |
| `POST` | `/query` | Performs Pinecone vector search and generates an answer via Gemma 4. |
| `POST` | `/evaluate` | Queues RAGAS evaluation as a background task. Returns `job_id`. |
| `GET`  | `/evaluate/status/{job_id}` | Poll evaluation job: `queued` → `processing` → `done` / `error`. |
| `GET`  | `/documents` | Lists all documents stored in Pinecone with chunk counts. |
| `GET`  | `/debug/query` | Raw Pinecone query — returns all matches with real cosine scores, no filtering. |
| `DELETE` | `/documents/{doc_id}` | Deletes all vectors for a document from Pinecone. |

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NVIDIA_API_KEY` | *(required)* | NVIDIA Inference API key from [build.nvidia.com](https://build.nvidia.com) |
| `NVIDIA_INVOKE_URL` | `https://integrate.api.nvidia.com/v1/chat/completions` | NVIDIA chat completions endpoint |
| `GEMMA_MODEL` | `google/gemma-4-31b-it` | LLM model ID (e.g. `google/gemma-4-9b-it` for a lighter option) |
| `EMBED_MODEL` | `nvidia/nv-embedqa-e5-v5` | Embedding model ID (1024-dimensional vectors) |
| `PINECONE_API_KEY` | *(required)* | Pinecone API key from [app.pinecone.io](https://app.pinecone.io) |
| `PINECONE_INDEX` | `legal-docs` | Pinecone index name (lowercase, hyphens allowed, no underscores) |
| `CHUNK_SIZE` | `500` | Max characters per document chunk |
| `CHUNK_OVERLAP` | `50` | Overlap characters between adjacent chunks |
| `TOP_K_RESULTS` | `5` | Number of Pinecone matches to retrieve per query |
| `MIN_SIMILARITY_SCORE` | `0.20` | Cosine score floor; results below this are filtered (with top-3 fallback) |

---

## ⚖️ RAGAS Evaluation Deep Dive

The `/evaluate` endpoint runs three independent LLM-as-judge prompts **concurrently** via `asyncio.gather` against Gemma 4 (temperature `0.01` for deterministic, reproducible scores):

1. **Faithfulness** — *Checks for Hallucinations.* Does the final answer contain claims NOT present in the retrieved Pinecone chunks? Score 1.0 = fully grounded.
2. **Answer Relevance** — *Checks for Evasion.* Does the answer directly address the user's prompt without going off-topic? Score 1.0 = completely on-topic.
3. **Context Precision** — *Checks Retrieval Quality.* What fraction of the retrieved Pinecone chunks were actually useful in formulating the answer? Score 1.0 = all chunks relevant.

**Overall Score** = Harmonic mean of all three (penalizes any single weak dimension).

Each judge call includes exponential backoff retry logic (up to 3 attempts) to handle transient NVIDIA API timeouts.

---

## 🚢 Deployment

See [DEPLOYMENT.md](./DEPLOYMENT.md) for step-by-step instructions to deploy BarPal.ai on **Render's free tier** using the included `render.yaml` blueprint.

**TL;DR for Render:**
1. Push to GitHub
2. Connect repo in the Render dashboard → New Blueprint
3. Set `NVIDIA_API_KEY` and `PINECONE_API_KEY` as environment variables
4. Deploy — app will be live at `https://barpal-ai.onrender.com`

---

*Disclaimer: BarPal.ai is designed as a technical demonstration of advanced RAG concepts and is not a substitute for professional legal counsel. Always consult a qualified attorney for legal decisions.*
