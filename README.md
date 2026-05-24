# BarPal.ai — Enterprise-Grade Legal RAG System

BarPal.ai is a highly performant, privacy-first Retrieval-Augmented Generation (RAG) system designed to help startups and SMEs analyze legal documents (NDAs, contracts, bylaws). 

Moving beyond a basic AI wrapper, this project demonstrates technical rigor through a **fully local embedding and retrieval pipeline**, seamless integration with **Gemma 4 (31B)** via the NVIDIA Inference API, and a robust **LLM-as-judge evaluation framework** inspired by RAGAS.

---

## ✨ Core Capabilities

- **Privacy-First Retrieval**: Document embeddings (`all-MiniLM-L6-v2`) and vector storage (`ChromaDB`) run 100% locally. Only the top-K highly relevant text snippets are sent to the LLM.
- **Advanced Ingestion**: Parses PDFs (`pdfplumber`) and DOCX files (`python-docx`). Uses recursive character text splitting (800 char size, 100 char overlap) to preserve semantic clause boundaries.
- **Gemma 4 Powered Analysis**: Leverages Google's state-of-the-art `gemma-4-31b-it` model with "thinking mode" enabled for sophisticated legal reasoning, risk flagging, and contract summarization.
- **RAGAS Evaluation Framework**: Built-in concurrent evaluation pipeline measuring *Faithfulness*, *Answer Relevance*, and *Context Precision* using LLM-as-a-judge techniques.
- **Modern Architecture**: FastAPI backend coupled with a vanilla, zero-dependency HTML/JS/CSS frontend built to enterprise design standards. Server-Sent Events (SSE) provide real-time streaming of LLM responses.

---

## 🏗️ Technical Architecture

```text
┌─────────────────┐       REST / SSE        ┌────────────────────────────────┐
│                 │ ◄─────────────────────► │           FastAPI Backend      │
│  Vanilla JS UI  │                         │                                │
│ (app.js, CSS)   │  ┌───────────────┐      │ ┌────────────────────────────┐ │
│                 ├──► File Upload   ├──────┼─► PDF/DOCX Parsing           │ │
└─────────────────┘  └───────────────┘      │ │ Recursive Chunking         │ │
                                            │ └──────────────┬─────────────┘ │
                                            │                ▼               │
┌─────────────────┐       Retrieve          │ ┌────────────────────────────┐ │
│ ChromaDB (Local)│ ◄───────────────────────┼─┤ all-MiniLM-L6-v2 Embedding │ │
└───────┬─────────┘                         │ └────────────────────────────┘ │
        │ Top-K Chunks                      │                                │
        ▼                                   │ ┌────────────────────────────┐ │
┌─────────────────┐       System Prompt +   │ │ Gemma 4 (31B) API Client   │ │
│ NVIDIA API      │ ◄─────Context + Query───┼─┤ (SSE Stream Parsing)       │ │
└─────────────────┘                         │ └────────────────────────────┘ │
                                            └────────────────┬───────────────┘
                                                             ▼
                                            ┌────────────────────────────────┐
                                            │   RAGAS Evaluator (LLM Judge)  │
                                            │   (Faithfulness, Relevance,    │
                                            │    Context Precision)          │
                                            └────────────────────────────────┘
```

## 🛠️ Key Engineering Decisions

1. **Local Vector Store over Cloud**: Utilizing a local ChromaDB instance ensures that sensitive legal documents are never uploaded to a third-party vector database.
2. **Recursive Text Splitting**: Legal documents rely heavily on paragraph structure. The chunking strategy attempts to split on `\n\n`, then `\n`, then `. ` to avoid severing legal clauses mid-sentence.
3. **LLM-as-a-Judge (RAGAS)**: Evaluating RAG systems is notoriously difficult. By implementing a RAGAS-style evaluation module, the system quantitatively measures its own hallucinations and retrieval accuracy. The harmonic mean is used to heavily penalize the overall score if any single metric (e.g., Faithfulness) drops.
4. **SSE Streaming**: Ensures a highly responsive user experience by parsing Server-Sent Events and stripping out the `<think>` reasoning blocks natively before rendering the final text.

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10+
- An NVIDIA Inference API key (Sign up at [build.nvidia.com](https://build.nvidia.com))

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
Edit `.env` and add your NVIDIA API key:
```env
NVIDIA_API_KEY=nvapi-<your-api-key>
```
*(Note: The first run will automatically download the `all-MiniLM-L6-v2` embedding model (~90 MB) for local use).*

### 3. Start the Server
```bash
python main.py
```
The FastAPI server will start on `http://localhost:8000` and automatically serve the frontend UI. 

---

## 💻 Usage Guide

1. **Access the UI**: Navigate to `http://localhost:8000` in your browser.
2. **Upload Documents**: Drag and drop your legal PDFs or DOCX files into the sidebar. The system will extract, chunk, embed, and index them locally.
3. **Query**: Ask domain-specific questions such as:
   - *"What are the intellectual property assignment clauses?"*
   - *"Is there a non-compete? If so, what is the geographic scope and duration?"*
   - *"Under what conditions can this contract be terminated?"*
4. **Evaluate (RAGAS)**: Switch to the **Evaluate** tab, enter a question, and let Gemma 4 objectively score the RAG pipeline's Faithfulness, Answer Relevance, and Context Precision.

---

## 🔌 API Reference

The backend exposes a clean RESTful API (documented interactively at `http://localhost:8000/docs`).

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload` | Parses, chunks, embeds, and indexes a PDF/DOCX file. |
| `POST` | `/query` | Performs vector search and streams the LLM response via Gemma 4. |
| `POST` | `/evaluate` | Concurrently runs 3 LLM-as-judge evaluations on a query. |
| `GET`  | `/documents` | Lists all indexed documents in the local ChromaDB. |
| `DELETE`| `/documents/{id}` | Deletes a document and its vectors from the database. |

---

## ⚖️ RAGAS Evaluation Deep Dive

The `/evaluate` endpoint leverages `asyncio.gather` to concurrently run three prompts against Gemma 4 acting as an impartial judge with temperature `0.0`:

1. **Faithfulness**: *Checks for Hallucinations.* Does the final answer contain information NOT present in the retrieved chunks? 
2. **Answer Relevance**: *Checks for Evasion.* Does the answer directly address the user's prompt without going off-topic?
3. **Context Precision**: *Checks Retrieval Quality.* What fraction of the retrieved ChromaDB chunks were actually useful in formulating the answer?

---

*Disclaimer: BarPal.ai is designed as a technical demonstration of advanced RAG concepts and is not a substitute for professional legal counsel. Always consult a qualified attorney for legal decisions.*
