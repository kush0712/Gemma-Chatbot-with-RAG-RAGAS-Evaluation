"""
main.py
FastAPI application — exposes REST endpoints consumed by the frontend.
"""

import os

import uuid
import logging
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag_pipeline import ingest_document, retrieve, retrieve_raw, list_documents, delete_document
from gemma_client import query_gemma
from evaluator import run_full_evaluation

# ── In-memory job store ───────────────────────────────────────────────────────
# Stores upload job status: {job_id: {"status": str, "result": dict|None, "error": str|None}}
_upload_jobs: dict = {}
# Stores evaluation job status: {job_id: {"status": str, "result": dict|None, "error": str|None}}
_eval_jobs: dict = {}

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("legal-llm")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="BarPal.ai — Legal Document Q&A",
    description="Gemma 4 + RAG for private legal document analysis",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
_FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if _FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR)), name="static")


# ── Request / Response models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    doc_filter: Optional[str] = None   # filename to restrict search to


class QueryResponse(BaseModel):
    answer:  str
    sources: list[dict]
    chunks_retrieved: int


class DeleteResponse(BaseModel):
    deleted_chunks: int
    message: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_frontend():
    index = _FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "BarPal.ai backend running. Frontend not found at expected path."}


@app.get("/health")
async def health():
    from rag_pipeline import PINECONE_INDEX
    return {
        "status": "ok",
        "service": "BarPal.ai Legal Document Q&A",
        "vector_db": "Pinecone",
        "pinecone_index": PINECONE_INDEX,
    }


async def _ingest_in_background(job_id: str, tmp_path: str, filename: str, ext: str):
    """
    Async background task — FastAPI awaits this natively in the event loop.
    ingest_document is fully async and runs all blocking I/O in thread executors,
    so this coroutine never blocks the event loop.
    """
    try:
        _upload_jobs[job_id]["status"] = "processing"
        stats = await ingest_document(tmp_path, filename)
        _upload_jobs[job_id] = {
            "status":   "done",
            "result":   {
                "success":  True,
                "filename": stats["filename"],
                "doc_id":   stats["doc_id"],
                "pages":    stats["pages"],
                "chunks":   stats["chunks"],
                "message":  f"Successfully indexed {stats['chunks']} chunks from {stats['pages']} pages.",
            },
            "error": None,
        }
        logger.info("Background ingestion complete for job %s (%s)", job_id, filename)
    except ValueError as e:
        _upload_jobs[job_id] = {"status": "error", "result": None, "error": str(e)}
    except Exception as e:
        logger.exception("Background ingestion error for job %s", job_id)
        _upload_jobs[job_id] = {"status": "error", "result": None, "error": f"Ingestion failed: {str(e)}"}
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/upload", summary="Upload a legal document (PDF or DOCX)")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    Accept a PDF / DOCX file, save it to a temp file, then run async ingestion
    as a background task (embedding + Pinecone upsert).
    Returns a job_id immediately so the client can poll /upload/status/{job_id}.
    This avoids Render's 30-second HTTP proxy timeout.
    """
    filename = file.filename or "document"
    ext = Path(filename).suffix.lower()
    if ext not in (".pdf", ".docx", ".doc"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Only PDF and DOCX are supported."
        )

    # Read file bytes and save to a temp file the background task can access
    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    job_id = str(uuid.uuid4())
    _upload_jobs[job_id] = {"status": "queued", "result": None, "error": None}

    # Schedule heavy work in a background thread (non-blocking for HTTP)
    background_tasks.add_task(_ingest_in_background, job_id, tmp_path, filename, ext)

    logger.info("Upload job %s queued for %s", job_id, filename)
    return {"job_id": job_id, "filename": filename, "status": "queued"}


@app.get("/upload/status/{job_id}", summary="Poll the status of an upload/ingestion job")
async def upload_status(job_id: str):
    """
    Returns the current status of a background ingestion job.
    Possible statuses: queued | processing | done | error
    """
    job = _upload_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "job_id": job_id,
        "status": job["status"],
        "result": job.get("result"),
        "error":  job.get("error"),
    }


@app.post("/query", response_model=QueryResponse, summary="Ask a question about your documents")
async def query_documents(req: QueryRequest):
    """
    Retrieve relevant context from stored documents and generate an answer via Gemma 4.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Step 1 — Retrieve
    try:
        chunks = retrieve(req.question, doc_filter=req.doc_filter)
    except Exception as e:
        logger.exception("Retrieval error")
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")

    if not chunks:
        return QueryResponse(
            answer="No relevant content found in your documents. Please upload relevant documents first or rephrase your question.",
            sources=[],
            chunks_retrieved=0,
        )

    # Step 2 — Generate
    try:
        answer = await query_gemma(req.question, chunks)
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e) + " Check backend/.env → NVIDIA_API_KEY")
    except Exception as e:
        logger.exception("Gemma API error")
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {str(e)}")

    # Deduplicate sources for the response
    seen_sources = set()
    sources = []
    for c in chunks:
        key = (c["source"], c["page"])
        if key not in seen_sources:
            seen_sources.add(key)
            sources.append({
                "filename": c["source"],
                "page":     c["page"],
                "score":    c["score"],
            })

    return QueryResponse(
        answer=answer,
        sources=sources,
        chunks_retrieved=len(chunks),
    )


async def _evaluate_in_background(job_id: str, question: str, doc_filter: Optional[str]):
    """Runs evaluation in the background to prevent HTTP request timeouts on Render."""
    try:
        _eval_jobs[job_id]["status"] = "processing"

        # Step 1 — Retrieve
        try:
            chunks = retrieve(question, doc_filter=doc_filter)
        except Exception as e:
            _eval_jobs[job_id] = {
                "status": "error",
                "result": None,
                "error": f"Retrieval failed: {str(e)}"
            }
            return

        if not chunks:
            _eval_jobs[job_id] = {
                "status": "error",
                "result": None,
                "error": "No relevant content found. Upload documents before evaluating."
            }
            return

        # Step 2 — Generate answer via Gemma 4
        try:
            answer = await query_gemma(question, chunks)
        except ValueError as e:
            _eval_jobs[job_id] = {
                "status": "error",
                "result": None,
                "error": str(e) + " Check backend/.env → NVIDIA_API_KEY"
            }
            return
        except Exception as e:
            _eval_jobs[job_id] = {
                "status": "error",
                "result": None,
                "error": f"LLM generation failed: {str(e)}"
            }
            return

        # Step 3 — Run all 3 RAGAS metrics sequentially (avoids NVIDIA rate limits)
        try:
            report = await run_full_evaluation(question, answer, chunks)
        except Exception as e:
            logger.exception("Evaluation error in background")
            _eval_jobs[job_id] = {
                "status": "error",
                "result": None,
                "error": f"Evaluation failed: {str(e)}"
            }
            return

        _eval_jobs[job_id] = {
            "status": "done",
            "result": report,
            "error": None
        }
        logger.info("Background evaluation complete for job %s", job_id)

    except Exception as e:
        logger.exception("Unexpected evaluation error for job %s", job_id)
        _eval_jobs[job_id] = {
            "status": "error",
            "result": None,
            "error": f"Unexpected evaluation error: {str(e)}"
        }


@app.post("/evaluate", summary="RAGAS evaluation — Faithfulness, Answer Relevance, Context Precision")
async def evaluate_rag(background_tasks: BackgroundTasks, req: QueryRequest):
    """
    Queue RAGAS evaluation as a background task to prevent proxy timeouts.
    Returns a job_id instantly so the client can poll the status.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    job_id = str(uuid.uuid4())
    _eval_jobs[job_id] = {"status": "queued", "result": None, "error": None}

    # Queue the background evaluation task
    background_tasks.add_task(_evaluate_in_background, job_id, req.question, req.doc_filter)

    logger.info("Evaluation job %s queued for question: %s", job_id, req.question[:50])
    return {"job_id": job_id, "status": "queued"}


@app.get("/evaluate/status/{job_id}", summary="Poll the status of an evaluation job")
async def evaluate_status(job_id: str):
    """
    Returns the current status of a background evaluation job.
    Possible statuses: queued | processing | done | error
    """
    job = _eval_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "job_id": job_id,
        "status": job["status"],
        "result": job.get("result"),
        "error":  job.get("error"),
    }


@app.get("/documents", summary="List all ingested documents")

async def get_documents():
    """Return a list of all documents stored in the vector database."""
    try:
        docs = list_documents()
    except Exception as e:
        logger.exception("Error listing documents")
        raise HTTPException(status_code=500, detail=str(e))
    return {"documents": docs, "total": len(docs)}


@app.get("/debug/query", summary="Raw Pinecone query — shows real scores with NO filtering")
async def debug_query(q: str, doc_filter: str = None):
    """
    Diagnostic endpoint: runs a real embedding + Pinecone query but returns
    ALL matches with their raw cosine similarity scores BEFORE any threshold
    filtering is applied.

    Use this to find out what scores your documents are actually producing
    so you can tune MIN_SIMILARITY_SCORE appropriately.

    Example: GET /debug/query?q=What+are+the+key+terms
    """
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Provide a query string with ?q=...")
    try:
        raw = retrieve_raw(q.strip(), doc_filter=doc_filter or None)
    except Exception as e:
        logger.exception("Debug query error")
        raise HTTPException(status_code=500, detail=str(e))

    current_threshold = float(os.getenv("MIN_SIMILARITY_SCORE", 0.20))
    would_pass = [c for c in raw if c["score"] >= current_threshold]

    return {
        "query": q.strip(),
        "doc_filter": doc_filter,
        "current_threshold": current_threshold,
        "total_raw_matches": len(raw),
        "matches_passing_threshold": len(would_pass),
        "raw_matches": [
            {
                "score": c["score"],
                "source": c["source"],
                "page": c["page"],
                "text_preview": c["text"][:120] + "…" if len(c["text"]) > 120 else c["text"],
                "passes_threshold": c["score"] >= current_threshold,
            }
            for c in sorted(raw, key=lambda x: x["score"], reverse=True)
        ],
    }


@app.delete("/documents/{doc_id}", response_model=DeleteResponse, summary="Delete a document")
async def remove_document(doc_id: str):
    """Remove all chunks for a document from the vector store."""
    try:
        deleted = delete_document(doc_id)
    except Exception as e:
        logger.exception("Error deleting document %s", doc_id)
        raise HTTPException(status_code=500, detail=str(e))

    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found.")

    return DeleteResponse(
        deleted_chunks=deleted,
        message=f"Deleted document and its {deleted} indexed chunks.",
    )


# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
