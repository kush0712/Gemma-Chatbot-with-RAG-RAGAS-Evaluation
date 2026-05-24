"""
rag_pipeline.py
Handles document ingestion (PDF / DOCX) and semantic retrieval using
sentence-transformers + ChromaDB — all running 100% locally.
"""

import os
import re
import hashlib
import logging
from pathlib import Path
from typing import Optional

import pdfplumber
import chromadb
import httpx
from chromadb import EmbeddingFunction, Documents, Embeddings
from chromadb.config import Settings as ChromaSettings
from docx import Document as DocxDocument
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")

# On Render, the local filesystem is ephemeral — everything in the repo directory
# is wiped on every deploy/restart. Use a Render Persistent Disk mounted at
# /opt/render/project/src/chroma_data, which survives restarts. The CHROMA_DB_PATH
# env var in render.yaml should be set to that path.
# Locally, default to ./chroma_db as before.
_IS_RENDER = os.getenv("RENDER", "").lower() in ("true", "1", "yes")
_DEFAULT_CHROMA_PATH = (
    "/opt/render/project/src/chroma_data" if _IS_RENDER else "./chroma_db"
)
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", _DEFAULT_CHROMA_PATH)

# NVIDIA nv-embedqa-e5-v5 hard limit: 512 tokens per chunk.
# Legal text has a high token density (~1.1 characters per token in standard formatting),
# meaning 512 tokens corresponds to roughly 560 characters.
# We set CHUNK_SIZE to 500 and clamp input at 500 to ensure we NEVER exceed the limit.
CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", 50))
TOP_K          = int(os.getenv("TOP_K_RESULTS", 5))

# Similarity scoring configurations
MIN_SIMILARITY_SCORE      = float(os.getenv("MIN_SIMILARITY_SCORE", 0.60))
RELATIVE_THRESHOLD_FACTOR = float(os.getenv("RELATIVE_THRESHOLD_FACTOR", 0.88))

COLLECTION_NAME = "legal_docs"
EMBED_MODEL     = os.getenv("EMBED_MODEL", "nvidia/nv-embedqa-e5-v5")

class NVIDIAEmbeddingFunction(EmbeddingFunction):
    def __init__(self, api_key: str, model_name: str = EMBED_MODEL):
        self.api_key = api_key
        self.model_name = model_name
        self.api_url = "https://integrate.api.nvidia.com/v1/embeddings"

    def __call__(self, input: Documents) -> Embeddings:
        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY is not set. Please add it to backend/.env")

        # NVIDIA nv-embedqa-e5-v5: hard limit of 512 tokens per text.
        # Clamp strictly at 500 characters to prevent 400 Bad Request errors.
        MAX_CHARS = 500
        safe_input = [t[:MAX_CHARS] if len(t) > MAX_CHARS else t for t in input]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model_name,
            "input": safe_input,
            "input_type": "passage",
            "encoding_format": "float"
        }

        with httpx.Client(timeout=60.0) as client:
            response = client.post(self.api_url, headers=headers, json=payload)
            if not response.is_success:
                # Expose the actual NVIDIA error body before ChromaDB can swallow it
                try:
                    err_detail = response.json()
                except Exception:
                    err_detail = response.text
                raise RuntimeError(
                    f"NVIDIA Embeddings API error {response.status_code}: {err_detail}"
                )
            res_data = response.json()

        sorted_data = sorted(res_data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in sorted_data]

# ── ChromaDB client (singleton) ──────────────────────────────────────────────

_chroma_client: Optional[chromadb.PersistentClient] = None
_collection    = None


def _get_collection():
    global _chroma_client, _collection
    if _collection is None:
        Path(CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)
        # Pass Settings directly — the ONLY guaranteed way to disable telemetry
        # in chromadb 0.6.x regardless of what env vars are set. This permanently
        # eliminates the "posthog capture() takes 1 positional argument but 3 were
        # given" error that appears in Render logs.
        _chroma_client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        logger.info("ChromaDB PersistentClient initialised at: %s", CHROMA_DB_PATH)
        embed_fn = NVIDIAEmbeddingFunction(api_key=NVIDIA_API_KEY, model_name=EMBED_MODEL)
        _collection = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


# ── Text extraction ───────────────────────────────────────────────────────────

def _extract_pdf(file_path: str) -> list[dict]:
    """Returns list of {page: int, text: str}."""
    pages = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append({"page": i, "text": text})
    return pages


def _extract_docx(file_path: str) -> list[dict]:
    """Returns list of {page: int, text: str} (DOCX has no native pages, we group paragraphs)."""
    doc = DocxDocument(file_path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    # Treat the whole DOCX as page 1
    return [{"page": 1, "text": full_text}] if full_text else []


def _extract_text(file_path: str) -> list[dict]:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(file_path)
    elif ext in (".docx", ".doc"):
        return _extract_docx(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ── Chunking ──────────────────────────────────────────────────────────────────

def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Recursive character splitter: tries to split on paragraph breaks, then
    sentences, then words, before doing a hard character split.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]
    chunks = []

    def _split(text: str, sep_idx: int):
        if len(text) <= chunk_size or sep_idx >= len(separators):
            if text.strip():
                chunks.append(text.strip())
            return
        sep = separators[sep_idx]
        parts = text.split(sep) if sep else list(text)
        current = ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                # Start fresh, but keep overlap
                overlap_text = current[-overlap:] if overlap and current else ""
                current = overlap_text + (sep if overlap_text else "") + part
        if current.strip():
            chunks.append(current.strip())

    _split(text, 0)
    return chunks


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_document(file_path: str, filename: str) -> dict:
    """
    Extract → chunk → embed → store in ChromaDB.
    Returns stats dict: {doc_id, filename, pages, chunks}.
    """
    collection = _get_collection()

    # Create a stable doc_id from the filename
    doc_id = hashlib.md5(filename.encode()).hexdigest()

    # Delete any previous version of this file
    existing = collection.get(where={"doc_id": doc_id})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        logger.info("Deleted %d existing chunks for %s", len(existing["ids"]), filename)

    pages = _extract_text(file_path)
    if not pages:
        raise ValueError("No extractable text found in document.")

    all_chunks   = []
    all_ids      = []
    all_metadatas = []

    for page_data in pages:
        raw_chunks = _chunk_text(page_data["text"])
        for j, chunk in enumerate(raw_chunks):
            chunk_id = f"{doc_id}_p{page_data['page']}_c{j}"
            all_chunks.append(chunk)
            all_ids.append(chunk_id)
            all_metadatas.append({
                "doc_id":   doc_id,
                "filename": filename,
                "page":     page_data["page"],
                "chunk_idx": j,
            })

    # Batch upsert — NVIDIA allows max 50 texts per embedding request
    BATCH = 50
    for i in range(0, len(all_chunks), BATCH):
        collection.upsert(
            ids=all_ids[i:i+BATCH],
            documents=all_chunks[i:i+BATCH],
            metadatas=all_metadatas[i:i+BATCH],
        )

    logger.info("Ingested '%s': %d pages, %d chunks", filename, len(pages), len(all_chunks))
    return {
        "doc_id":   doc_id,
        "filename": filename,
        "pages":    len(pages),
        "chunks":   len(all_chunks),
    }


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(query: str, doc_filter: Optional[str] = None, top_k: int = TOP_K) -> list[dict]:
    """
    Semantic similarity search.
    doc_filter: optional filename to restrict search to one document.
    Returns list of {text, source, page, score}.
    """
    collection = _get_collection()
    where_clause = {"filename": doc_filter} if doc_filter else None

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count() or 1),
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    docs_list   = results.get("documents", [[]])[0]
    metas_list  = results.get("metadatas",  [[]])[0]
    dists_list  = results.get("distances",  [[]])[0]

    for doc_text, meta, dist in zip(docs_list, metas_list, dists_list):
        # Cosine distance → similarity score (0–1)
        score = round(1 - dist, 4)
        chunks.append({
            "text":   doc_text,
            "source": meta.get("filename", "unknown"),
            "page":   meta.get("page", 0),
            "score":  score,
        })

    # 1. Apply absolute safety floor (discard completely irrelevant chunks)
    chunks = [c for c in chunks if c["score"] >= MIN_SIMILARITY_SCORE]

    # 2. Apply Relative Dynamic Thresholding
    if chunks:
        # ChromaDB query returns them sorted, but we explicitly sort to guarantee descending order
        chunks = sorted(chunks, key=lambda x: x["score"], reverse=True)
        top_score = chunks[0]["score"]
        
        # Keep other chunks only if they score within the configured ratio of the top-performing chunk
        relative_cutoff = top_score * RELATIVE_THRESHOLD_FACTOR
        chunks = [c for c in chunks if c["score"] >= relative_cutoff]

    return chunks


# ── Document management ───────────────────────────────────────────────────────

def list_documents() -> list[dict]:
    """Return unique documents stored in the vector DB."""
    collection = _get_collection()
    if collection.count() == 0:
        return []

    results = collection.get(include=["metadatas"])
    seen = {}
    for meta in results["metadatas"]:
        doc_id   = meta.get("doc_id")
        filename = meta.get("filename", "unknown")
        if doc_id not in seen:
            seen[doc_id] = {"doc_id": doc_id, "filename": filename, "chunk_count": 0}
        seen[doc_id]["chunk_count"] += 1
    return list(seen.values())


def delete_document(doc_id: str) -> int:
    """Remove all chunks for a document. Returns number of chunks deleted."""
    collection = _get_collection()
    existing = collection.get(where={"doc_id": doc_id})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        return len(existing["ids"])
    return 0
