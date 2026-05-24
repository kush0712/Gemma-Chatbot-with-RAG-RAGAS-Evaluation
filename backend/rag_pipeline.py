"""
rag_pipeline.py
Handles document ingestion (PDF / DOCX) and semantic retrieval using
NVIDIA embeddings + Qdrant Cloud vector database.

Qdrant Cloud (https://cloud.qdrant.io) provides a FREE 1GB cluster that
persists across Render restarts/redeploys — no disk needed, no paid tier.
"""

import os
import re
import uuid
import hashlib
import logging
from pathlib import Path
from typing import Optional

import pdfplumber
import httpx
from docx import Document as DocxDocument
from dotenv import load_dotenv

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    FilterSelector,
)

load_dotenv()

logger = logging.getLogger(__name__)

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")

# Qdrant Cloud credentials — set these in your Render dashboard environment vars.
# Create a free cluster at https://cloud.qdrant.io (no credit card required).
QDRANT_URL     = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", 50))
TOP_K          = int(os.getenv("TOP_K_RESULTS", 5))

# Similarity scoring configurations
MIN_SIMILARITY_SCORE      = float(os.getenv("MIN_SIMILARITY_SCORE", 0.60))
RELATIVE_THRESHOLD_FACTOR = float(os.getenv("RELATIVE_THRESHOLD_FACTOR", 0.88))

COLLECTION_NAME = "legal_docs"
EMBED_MODEL     = os.getenv("EMBED_MODEL", "nvidia/nv-embedqa-e5-v5")
# nv-embedqa-e5-v5 produces 1024-dimensional vectors
VECTOR_SIZE     = 1024


# ── NVIDIA Embeddings ─────────────────────────────────────────────────────────

def _get_embeddings(texts: list[str], input_type: str = "passage") -> list[list[float]]:
    """
    Call the NVIDIA Embeddings API.
    input_type='passage' for indexing documents, 'query' for search queries.
    Hard-clamps each text to 500 chars to stay within the 512-token model limit.
    """
    if not NVIDIA_API_KEY:
        raise ValueError(
            "NVIDIA_API_KEY is not set. "
            "Please add it to your Render environment variables."
        )

    MAX_CHARS = 500
    safe_texts = [t[:MAX_CHARS] for t in texts]

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": EMBED_MODEL,
        "input": safe_texts,
        "input_type": input_type,
        "encoding_format": "float",
    }

    with httpx.Client(timeout=60.0) as client:
        response = client.post(
            "https://integrate.api.nvidia.com/v1/embeddings",
            headers=headers,
            json=payload,
        )
        if not response.is_success:
            try:
                err_detail = response.json()
            except Exception:
                err_detail = response.text
            raise RuntimeError(
                f"NVIDIA Embeddings API error {response.status_code}: {err_detail}"
            )
        res_data = response.json()

    return [item["embedding"] for item in sorted(res_data["data"], key=lambda x: x["index"])]


# ── Qdrant client (singleton) ─────────────────────────────────────────────────

_qdrant_client: Optional[QdrantClient] = None


def _get_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        if not QDRANT_URL:
            raise RuntimeError(
                "QDRANT_URL is not set. "
                "Create a free cluster at https://cloud.qdrant.io and add "
                "QDRANT_URL and QDRANT_API_KEY to your Render environment variables."
            )
        _qdrant_client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY or None,
        )
        # Create the collection if it doesn't already exist
        existing_names = {c.name for c in _qdrant_client.get_collections().collections}
        if COLLECTION_NAME not in existing_names:
            _qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection '%s'", COLLECTION_NAME)
        else:
            logger.info("Connected to existing Qdrant collection '%s'", COLLECTION_NAME)
    return _qdrant_client


def _str_to_uuid(s: str) -> str:
    """Convert any string to a deterministic UUID v5 (Qdrant requires UUID or int point IDs)."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, s))


# ── Text extraction ───────────────────────────────────────────────────────────

def _extract_pdf(file_path: str) -> list[dict]:
    """Returns list of {page: int, text: str}."""
    pages = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"page": i, "text": text})
    return pages


def _extract_docx(file_path: str) -> list[dict]:
    """Returns list of {page: int, text: str} (DOCX has no native pages)."""
    doc = DocxDocument(file_path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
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
                overlap_text = current[-overlap:] if overlap and current else ""
                current = overlap_text + (sep if overlap_text else "") + part
        if current.strip():
            chunks.append(current.strip())

    _split(text, 0)
    return chunks


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_document(file_path: str, filename: str) -> dict:
    """
    Extract → chunk → embed → store in Qdrant Cloud.
    Returns stats dict: {doc_id, filename, pages, chunks}.
    """
    client = _get_client()

    # Stable doc_id from filename
    doc_id = hashlib.md5(filename.encode()).hexdigest()

    # Delete any previous version of this file
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            )
        ),
    )
    logger.info("Deleted existing chunks for '%s' (if any)", filename)

    pages = _extract_text(file_path)
    if not pages:
        raise ValueError("No extractable text found in document.")

    all_chunks   = []
    all_uuids    = []
    all_payloads = []

    for page_data in pages:
        raw_chunks = _chunk_text(page_data["text"])
        for j, chunk in enumerate(raw_chunks):
            chunk_key = f"{doc_id}_p{page_data['page']}_c{j}"
            all_uuids.append(_str_to_uuid(chunk_key))
            all_chunks.append(chunk)
            all_payloads.append({
                "doc_id":    doc_id,
                "filename":  filename,
                "page":      page_data["page"],
                "chunk_idx": j,
                # Text is stored in the payload so retrieval works without a separate store
                "text":      chunk,
            })

    # Batch embed + upsert — NVIDIA allows max 50 texts per embedding request
    BATCH = 50
    total_upserted = 0
    for i in range(0, len(all_chunks), BATCH):
        batch_texts    = all_chunks[i : i + BATCH]
        batch_ids      = all_uuids[i : i + BATCH]
        batch_payloads = all_payloads[i : i + BATCH]

        vectors = _get_embeddings(batch_texts, input_type="passage")
        points  = [
            PointStruct(id=pid, vector=vec, payload=pl)
            for pid, vec, pl in zip(batch_ids, vectors, batch_payloads)
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        total_upserted += len(points)

    logger.info("Ingested '%s': %d pages, %d chunks", filename, len(pages), total_upserted)
    return {
        "doc_id":   doc_id,
        "filename": filename,
        "pages":    len(pages),
        "chunks":   total_upserted,
    }


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(query: str, doc_filter: Optional[str] = None, top_k: int = TOP_K) -> list[dict]:
    """
    Semantic similarity search against Qdrant Cloud.
    doc_filter: optional filename to restrict search to one document.
    Returns list of {text, source, page, score}.
    """
    client = _get_client()

    # Embed the query with input_type="query" (required by nv-embedqa-e5-v5)
    query_vector = _get_embeddings([query], input_type="query")[0]

    search_filter = None
    if doc_filter:
        search_filter = Filter(
            must=[FieldCondition(key="filename", match=MatchValue(value=doc_filter))]
        )

    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        query_filter=search_filter,
        limit=top_k,
        with_payload=True,
    )

    chunks = []
    for hit in results:
        # Qdrant cosine similarity score: 0.0–1.0 (1.0 = identical)
        score   = round(hit.score, 4)
        payload = hit.payload or {}
        chunks.append({
            "text":   payload.get("text", ""),
            "source": payload.get("filename", "unknown"),
            "page":   payload.get("page", 0),
            "score":  score,
        })

    # 1. Absolute safety floor
    chunks = [c for c in chunks if c["score"] >= MIN_SIMILARITY_SCORE]

    # 2. Relative dynamic thresholding
    if chunks:
        chunks = sorted(chunks, key=lambda x: x["score"], reverse=True)
        top_score      = chunks[0]["score"]
        relative_cutoff = top_score * RELATIVE_THRESHOLD_FACTOR
        chunks = [c for c in chunks if c["score"] >= relative_cutoff]

    return chunks


# ── Document management ───────────────────────────────────────────────────────

def list_documents() -> list[dict]:
    """Return unique documents stored in the vector DB."""
    client = _get_client()

    # Scroll through all stored points to aggregate document metadata
    all_points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        with_payload=True,
        limit=10_000,
    )

    seen: dict = {}
    for point in all_points:
        payload  = point.payload or {}
        doc_id   = payload.get("doc_id")
        filename = payload.get("filename", "unknown")
        if doc_id not in seen:
            seen[doc_id] = {"doc_id": doc_id, "filename": filename, "chunk_count": 0}
        seen[doc_id]["chunk_count"] += 1

    return list(seen.values())


def delete_document(doc_id: str) -> int:
    """Remove all chunks for a document. Returns number of chunks deleted."""
    client = _get_client()

    # Count matching chunks first so we can return the deleted count
    count_before = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=Filter(
            must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
        ),
    ).count

    if count_before == 0:
        return 0

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            )
        ),
    )
    return count_before
