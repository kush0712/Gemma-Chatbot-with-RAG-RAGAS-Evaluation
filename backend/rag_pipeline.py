"""
rag_pipeline.py
Handles document ingestion (PDF / DOCX) and semantic retrieval using
NVIDIA embeddings + Pinecone — industry-standard vector database for RAG.

Pinecone Serverless free tier (https://app.pinecone.io):
  - 2 GB storage, no expiration, no credit card required.
  - Data persists across ALL Render restarts and redeploys.
"""

import os
import time
import asyncio
import hashlib
import logging
from pathlib import Path
from typing import Optional

import pdfplumber
import httpx
from docx import Document as DocxDocument
from dotenv import load_dotenv

from pinecone import Pinecone, ServerlessSpec

load_dotenv()

logger = logging.getLogger(__name__)

NVIDIA_API_KEY   = os.getenv("NVIDIA_API_KEY", "")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
# Index name must be lowercase and use hyphens (no underscores)
PINECONE_INDEX   = os.getenv("PINECONE_INDEX", "legal-docs")

CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", 50))
TOP_K          = int(os.getenv("TOP_K_RESULTS", 5))

# Similarity scoring — nv-embedqa-e5-v5 produces cosine scores in 0.20–0.65
# for legal documents. A floor of 0.20 removes clear noise while keeping all
# real matches. If ALL results fall below this floor, the retrieval falls back
# to the top-3 Pinecone matches so the user always gets an answer.
MIN_SIMILARITY_SCORE = float(os.getenv("MIN_SIMILARITY_SCORE", 0.20))

EMBED_MODEL = os.getenv("EMBED_MODEL", "nvidia/nv-embedqa-e5-v5")
# nv-embedqa-e5-v5 produces 1024-dimensional vectors
VECTOR_SIZE = 1024


# ── NVIDIA Embeddings ─────────────────────────────────────────────────────────

def _get_embeddings(texts: list[str], input_type: str = "passage") -> list[list[float]]:
    """
    Call the NVIDIA Embeddings API (synchronous — used by retrieve/retrieve_raw).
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


async def _get_embeddings_async(
    texts: list[str],
    input_type: str = "passage",
    client: httpx.AsyncClient = None,
) -> list[list[float]]:
    """
    Async version of _get_embeddings — used during ingestion so multiple
    embedding batches can be awaited concurrently.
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

    _own_client = client is None
    if _own_client:
        client = httpx.AsyncClient(timeout=60.0)

    try:
        response = await client.post(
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
    finally:
        if _own_client:
            await client.aclose()

    return [item["embedding"] for item in sorted(res_data["data"], key=lambda x: x["index"])]


async def _embed_all_batches_parallel(
    all_chunks: list[str],
    input_type: str = "passage",
    batch_size: int = 50,
    max_concurrent: int = 5,
) -> list[list[float]]:
    """
    Embed all chunks in parallel batches.
    max_concurrent caps simultaneous NVIDIA API calls to avoid rate-limit errors.
    Returns a flat list of embeddings in the same order as all_chunks.
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    batches = [
        all_chunks[i : i + batch_size]
        for i in range(0, len(all_chunks), batch_size)
    ]

    async with httpx.AsyncClient(timeout=60.0) as client:

        async def _embed_batch(batch: list[str]) -> list[list[float]]:
            async with semaphore:
                return await _get_embeddings_async(batch, input_type=input_type, client=client)

        results = await asyncio.gather(*[_embed_batch(b) for b in batches])

    # Flatten results (each result is a list of vectors for one batch)
    flat: list[list[float]] = []
    for vectors in results:
        flat.extend(vectors)
    return flat


# ── Pinecone client (singleton) ───────────────────────────────────────────────

_pc: Optional[Pinecone] = None
_index = None


def _get_index():
    global _pc, _index
    if _index is None:
        if not PINECONE_API_KEY:
            raise RuntimeError(
                "PINECONE_API_KEY is not set. "
                "Create a free account at https://app.pinecone.io and add "
                "PINECONE_API_KEY to your Render environment variables."
            )
        _pc = Pinecone(api_key=PINECONE_API_KEY)

        # Create index if it doesn't exist yet
        existing_names = [idx["name"] for idx in _pc.list_indexes()]
        if PINECONE_INDEX not in existing_names:
            _pc.create_index(
                name=PINECONE_INDEX,
                dimension=VECTOR_SIZE,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            logger.info("Created Pinecone index '%s'", PINECONE_INDEX)
        else:
            logger.info("Connected to existing Pinecone index '%s'", PINECONE_INDEX)

        _index = _pc.Index(PINECONE_INDEX)
    return _index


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

async def ingest_document(file_path: str, filename: str) -> dict:
    """
    Extract → chunk → embed (parallel) → upsert → Pinecone consistency wait.
    All blocking Pinecone I/O runs in a thread-pool executor so the FastAPI
    event loop stays free for other requests during ingestion.

    Vector ID format: "{doc_id}_p{page}_c{chunk_idx}"
    This deterministic format lets us list/delete by prefix without a separate store.
    """
    loop = asyncio.get_event_loop()

    # _get_index() does network I/O on first call — run in executor
    index = await loop.run_in_executor(None, _get_index)
    doc_id = hashlib.md5(filename.encode()).hexdigest()

    # Delete previous version (blocking Pinecone call → executor)
    await loop.run_in_executor(None, _delete_by_prefix, index, doc_id)
    logger.info("Deleted existing chunks for '%s' (if any)", filename)

    # CPU-bound PDF/DOCX parsing — run in executor to free event loop
    pages = await loop.run_in_executor(None, _extract_text, file_path)
    if not pages:
        raise ValueError("No extractable text found in document.")

    all_chunks   = []
    all_ids      = []
    all_metadata = []

    for page_data in pages:
        raw_chunks = _chunk_text(page_data["text"])
        for j, chunk in enumerate(raw_chunks):
            chunk_id = f"{doc_id}_p{page_data['page']}_c{j}"
            all_ids.append(chunk_id)
            all_chunks.append(chunk)
            all_metadata.append({
                "doc_id":    doc_id,
                "filename":  filename,
                "page":      page_data["page"],
                "chunk_idx": j,
                "text":      chunk,
            })

    # ── Parallel embedding ────────────────────────────────────────────────────
    # NVIDIA allows max 50 texts per embed call; Pinecone upsert accepts up to 100.
    EMBED_BATCH  = 50   # NVIDIA hard limit
    UPSERT_BATCH = 100  # Pinecone recommended batch
    total_upserted = 0

    logger.info("Embedding %d chunks in parallel batches of %d …", len(all_chunks), EMBED_BATCH)
    all_vectors = await _embed_all_batches_parallel(
        all_chunks, input_type="passage", batch_size=EMBED_BATCH, max_concurrent=5
    )

    # ── Upsert into Pinecone (blocking → executor) ────────────────────────────
    records_all = [
        {"id": vid, "values": vec, "metadata": meta}
        for vid, vec, meta in zip(all_ids, all_vectors, all_metadata)
    ]
    for i in range(0, len(records_all), UPSERT_BATCH):
        batch = records_all[i : i + UPSERT_BATCH]
        await loop.run_in_executor(None, lambda b=batch: index.upsert(vectors=b))
        total_upserted += len(batch)
        logger.info("Upserted %d / %d vectors", total_upserted, len(records_all))

    # ── Wait for Pinecone eventual consistency (fully async) ──────────────────
    await _wait_for_pinecone_ready(index, doc_id, total_upserted)

    logger.info("Ingested '%s': %d pages, %d chunks", filename, len(pages), total_upserted)
    return {
        "doc_id":   doc_id,
        "filename": filename,
        "pages":    len(pages),
        "chunks":   total_upserted,
    }


async def _wait_for_pinecone_ready(index, doc_id: str, expected_chunks: int, timeout: int = 30):
    """
    Async poll — non-blocking, runs in the event loop.
    Uses asyncio.sleep (non-blocking) and run_in_executor for the Pinecone fetch.
    Returns once the first-chunk probe vector is visible, or after `timeout` seconds.
    """
    probe_id = f"{doc_id}_p1_c0"
    deadline = time.monotonic() + timeout
    loop = asyncio.get_event_loop()

    await asyncio.sleep(1)  # Non-blocking initial wait

    while time.monotonic() < deadline:
        try:
            result = await loop.run_in_executor(
                None, lambda: index.fetch(ids=[probe_id])
            )
            if probe_id in result.vectors:
                logger.info(
                    "Pinecone ready: probe '%s' visible (doc '%s', %d chunks upserted)",
                    probe_id, doc_id, expected_chunks,
                )
                return
        except Exception as exc:
            logger.warning("Pinecone readiness probe error (will retry): %s", exc)
        await asyncio.sleep(1)  # Non-blocking poll interval

    logger.warning(
        "Pinecone consistency wait timed out after %ds for doc '%s' — "
        "queries may return stale results. Re-upload if needed.",
        timeout, doc_id,
    )


def _delete_by_prefix(index, doc_id: str) -> int:
    """
    Delete all vectors belonging to a document using Pinecone's list-by-prefix.
    Works on Pinecone Serverless (free tier). Returns number of deleted vectors.
    """
    all_ids = []
    try:
        for id_batch in index.list(prefix=f"{doc_id}_"):
            all_ids.extend(id_batch)
    except Exception:
        # list() may raise if index is empty — that's fine
        pass

    if not all_ids:
        return 0

    # Pinecone delete accepts up to 1000 IDs per call
    DELETE_BATCH = 1000
    for i in range(0, len(all_ids), DELETE_BATCH):
        index.delete(ids=all_ids[i : i + DELETE_BATCH])

    return len(all_ids)


# ── Retrieval ─────────────────────────────────────────────────────────────────

def _run_pinecone_query(query: str, doc_filter: Optional[str], top_k: int) -> list[dict]:
    """Raw Pinecone query — returns ALL matches with scores, no filtering."""
    index = _get_index()
    query_vector = _get_embeddings([query], input_type="query")[0]

    pinecone_filter = None
    if doc_filter:
        pinecone_filter = {"filename": {"$eq": doc_filter}}

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
        filter=pinecone_filter,
    )

    chunks = []
    for hit in results.matches:
        meta  = hit.metadata or {}
        score = round(hit.score, 4)
        chunks.append({
            "text":   meta.get("text", ""),
            "source": meta.get("filename", "unknown"),
            "page":   meta.get("page", 0),
            "score":  score,
        })
    return chunks


def retrieve(query: str, doc_filter: Optional[str] = None, top_k: int = TOP_K) -> list[dict]:
    """
    Semantic similarity search against Pinecone.
    doc_filter: optional filename to restrict search to one document.
    Returns list of {text, source, page, score}.

    Fallback guarantee: if the score threshold filters out ALL Pinecone matches
    (e.g. an edge-case query), return the top-3 results anyway so the LLM always
    has context to work with. This permanently eliminates spurious 'no content'
    errors caused by a too-strict threshold.
    """
    raw_chunks = _run_pinecone_query(query, doc_filter, top_k)

    if not raw_chunks:
        # Pinecone returned nothing — index is genuinely empty or filter too narrow
        logger.warning(
            "Pinecone returned ZERO matches for query: %r (doc_filter=%r). "
            "Make sure a document has been uploaded.",
            query[:80], doc_filter,
        )
        return []

    score_summary = ", ".join(
        f"{c['source']}[p{c['page']}]={c['score']}" for c in raw_chunks
    )
    logger.info("RAW Pinecone scores (threshold=%.2f): %s", MIN_SIMILARITY_SCORE, score_summary)

    # Primary filter — remove clear noise
    chunks = [c for c in raw_chunks if c["score"] >= MIN_SIMILARITY_SCORE]

    # ── Fallback: never return empty when Pinecone has results ───────────────
    # If every result scored below the threshold, return the top-3 anyway.
    # The LLM is a better judge of relevance than a hard cosine-score cutoff.
    if not chunks:
        fallback_n = min(3, len(raw_chunks))
        logger.warning(
            "All %d Pinecone results scored below threshold %.2f — "
            "falling back to top-%d (scores: %s). "
            "Lower MIN_SIMILARITY_SCORE in .env if this happens often.",
            len(raw_chunks), MIN_SIMILARITY_SCORE, fallback_n,
            ", ".join(f"{c['score']:.3f}" for c in raw_chunks[:fallback_n]),
        )
        chunks = raw_chunks[:fallback_n]

    logger.info(
        "retrieve(): returning %d chunks (threshold=%.2f, fallback=%s)",
        len(chunks), MIN_SIMILARITY_SCORE, len(chunks) < len(raw_chunks) and all(
            c["score"] < MIN_SIMILARITY_SCORE for c in chunks
        ),
    )
    return chunks


def retrieve_raw(query: str, doc_filter: Optional[str] = None, top_k: int = 10) -> list[dict]:
    """Return ALL Pinecone matches with no score filtering — for diagnostics."""
    return _run_pinecone_query(query, doc_filter, top_k)


# ── Document management ───────────────────────────────────────────────────────

def list_documents() -> list[dict]:
    """Return unique documents stored in the vector DB."""
    index = _get_index()

    seen: dict = {}
    try:
        for id_batch in index.list():
            for vid in id_batch:
                # ID format: "{doc_id}_p{page}_c{chunk_idx}"
                # Extract doc_id as everything before the first "_p"
                separator = "_p"
                if separator in vid:
                    doc_id = vid[: vid.index(separator)]
                else:
                    doc_id = vid

                if doc_id not in seen:
                    # Fetch one vector from this doc to get its filename
                    fetch_result = index.fetch(ids=[vid])
                    vec_data = fetch_result.vectors.get(vid)
                    filename = (
                        vec_data.metadata.get("filename", "unknown")
                        if vec_data and vec_data.metadata
                        else "unknown"
                    )
                    seen[doc_id] = {
                        "doc_id":      doc_id,
                        "filename":    filename,
                        "chunk_count": 0,
                    }
                seen[doc_id]["chunk_count"] += 1
    except Exception:
        # index.list() raises if the index is empty — return empty list
        pass

    return list(seen.values())


def delete_document(doc_id: str) -> int:
    """Remove all chunks for a document. Returns number of chunks deleted."""
    index = _get_index()
    return _delete_by_prefix(index, doc_id)
