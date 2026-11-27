use crate::chunker::{build_parent_child_chunks, ChunkerConfig};
use crate::config::AppConfig;
use crate::db::{Database, DocumentSummary, NewChunkRecord, RetrievedChunk};
use crate::error::{AppError, AppResult};
use crate::evaluator::{run_full_evaluation, EvaluationReport};
use crate::extract::extract_document;
use crate::ollama::{
    ChatMessage, OllamaClient, OllamaHealth, LEGAL_ONLY_REFUSAL, LEGAL_SYSTEM_PROMPT,
};
use axum::extract::{Multipart, Path as AxumPath, Query, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::Json;
use futures::stream::Stream;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub config: AppConfig,
    pub db: Database,
    pub ollama: OllamaClient,
    pub upload_jobs: Arc<RwLock<HashMap<String, JobEntry>>>,
    pub eval_jobs: Arc<RwLock<HashMap<String, JobEntry>>>,
}

#[derive(Debug, Clone)]
pub struct JobEntry {
    pub status: String,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
    pub updated_at: Instant,
}

impl JobEntry {
    fn queued() -> Self {
        Self {
            status: "queued".into(),
            result: None,
            error: None,
            updated_at: Instant::now(),
        }
    }
}

async fn prune_old_jobs(map: &RwLock<HashMap<String, JobEntry>>) {
    let mut guard = map.write().await;
    let ttl = Duration::from_secs(3600);
    guard.retain(|_, v| v.updated_at.elapsed() < ttl);
}

#[derive(Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub service: String,
    pub mode: String,
    pub vector_db: String,
    pub document_count: usize,
    pub ollama: OllamaHealth,
}

pub async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let ollama = state.ollama.check_health().await;
    let doc_count = state.db.list_documents().map(|d| d.len()).unwrap_or(0);
    Json(HealthResponse {
        status: "ok".into(),
        service: "BarPal.ai Local Legal Assistant".into(),
        mode: "local".into(),
        vector_db: "SQLite (sqlite-vec + FTS5)".into(),
        document_count: doc_count,
        ollama,
    })
}

#[derive(Serialize)]
pub struct UploadQueuedResponse {
    pub job_id: String,
    pub filename: String,
    pub status: String,
}

#[derive(Serialize)]
pub struct JobStatusResponse {
    pub job_id: String,
    pub status: String,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
}

pub async fn upload_document(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> AppResult<Json<UploadQueuedResponse>> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename = String::from("document");

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("Invalid multipart payload: {e}")))?
    {
        if field.name() == Some("file") {
            if let Some(name) = field.file_name() {
                if !name.trim().is_empty() {
                    filename = name.to_string();
                }
            }
            let bytes = field
                .bytes()
                .await
                .map_err(|e| AppError::BadRequest(format!("Failed to read uploaded file: {e}")))?;
            if bytes.len() > state.config.max_upload_bytes {
                return Err(AppError::BadRequest(format!(
                    "File exceeds maximum allowed size of {} MB.",
                    state.config.max_upload_bytes / (1024 * 1024)
                )));
            }
            file_bytes = Some(bytes.to_vec());
            break;
        }
    }

    let bytes = file_bytes.ok_or_else(|| AppError::BadRequest("Missing 'file' field.".into()))?;
    let ext = Path::new(&filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_lowercase()))
        .unwrap_or_default();

    if ext == ".doc" {
        return Err(AppError::BadRequest(
            "Legacy .doc binary format is not supported. Please convert to .docx or .pdf.".into(),
        ));
    }
    if ext != ".pdf" && ext != ".docx" {
        return Err(AppError::BadRequest(format!(
            "Unsupported file type '{ext}'. Only PDF and DOCX are supported."
        )));
    }

    prune_old_jobs(&state.upload_jobs).await;
    let job_id = Uuid::new_v4().to_string();
    state
        .upload_jobs
        .write()
        .await
        .insert(job_id.clone(), JobEntry::queued());

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let filename_bg = filename.clone();

    tokio::spawn(async move {
        run_ingestion_job(state_bg, job_id_bg, filename_bg, ext, bytes).await;
    });

    Ok(Json(UploadQueuedResponse {
        job_id,
        filename,
        status: "queued".into(),
    }))
}

async fn run_ingestion_job(
    state: AppState,
    job_id: String,
    filename: String,
    ext: String,
    bytes: Vec<u8>,
) {
    {
        let mut jobs = state.upload_jobs.write().await;
        if let Some(entry) = jobs.get_mut(&job_id) {
            entry.status = "processing".into();
            entry.updated_at = Instant::now();
        }
    }

    let outcome = process_ingestion(&state, &filename, &ext, bytes).await;
    let mut jobs = state.upload_jobs.write().await;
    match outcome {
        Ok(val) => {
            jobs.insert(
                job_id,
                JobEntry {
                    status: "done".into(),
                    result: Some(val),
                    error: None,
                    updated_at: Instant::now(),
                },
            );
        }
        Err(err) => {
            jobs.insert(
                job_id,
                JobEntry {
                    status: "error".into(),
                    result: None,
                    error: Some(err.to_string()),
                    updated_at: Instant::now(),
                },
            );
        }
    }
}

async fn process_ingestion(
    state: &AppState,
    filename: &str,
    ext: &str,
    bytes: Vec<u8>,
) -> AppResult<serde_json::Value> {
    let file_size = bytes.len();
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let content_hash = hex::encode(hasher.finalize());

    if let Some(existing) = state.db.find_by_content_hash(&content_hash)? {
        return Ok(serde_json::json!({
            "success": true,
            "duplicate": true,
            "filename": existing.filename,
            "doc_id": existing.doc_id,
            "pages": existing.page_count,
            "chunks": existing.chunk_count,
            "ocr_pages": 0,
            "message": format!("Identical content already indexed as '{}' ({} chunks).", existing.filename, existing.chunk_count),
        }));
    }

    let ext_owned = ext.to_string();
    let extraction = tokio::task::spawn_blocking(move || extract_document(&bytes, &ext_owned))
        .await
        .map_err(|e| AppError::Internal(format!("Extraction worker failed: {e}")))??;

    // Gate 1: Reject non-legal documents before chunking or embedding
    let sample_text: String = extraction
        .pages
        .iter()
        .take(2)
        .map(|p| p.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    state.ollama.verify_legal_document(&sample_text).await?;

    let chunker_cfg = ChunkerConfig::default();
    let mut raw_records = Vec::new();
    let mut child_texts = Vec::new();

    for page in &extraction.pages {
        let pairs = build_parent_child_chunks(&page.text, &chunker_cfg);
        for pair in pairs {
            child_texts.push(pair.child_text.clone());
            raw_records.push((page.page, pair));
        }
    }

    if raw_records.is_empty() {
        return Err(AppError::BadRequest(
            "Document produced zero indexable text chunks.".into(),
        ));
    }

    let embeddings = state.ollama.embed_texts(&child_texts).await?;
    let records: Vec<NewChunkRecord> = raw_records
        .into_iter()
        .zip(embeddings)
        .map(|((page, pair), embedding)| NewChunkRecord {
            page,
            pair,
            embedding,
        })
        .collect();

    let doc_id = Uuid::new_v4().to_string();
    let page_count = extraction.pages.len();
    let summary = state.db.insert_document_with_chunks(
        &doc_id,
        filename,
        &content_hash,
        file_size,
        page_count,
        &records,
    )?;

    let ocr_note = if extraction.ocr_pages > 0 {
        format!(" ({} page(s) via OCR)", extraction.ocr_pages)
    } else {
        String::new()
    };

    Ok(serde_json::json!({
        "success": true,
        "duplicate": false,
        "filename": summary.filename,
        "doc_id": summary.doc_id,
        "pages": summary.page_count,
        "chunks": summary.chunk_count,
        "ocr_pages": extraction.ocr_pages,
        "message": format!("Indexed {} chunks from {} pages{ocr_note}.", summary.chunk_count, summary.page_count),
    }))
}

pub async fn upload_status(
    State(state): State<AppState>,
    AxumPath(job_id): AxumPath<String>,
) -> AppResult<Json<JobStatusResponse>> {
    let jobs = state.upload_jobs.read().await;
    let job = jobs
        .get(&job_id)
        .ok_or_else(|| AppError::NotFound("Job not found.".into()))?;
    Ok(Json(JobStatusResponse {
        job_id,
        status: job.status.clone(),
        result: job.result.clone(),
        error: job.error.clone(),
    }))
}

#[derive(Deserialize)]
pub struct QueryRequest {
    pub question: String,
    pub doc_filter: Option<String>,
    pub conversation_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceCitation {
    pub filename: String,
    pub page: usize,
    pub section_title: String,
    pub score: f64,
    pub snippet: String,
}

#[derive(Serialize)]
pub struct QueryResponse {
    pub answer: String,
    pub sources: Vec<SourceCitation>,
    pub chunks_retrieved: usize,
    pub conversation_id: String,
}

fn build_messages(
    history: &[ChatMessage],
    question: &str,
    chunks: &[RetrievedChunk],
) -> Vec<ChatMessage> {
    let context_block = chunks
        .iter()
        .map(|c| {
            let sec = if c.section_title.is_empty() {
                String::new()
            } else {
                format!(", Section: {}", c.section_title)
            };
            format!("[Source: {}, Page {}{}]\n{}", c.source, c.page, sec, c.text)
        })
        .collect::<Vec<_>>()
        .join("\n\n---\n\n");

    let mut msgs = vec![ChatMessage {
        role: "system".into(),
        content: LEGAL_SYSTEM_PROMPT.into(),
    }];

    for m in history
        .iter()
        .rev()
        .take(6)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
    {
        msgs.push(m.clone());
    }

    msgs.push(ChatMessage {
        role: "user".into(),
        content: format!(
            "Based ONLY on the following legal document excerpts, answer the question.\n\n=== DOCUMENT EXCERPTS ===\n{context_block}\n\n=== QUESTION ===\n{question}"
        ),
    });

    msgs
}

fn to_source_citations(chunks: &[RetrievedChunk]) -> Vec<SourceCitation> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for c in chunks {
        let key = (c.source.clone(), c.page, c.section_title.clone());
        if seen.insert(key) {
            out.push(SourceCitation {
                filename: c.source.clone(),
                page: c.page,
                section_title: c.section_title.clone(),
                score: c.score,
                snippet: c.text.clone(),
            });
        }
    }
    out
}

fn is_off_topic_retrieval(chunks: &[RetrievedChunk]) -> bool {
    const MIN_VEC_SCORE_WITHOUT_BM25: f64 = 0.30;
    !chunks.is_empty()
        && chunks.iter().all(|c| c.bm25_rank.is_none())
        && chunks
            .iter()
            .map(|c| c.vec_score.unwrap_or(0.0))
            .fold(0.0_f64, f64::max)
            < MIN_VEC_SCORE_WITHOUT_BM25
}

pub async fn query_documents(
    State(state): State<AppState>,
    Json(req): Json<QueryRequest>,
) -> AppResult<Json<QueryResponse>> {
    let question = req.question.trim();
    if question.is_empty() {
        return Err(AppError::BadRequest("Question cannot be empty.".into()));
    }

    let conv_id = req
        .conversation_id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| Uuid::new_v4().to_string());

    let history = state.db.get_conversation_history(&conv_id, 6)?;
    let search_query = state
        .ollama
        .contextualize_question(&history, question)
        .await;

    let query_vecs = state
        .ollama
        .embed_texts(std::slice::from_ref(&search_query))
        .await?;
    let chunks = state.db.hybrid_search(
        &query_vecs[0],
        &search_query,
        req.doc_filter.as_deref(),
        state.config.top_k,
    )?;

    if chunks.is_empty() {
        return Ok(Json(QueryResponse {
            answer: "No relevant content found in your documents. Please upload relevant documents first or rephrase your question.".into(),
            sources: Vec::new(),
            chunks_retrieved: 0,
            conversation_id: conv_id,
        }));
    }

    if is_off_topic_retrieval(&chunks) {
        return Ok(Json(QueryResponse {
            answer: LEGAL_ONLY_REFUSAL.into(),
            sources: Vec::new(),
            chunks_retrieved: 0,
            conversation_id: conv_id,
        }));
    }

    let msgs = build_messages(&history, question, &chunks);
    let answer = state.ollama.chat_complete(&msgs, 0.1, 2048).await?;
    let sources = to_source_citations(&chunks);
    let sources_json = serde_json::to_string(&sources).unwrap_or_else(|_| "[]".into());

    state.db.append_message(&conv_id, "user", question, "[]")?;
    state
        .db
        .append_message(&conv_id, "assistant", &answer, &sources_json)?;

    Ok(Json(QueryResponse {
        answer,
        sources,
        chunks_retrieved: chunks.len(),
        conversation_id: conv_id,
    }))
}

pub async fn query_stream(
    State(state): State<AppState>,
    Json(req): Json<QueryRequest>,
) -> AppResult<Sse<impl Stream<Item = Result<Event, Infallible>>>> {
    let question = req.question.trim().to_string();
    if question.is_empty() {
        return Err(AppError::BadRequest("Question cannot be empty.".into()));
    }

    let conv_id = req
        .conversation_id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| Uuid::new_v4().to_string());

    let history = state.db.get_conversation_history(&conv_id, 6)?;
    let search_query = state
        .ollama
        .contextualize_question(&history, &question)
        .await;

    let query_vecs = state
        .ollama
        .embed_texts(std::slice::from_ref(&search_query))
        .await?;
    let chunks = state.db.hybrid_search(
        &query_vecs[0],
        &search_query,
        req.doc_filter.as_deref(),
        state.config.top_k,
    )?;

    let stream = async_stream::stream! {
        if chunks.is_empty() || is_off_topic_retrieval(&chunks) {
            let empty_msg = if chunks.is_empty() {
                "No relevant content found in your documents. Please upload relevant documents first or rephrase your question."
            } else {
                LEGAL_ONLY_REFUSAL
            };
            let meta = serde_json::json!({
                "conversation_id": conv_id,
                "chunks_retrieved": 0,
                "sources": []
            });
            yield Ok(Event::default().event("sources").data(meta.to_string()));
            yield Ok(Event::default().event("token").data(serde_json::json!({"token": empty_msg}).to_string()));
            yield Ok(Event::default().event("done").data(serde_json::json!({"conversation_id": conv_id}).to_string()));
            return;
        }

        let sources = to_source_citations(&chunks);
        let meta = serde_json::json!({
            "conversation_id": conv_id,
            "chunks_retrieved": chunks.len(),
            "sources": sources,
        });
        yield Ok(Event::default().event("sources").data(meta.to_string()));

        let msgs = build_messages(&history, &question, &chunks);
        let mut llm_stream = state.ollama.chat_stream(msgs, 0.1, 2048);
        let mut full_answer = String::new();

        while let Some(item) = llm_stream.next().await {
            match item {
                Ok(token) => {
                    full_answer.push_str(&token);
                    yield Ok(Event::default().event("token").data(serde_json::json!({"token": token}).to_string()));
                }
                Err(err) => {
                    yield Ok(Event::default().event("error").data(serde_json::json!({"detail": err.to_string()}).to_string()));
                    return;
                }
            }
        }

        let final_answer = full_answer.trim().to_string();
        if !final_answer.is_empty() {
            let sources_json = serde_json::to_string(&sources).unwrap_or_else(|_| "[]".into());
            let _ = state.db.append_message(&conv_id, "user", &question, "[]");
            let _ = state.db.append_message(&conv_id, "assistant", &final_answer, &sources_json);
        }

        yield Ok(Event::default().event("done").data(serde_json::json!({"conversation_id": conv_id}).to_string()));
    };

    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
}

pub async fn clear_conversation(
    State(state): State<AppState>,
    AxumPath(conv_id): AxumPath<String>,
) -> AppResult<Json<serde_json::Value>> {
    state.db.clear_conversation(&conv_id)?;
    Ok(Json(serde_json::json!({ "cleared": true })))
}

#[derive(Deserialize)]
pub struct EvaluateRequest {
    pub question: String,
    pub doc_filter: Option<String>,
}

#[derive(Serialize)]
pub struct EvalQueuedResponse {
    pub job_id: String,
    pub status: String,
}

pub async fn evaluate_rag(
    State(state): State<AppState>,
    Json(req): Json<EvaluateRequest>,
) -> AppResult<Json<EvalQueuedResponse>> {
    let question = req.question.trim().to_string();
    if question.is_empty() {
        return Err(AppError::BadRequest("Question cannot be empty.".into()));
    }

    prune_old_jobs(&state.eval_jobs).await;
    let job_id = Uuid::new_v4().to_string();
    state
        .eval_jobs
        .write()
        .await
        .insert(job_id.clone(), JobEntry::queued());

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();

    tokio::spawn(async move {
        {
            let mut jobs = state_bg.eval_jobs.write().await;
            if let Some(entry) = jobs.get_mut(&job_id_bg) {
                entry.status = "processing".into();
                entry.updated_at = Instant::now();
            }
        }

        let res = run_eval_job(&state_bg, &question, req.doc_filter.as_deref()).await;
        let mut jobs = state_bg.eval_jobs.write().await;
        match res {
            Ok(report) => {
                let val = serde_json::to_value(report).unwrap_or_default();
                jobs.insert(
                    job_id_bg,
                    JobEntry {
                        status: "done".into(),
                        result: Some(val),
                        error: None,
                        updated_at: Instant::now(),
                    },
                );
            }
            Err(err) => {
                jobs.insert(
                    job_id_bg,
                    JobEntry {
                        status: "error".into(),
                        result: None,
                        error: Some(err.to_string()),
                        updated_at: Instant::now(),
                    },
                );
            }
        }
    });

    Ok(Json(EvalQueuedResponse {
        job_id,
        status: "queued".into(),
    }))
}

async fn run_eval_job(
    state: &AppState,
    question: &str,
    doc_filter: Option<&str>,
) -> AppResult<EvaluationReport> {
    let q_vecs = state.ollama.embed_texts(&[question.to_string()]).await?;
    let chunks = state
        .db
        .hybrid_search(&q_vecs[0], question, doc_filter, state.config.top_k)?;

    if chunks.is_empty() {
        return Err(AppError::BadRequest(
            "No relevant content found. Upload documents before evaluating.".into(),
        ));
    }
    if is_off_topic_retrieval(&chunks) {
        return Err(AppError::BadRequest(LEGAL_ONLY_REFUSAL.into()));
    }

    let msgs = build_messages(&[], question, &chunks);
    let answer = state.ollama.chat_complete(&msgs, 0.1, 2048).await?;
    run_full_evaluation(&state.ollama, question, &answer, &chunks).await
}

pub async fn evaluate_status(
    State(state): State<AppState>,
    AxumPath(job_id): AxumPath<String>,
) -> AppResult<Json<JobStatusResponse>> {
    let jobs = state.eval_jobs.read().await;
    let job = jobs
        .get(&job_id)
        .ok_or_else(|| AppError::NotFound("Job not found.".into()))?;
    Ok(Json(JobStatusResponse {
        job_id,
        status: job.status.clone(),
        result: job.result.clone(),
        error: job.error.clone(),
    }))
}

#[derive(Serialize)]
pub struct DocumentsResponse {
    pub documents: Vec<DocumentSummary>,
    pub total: usize,
}

pub async fn get_documents(State(state): State<AppState>) -> AppResult<Json<DocumentsResponse>> {
    let docs = state.db.list_documents()?;
    let total = docs.len();
    Ok(Json(DocumentsResponse {
        documents: docs,
        total,
    }))
}

#[derive(Serialize)]
pub struct DeleteResponse {
    pub deleted_chunks: usize,
    pub message: String,
}

pub async fn remove_document(
    State(state): State<AppState>,
    AxumPath(doc_id): AxumPath<String>,
) -> AppResult<Json<DeleteResponse>> {
    let deleted = state.db.delete_document(&doc_id)?;
    if deleted == 0 {
        return Err(AppError::NotFound("Document not found.".into()));
    }
    Ok(Json(DeleteResponse {
        deleted_chunks: deleted,
        message: format!("Deleted document and its {deleted} indexed chunks."),
    }))
}

#[derive(Deserialize)]
pub struct DebugQueryParams {
    pub q: String,
    pub doc_filter: Option<String>,
}

pub async fn debug_query(
    State(state): State<AppState>,
    Query(params): Query<DebugQueryParams>,
) -> AppResult<Json<serde_json::Value>> {
    let q = params.q.trim();
    if q.is_empty() {
        return Err(AppError::BadRequest(
            "Provide a query string with ?q=...".into(),
        ));
    }

    let q_vecs = state.ollama.embed_texts(&[q.to_string()]).await?;
    let hits = state
        .db
        .hybrid_search(&q_vecs[0], q, params.doc_filter.as_deref(), 10)?;

    let matches: Vec<serde_json::Value> = hits
        .iter()
        .map(|h| {
            let preview: String = h.child_text.chars().take(120).collect();
            serde_json::json!({
                "score": h.score,
                "vec_score": h.vec_score,
                "bm25_rank": h.bm25_rank,
                "source": h.source,
                "page": h.page,
                "section_title": h.section_title,
                "text_preview": preview,
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "query": q,
        "doc_filter": params.doc_filter,
        "total_matches": matches.len(),
        "matches": matches,
    })))
}
