use crate::chunker::ChunkPair;
use crate::error::AppResult;
use crate::ollama::ChatMessage;
use chrono::Utc;
use rusqlite::{ffi::sqlite3_auto_extension, params, Connection};
use serde::{Deserialize, Serialize};
use sqlite_vec::sqlite3_vec_init;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, Once};
use zerocopy::AsBytes;

static SQLITE_VEC_INIT: Once = Once::new();

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentSummary {
    pub doc_id: String,
    pub filename: String,
    pub page_count: usize,
    pub chunk_count: usize,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedChunk {
    pub chunk_id: i64,
    pub doc_id: String,
    pub source: String,
    pub page: usize,
    pub section_title: String,
    pub child_text: String,
    pub text: String,
    pub score: f64,
    pub vec_score: Option<f64>,
    pub bm25_rank: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct NewChunkRecord {
    pub page: usize,
    pub pair: ChunkPair,
    pub embedding: Vec<f32>,
}

#[derive(Clone)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
}

impl Database {
    pub fn open(path: &Path) -> AppResult<Self> {
        SQLITE_VEC_INIT.call_once(|| unsafe {
            #[allow(clippy::missing_transmute_annotations)]
            sqlite3_auto_extension(Some(std::mem::transmute(sqlite3_vec_init as *const ())));
        });

        let conn = Connection::open(path)?;
        let db = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        db.init_schema()?;
        Ok(db)
    }

    pub fn open_in_memory() -> AppResult<Self> {
        SQLITE_VEC_INIT.call_once(|| unsafe {
            #[allow(clippy::missing_transmute_annotations)]
            sqlite3_auto_extension(Some(std::mem::transmute(sqlite3_vec_init as *const ())));
        });

        let conn = Connection::open_in_memory()?;
        let db = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        db.init_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> AppResult<()> {
        let conn = self.conn.lock().expect("db mutex");
        conn.execute_batch(
            r#"
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);
            CREATE INDEX IF NOT EXISTS idx_documents_filename ON documents(filename);

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                page INTEGER NOT NULL,
                chunk_idx INTEGER NOT NULL,
                section_title TEXT NOT NULL DEFAULT '',
                child_text TEXT NOT NULL,
                parent_text TEXT NOT NULL,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                child_text,
                parent_text,
                section_title,
                content='chunks',
                content_rowid='id',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, child_text, parent_text, section_title)
                VALUES (new.id, new.child_text, new.parent_text, new.section_title);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, child_text, parent_text, section_title)
                VALUES ('delete', old.id, old.child_text, old.parent_text, old.section_title);
            END;

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
            "#,
        )?;
        Ok(())
    }

    fn ensure_vec_table(conn: &Connection, dim: usize) -> AppResult<()> {
        let existing_dim: Option<String> = conn
            .query_row("SELECT value FROM meta WHERE key = 'embed_dim'", [], |r| {
                r.get(0)
            })
            .ok();

        if let Some(prev) = existing_dim {
            let prev_dim: usize = prev.parse().unwrap_or(dim);
            if prev_dim == dim {
                return Ok(());
            }
            // Embedding model changed: recreate vector index cleanly
            conn.execute_batch("DROP TABLE IF EXISTS chunks_vec;")?;
        }

        let sql = format!(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
                chunk_id INTEGER PRIMARY KEY,
                embedding FLOAT[{dim}],
                doc_id TEXT
            );"
        );
        conn.execute_batch(&sql)?;
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('embed_dim', ?1)",
            params![dim.to_string()],
        )?;
        Ok(())
    }

    pub fn find_by_content_hash(&self, content_hash: &str) -> AppResult<Option<DocumentSummary>> {
        let conn = self.conn.lock().expect("db mutex");
        let mut stmt = conn.prepare(
            "SELECT doc_id, filename, page_count, chunk_count, created_at FROM documents WHERE content_hash = ?1 LIMIT 1",
        )?;
        let mut rows = stmt.query(params![content_hash])?;
        if let Some(row) = rows.next()? {
            Ok(Some(DocumentSummary {
                doc_id: row.get(0)?,
                filename: row.get(1)?,
                page_count: row.get::<_, i64>(2)? as usize,
                chunk_count: row.get::<_, i64>(3)? as usize,
                created_at: row.get(4)?,
            }))
        } else {
            Ok(None)
        }
    }

    pub fn insert_document_with_chunks(
        &self,
        doc_id: &str,
        filename: &str,
        content_hash: &str,
        file_size: usize,
        page_count: usize,
        chunks: &[NewChunkRecord],
    ) -> AppResult<DocumentSummary> {
        let mut conn = self.conn.lock().expect("db mutex");
        let dim = chunks.first().map(|c| c.embedding.len()).unwrap_or(768);
        Self::ensure_vec_table(&conn, dim)?;

        let created_at = Utc::now().to_rfc3339();
        let tx = conn.transaction()?;

        tx.execute(
            "INSERT INTO documents(doc_id, filename, content_hash, file_size, page_count, chunk_count, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                doc_id,
                filename,
                content_hash,
                file_size as i64,
                page_count as i64,
                chunks.len() as i64,
                created_at
            ],
        )?;

        {
            let mut stmt_chunk = tx.prepare(
                "INSERT INTO chunks(doc_id, page, chunk_idx, section_title, child_text, parent_text, char_start, char_end)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )?;
            let mut stmt_vec = tx.prepare(
                "INSERT INTO chunks_vec(chunk_id, embedding, doc_id) VALUES (?1, ?2, ?3)",
            )?;

            for rec in chunks {
                stmt_chunk.execute(params![
                    doc_id,
                    rec.page as i64,
                    rec.pair.chunk_idx as i64,
                    rec.pair.section_title,
                    rec.pair.child_text,
                    rec.pair.parent_text,
                    rec.pair.char_start as i64,
                    rec.pair.char_end as i64,
                ])?;
                let rowid = tx.last_insert_rowid();
                stmt_vec.execute(params![rowid, rec.embedding.as_bytes(), doc_id])?;
            }
        }

        tx.commit()?;

        Ok(DocumentSummary {
            doc_id: doc_id.to_string(),
            filename: filename.to_string(),
            page_count,
            chunk_count: chunks.len(),
            created_at,
        })
    }

    pub fn list_documents(&self) -> AppResult<Vec<DocumentSummary>> {
        let conn = self.conn.lock().expect("db mutex");
        let mut stmt = conn.prepare(
            "SELECT doc_id, filename, page_count, chunk_count, created_at
             FROM documents
             ORDER BY created_at DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(DocumentSummary {
                doc_id: row.get(0)?,
                filename: row.get(1)?,
                page_count: row.get::<_, i64>(2)? as usize,
                chunk_count: row.get::<_, i64>(3)? as usize,
                created_at: row.get(4)?,
            })
        })?;

        let mut docs = Vec::new();
        for r in rows {
            docs.push(r?);
        }
        Ok(docs)
    }

    pub fn delete_document(&self, doc_id: &str) -> AppResult<usize> {
        let mut conn = self.conn.lock().expect("db mutex");
        let chunk_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM chunks WHERE doc_id = ?1",
                params![doc_id],
                |r| r.get(0),
            )
            .unwrap_or(0);

        let tx = conn.transaction()?;
        // Check if chunks_vec exists before deleting from it
        let vec_exists: bool = tx
            .query_row(
                "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type='table' AND name='chunks_vec'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);

        if vec_exists {
            tx.execute(
                "DELETE FROM chunks_vec WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?1)",
                params![doc_id],
            )?;
        }
        let deleted_docs =
            tx.execute("DELETE FROM documents WHERE doc_id = ?1", params![doc_id])?;
        tx.commit()?;

        if deleted_docs == 0 {
            Ok(0)
        } else {
            Ok(chunk_count as usize)
        }
    }

    /// Hybrid retrieval: Dense KNN (sqlite-vec) + Lexical BM25 (SQLite FTS5)
    /// fused with Reciprocal Rank Fusion (RRF), deduplicated by parent passage.
    pub fn hybrid_search(
        &self,
        query_vec: &[f32],
        query_text: &str,
        doc_filter: Option<&str>,
        top_k: usize,
    ) -> AppResult<Vec<RetrievedChunk>> {
        let conn = self.conn.lock().expect("db mutex");

        // Resolve optional doc_filter (can be doc_id or filename) to matching doc_ids
        let filter_doc_ids: Option<Vec<String>> =
            if let Some(filter) = doc_filter.filter(|s| !s.trim().is_empty()) {
                let mut stmt = conn
                    .prepare("SELECT doc_id FROM documents WHERE doc_id = ?1 OR filename = ?1")?;
                let ids: Vec<String> = stmt
                    .query_map(params![filter], |r| r.get(0))?
                    .filter_map(|r| r.ok())
                    .collect();
                if ids.is_empty() {
                    return Ok(Vec::new());
                }
                Some(ids)
            } else {
                None
            };

        let vec_exists: bool = conn
            .query_row(
                "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type='table' AND name='chunks_vec'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);

        if !vec_exists {
            return Ok(Vec::new());
        }

        const CANDIDATES: usize = 25;
        const RRF_K: f64 = 60.0;

        struct Candidate {
            rrf: f64,
            vec_score: Option<f64>,
            bm25_rank: Option<usize>,
        }
        let mut scores: HashMap<i64, Candidate> = HashMap::new();

        // 1. Dense KNN search
        let vec_hits: Vec<(i64, f64)> = match &filter_doc_ids {
            Some(ids) if ids.len() == 1 => {
                let mut stmt = conn.prepare(
                    "SELECT chunk_id, distance
                     FROM chunks_vec
                     WHERE embedding MATCH ?1 AND k = ?2 AND doc_id = ?3
                     ORDER BY distance ASC",
                )?;
                let rows = stmt.query_map(
                    params![query_vec.as_bytes(), CANDIDATES as i64, &ids[0]],
                    |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?)),
                )?;
                rows.filter_map(|r| r.ok()).collect()
            }
            _ => {
                let mut stmt = conn.prepare(
                    "SELECT chunk_id, distance
                     FROM chunks_vec
                     WHERE embedding MATCH ?1 AND k = ?2
                     ORDER BY distance ASC",
                )?;
                let rows = stmt
                    .query_map(params![query_vec.as_bytes(), CANDIDATES as i64], |r| {
                        Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
                    })?;
                rows.filter_map(|r| r.ok()).collect()
            }
        };

        for (rank_idx, (chunk_id, l2_dist)) in vec_hits.into_iter().enumerate() {
            // Since vectors are L2-normalized, cosine_sim = 1 - (l2_dist^2)/2
            let cosine = (1.0 - (l2_dist * l2_dist) / 2.0).clamp(-1.0, 1.0);
            let rank = (rank_idx + 1) as f64;
            scores.insert(
                chunk_id,
                Candidate {
                    rrf: 1.0 / (RRF_K + rank),
                    vec_score: Some(cosine),
                    bm25_rank: None,
                },
            );
        }

        // 2. Lexical BM25 search via FTS5
        if let Some(fts_query) = build_safe_fts_query(query_text) {
            let fts_sql = "SELECT c.id
                           FROM chunks_fts f
                           JOIN chunks c ON c.id = f.rowid
                           WHERE chunks_fts MATCH ?1
                           ORDER BY bm25(chunks_fts)
                           LIMIT ?2";
            if let Ok(mut stmt) = conn.prepare(fts_sql) {
                if let Ok(rows) = stmt.query_map(params![fts_query, CANDIDATES as i64], |r| {
                    r.get::<_, i64>(0)
                }) {
                    for (rank_idx, chunk_id_res) in rows.enumerate() {
                        if let Ok(chunk_id) = chunk_id_res {
                            let rank = rank_idx + 1;
                            let rrf_add = 1.0 / (RRF_K + rank as f64);
                            scores
                                .entry(chunk_id)
                                .and_modify(|e| {
                                    e.rrf += rrf_add;
                                    e.bm25_rank = Some(rank);
                                })
                                .or_insert(Candidate {
                                    rrf: rrf_add,
                                    vec_score: None,
                                    bm25_rank: Some(rank),
                                });
                        }
                    }
                }
            }
        }

        if scores.is_empty() {
            return Ok(Vec::new());
        }

        // 3. Sort by fused RRF score descending, hydrate chunk + doc metadata, filter & deduplicate
        let mut ranked: Vec<(i64, Candidate)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.rrf.total_cmp(&a.1.rrf));

        let mut stmt_fetch = conn.prepare(
            "SELECT c.id, c.doc_id, d.filename, c.page, c.section_title, c.child_text, c.parent_text, c.char_start, c.char_end
             FROM chunks c
             JOIN documents d ON d.doc_id = c.doc_id
             WHERE c.id = ?1",
        )?;

        let mut results = Vec::new();
        let mut seen_spans: Vec<(String, usize, usize, usize)> = Vec::new();

        for (chunk_id, cand) in ranked {
            if results.len() >= top_k {
                break;
            }
            if let Ok(row) = stmt_fetch.query_row(params![chunk_id], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)? as usize,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, i64>(7)? as usize,
                    r.get::<_, i64>(8)? as usize,
                ))
            }) {
                if let Some(allowed) = &filter_doc_ids {
                    if !allowed.contains(&row.1) {
                        continue;
                    }
                }

                // Deduplicate heavily overlapping child spans on the same (doc_id, page)
                // so adjacent chunks don't repeat the same parent clause window.
                const MIN_SPAN_SEPARATION: usize = 350;
                let overlaps_existing = seen_spans.iter().any(|(d, p, s, e)| {
                    *d == row.1
                        && *p == row.3
                        && row.7 < e.saturating_add(MIN_SPAN_SEPARATION)
                        && row.8.saturating_add(MIN_SPAN_SEPARATION) > *s
                });
                if overlaps_existing {
                    continue;
                }
                seen_spans.push((row.1.clone(), row.3, row.7, row.8));

                let display_score = cand.vec_score.unwrap_or(cand.rrf);
                results.push(RetrievedChunk {
                    chunk_id: row.0,
                    doc_id: row.1,
                    source: row.2,
                    page: row.3,
                    section_title: row.4,
                    child_text: row.5,
                    text: row.6,
                    score: (display_score * 10000.0).round() / 10000.0,
                    vec_score: cand.vec_score,
                    bm25_rank: cand.bm25_rank,
                });
            }
        }

        Ok(results)
    }

    pub fn ensure_conversation(&self, conv_id: &str) -> AppResult<()> {
        let conn = self.conn.lock().expect("db mutex");
        conn.execute(
            "INSERT OR IGNORE INTO conversations(id, created_at) VALUES (?1, ?2)",
            params![conv_id, Utc::now().to_rfc3339()],
        )?;
        Ok(())
    }

    pub fn get_conversation_history(
        &self,
        conv_id: &str,
        limit: usize,
    ) -> AppResult<Vec<ChatMessage>> {
        let conn = self.conn.lock().expect("db mutex");
        let mut stmt = conn.prepare(
            "SELECT role, content FROM (
                SELECT id, role, content FROM messages
                WHERE conversation_id = ?1
                ORDER BY id DESC
                LIMIT ?2
            ) ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![conv_id, limit as i64], |r| {
            Ok(ChatMessage {
                role: r.get(0)?,
                content: r.get(1)?,
            })
        })?;
        let mut msgs = Vec::new();
        for r in rows {
            msgs.push(r?);
        }
        Ok(msgs)
    }

    pub fn append_message(
        &self,
        conv_id: &str,
        role: &str,
        content: &str,
        sources_json: &str,
    ) -> AppResult<()> {
        self.ensure_conversation(conv_id)?;
        let conn = self.conn.lock().expect("db mutex");
        conn.execute(
            "INSERT INTO messages(conversation_id, role, content, sources_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                conv_id,
                role,
                content,
                sources_json,
                Utc::now().to_rfc3339()
            ],
        )?;
        Ok(())
    }

    pub fn clear_conversation(&self, conv_id: &str) -> AppResult<()> {
        let conn = self.conn.lock().expect("db mutex");
        conn.execute("DELETE FROM conversations WHERE id = ?1", params![conv_id])?;
        Ok(())
    }
}

/// Sanitize natural-language questions into a safe FTS5 OR query
/// (strips punctuation/operators that would otherwise trigger FTS5 syntax errors).
fn build_safe_fts_query(raw: &str) -> Option<String> {
    const STOPWORDS: &[&str] = &[
        "what", "are", "the", "is", "in", "this", "that", "for", "and", "with", "how", "does",
        "can", "under", "about", "there", "any", "who", "when", "where", "which",
    ];

    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(|w| w.trim().to_lowercase())
        .filter(|w| w.len() >= 2 && !STOPWORDS.contains(&w.as_str()))
        .take(12)
        .map(|w| format!("\"{}\"", w))
        .collect();

    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" OR "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::ChunkPair;
    use crate::ollama::l2_normalize;

    #[test]
    fn hybrid_search_combines_vector_and_bm25() {
        let db = Database::open_in_memory().unwrap();

        let mut v1 = vec![0.0_f32; 4];
        v1[0] = 1.0;
        l2_normalize(&mut v1);

        let mut v2 = vec![0.0_f32; 4];
        v2[1] = 1.0;
        l2_normalize(&mut v2);

        let recs = vec![
            NewChunkRecord {
                page: 1,
                pair: ChunkPair {
                    chunk_idx: 0,
                    section_title: "Section 7.2".into(),
                    child_text: "Liability cap is $500,000 under Section 7.2.".into(),
                    parent_text:
                        "Section 7.2 Limitation of Liability. Total liability cap is $500,000."
                            .into(),
                    char_start: 0,
                    char_end: 45,
                },
                embedding: v1.clone(),
            },
            NewChunkRecord {
                page: 2,
                pair: ChunkPair {
                    chunk_idx: 0,
                    section_title: "Section 12".into(),
                    child_text: "Governing law shall be Delaware.".into(),
                    parent_text: "Section 12 Governing Law. Governing law shall be Delaware."
                        .into(),
                    char_start: 0,
                    char_end: 32,
                },
                embedding: v2,
            },
        ];

        db.insert_document_with_chunks("doc-1", "nda.pdf", "hash1", 1000, 2, &recs)
            .unwrap();

        let hits = db
            .hybrid_search(&v1, "What is the cap in Section 7.2?", None, 3)
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].section_title, "Section 7.2");
        assert!(hits[0].bm25_rank.is_some());
    }

    #[test]
    fn deduplicates_overlapping_spans_on_same_page() {
        let db = Database::open_in_memory().unwrap();
        let mut v = vec![0.0_f32; 4];
        v[0] = 1.0;
        l2_normalize(&mut v);

        let recs = vec![
            NewChunkRecord {
                page: 1,
                pair: ChunkPair {
                    chunk_idx: 0,
                    section_title: "1. Term".into(),
                    child_text: "Agreement lasts five years.".into(),
                    parent_text: "1. Term. Agreement lasts five years from Effective Date.".into(),
                    char_start: 0,
                    char_end: 80,
                },
                embedding: v.clone(),
            },
            NewChunkRecord {
                page: 1,
                pair: ChunkPair {
                    chunk_idx: 1,
                    section_title: "1. Term".into(),
                    child_text: "Effective Date renewal terms.".into(),
                    parent_text:
                        "1. Term. Agreement lasts five years from Effective Date renewal terms."
                            .into(),
                    char_start: 100,
                    char_end: 180,
                },
                embedding: v.clone(),
            },
            NewChunkRecord {
                page: 1,
                pair: ChunkPair {
                    chunk_idx: 2,
                    section_title: "5. Indemnity".into(),
                    child_text: "Indemnification obligations apply.".into(),
                    parent_text: "5. Indemnity. Indemnification obligations apply to breaches."
                        .into(),
                    char_start: 900,
                    char_end: 980,
                },
                embedding: v.clone(),
            },
        ];

        db.insert_document_with_chunks("doc-1", "nda.pdf", "hash-dup", 500, 1, &recs)
            .unwrap();

        let hits = db.hybrid_search(&v, "Term and Indemnity", None, 5).unwrap();
        // Adjacent chunks (0..80 and 100..180) deduplicate to 1, while distant chunk (900..980) stays
        assert_eq!(hits.len(), 2);
    }
}
