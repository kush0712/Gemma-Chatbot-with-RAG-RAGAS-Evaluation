mod chunker;
mod config;
mod db;
mod error;
mod evaluator;
mod extract;
mod ollama;
mod routes;

use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::Router;
use clap::Parser;
use config::{AppConfig, CliArgs};
use db::Database;
use ollama::OllamaClient;
use routes::AppState;
use rust_embed::RustEmbed;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::sync::RwLock;
use tower_http::cors::CorsLayer;
use tracing_subscriber::EnvFilter;

#[derive(RustEmbed)]
#[folder = "../frontend"]
struct FrontendAssets;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = CliArgs::parse();
    let config = AppConfig::from_cli(&args);

    let db = Database::open(&config.db_path).expect("failed to initialize SQLite database");
    let ollama = OllamaClient::new(
        config.ollama_url.clone(),
        config.llm_model.clone(),
        config.embed_model.clone(),
        config.num_ctx,
    );

    let health = ollama.check_health().await;
    if !health.reachable {
        tracing::warn!(
            "Ollama is not reachable at {}. Start it with `ollama serve`.",
            config.ollama_url
        );
    } else if let Some(msg) = &health.message {
        tracing::warn!("{msg}");
    } else {
        tracing::info!(
            "Ollama ready — LLM: {}, Embeddings: {}",
            config.llm_model,
            config.embed_model
        );
    }

    let state = AppState {
        config: config.clone(),
        db,
        ollama,
        upload_jobs: Arc::new(RwLock::new(HashMap::new())),
        eval_jobs: Arc::new(RwLock::new(HashMap::new())),
    };

    let app = build_router(state);

    let addr: SocketAddr = format!("{}:{}", config.host, config.port)
        .parse()
        .expect("valid host:port");
    let url = format!("http://{}:{}", config.host, config.port);
    tracing::info!(
        "BarPal.ai Local running at {url} (DB: {})",
        config.db_path.display()
    );

    if !args.no_open {
        let open_url = url.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(350)).await;
            let _ = webbrowser::open(&open_url);
        });
    }

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("failed to bind local port");
    axum::serve(listener, app)
        .await
        .expect("server exited unexpectedly");
}

pub fn build_router(state: AppState) -> Router {
    let max_body = state.config.max_upload_bytes + (2 * 1024 * 1024);

    Router::new()
        .route("/", get(serve_index))
        .route("/static/{*path}", get(serve_static))
        .route("/health", get(routes::health))
        .route("/upload", post(routes::upload_document))
        .route("/upload/status/{job_id}", get(routes::upload_status))
        .route("/query", post(routes::query_documents))
        .route("/query/stream", post(routes::query_stream))
        .route(
            "/conversations/{conv_id}",
            delete(routes::clear_conversation),
        )
        .route("/evaluate", post(routes::evaluate_rag))
        .route("/evaluate/status/{job_id}", get(routes::evaluate_status))
        .route("/documents", get(routes::get_documents))
        .route("/documents/{doc_id}", delete(routes::remove_document))
        .route("/debug/query", get(routes::debug_query))
        .layer(DefaultBodyLimit::max(max_body))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn serve_index(State(state): State<AppState>) -> Response {
    serve_asset(&state, "index.html").await
}

async fn serve_static(State(state): State<AppState>, AxumPath(path): AxumPath<String>) -> Response {
    let clean = path.trim_start_matches('/');
    serve_asset(&state, clean).await
}

async fn serve_asset(state: &AppState, rel_path: &str) -> Response {
    if rel_path.contains("..") {
        return (StatusCode::BAD_REQUEST, "Invalid path").into_response();
    }

    if let Some(dev_dir) = &state.config.dev_frontend {
        let full = dev_dir.join(rel_path);
        if let Ok(bytes) = tokio::fs::read(&full).await {
            let mime = mime_guess::from_path(rel_path).first_or_octet_stream();
            return ([(header::CONTENT_TYPE, mime.as_ref())], bytes).into_response();
        }
    }

    match FrontendAssets::get(rel_path) {
        Some(content) => {
            let mime = mime_guess::from_path(rel_path).first_or_octet_stream();
            (
                [(header::CONTENT_TYPE, mime.as_ref())],
                content.data.into_owned(),
            )
                .into_response()
        }
        None => (StatusCode::NOT_FOUND, "Asset not found").into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use std::io::Write;
    use tower::ServiceExt;
    use wiremock::matchers::{body_string_contains, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn make_docx_from_body(body_xml: &str) -> Vec<u8> {
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>{body_xml}</w:body>
        </w:document>"#
        );
        let mut cursor = std::io::Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut cursor);
            zip.start_file(
                "word/document.xml",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
            zip.write_all(xml.as_bytes()).unwrap();
            zip.finish().unwrap();
        }
        cursor.into_inner()
    }

    fn make_test_docx() -> Vec<u8> {
        make_docx_from_body(
            r#"<w:p><w:r><w:t>1. CONFIDENTIALITY OBLIGATIONS</w:t></w:r></w:p>
            <w:p><w:r><w:t>The Receiving Party must protect all Confidential Information for five (5) years.</w:t></w:r></w:p>
            <w:tbl>
              <w:tr>
                <w:tc><w:p><w:r><w:t>Liability Cap</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>$500,000</w:t></w:r></w:p></w:tc>
              </w:tr>
            </w:tbl>"#,
        )
    }

    fn multipart_body(boundary: &str, filename: &str, bytes: &[u8]) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        payload.extend_from_slice(bytes);
        payload.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        payload
    }

    #[tokio::test]
    async fn end_to_end_upload_query_and_delete() {
        let mock_ollama = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [
                    { "name": "gemma4:12b" },
                    { "name": "nomic-embed-text:latest" }
                ]
            })))
            .mount(&mock_ollama)
            .await;

        Mock::given(method("POST"))
            .and(path("/api/embed"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "embeddings": [[0.8, 0.2, 0.1, 0.0]]
            })))
            .mount(&mock_ollama)
            .await;

        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .and(body_string_contains("Classify whether the excerpt"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "message": { "content": "{\"legal\": true, \"reason\": \"NDA contract\"}" },
                "done": true
            })))
            .mount(&mock_ollama)
            .await;

        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .and(body_string_contains("DOCUMENT EXCERPTS"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "message": { "content": "The liability cap is $500,000 (nda.docx, Page 1)." },
                "done": true
            })))
            .mount(&mock_ollama)
            .await;

        let tmp_dir = tempfile::tempdir().unwrap();
        let config = AppConfig {
            host: "127.0.0.1".into(),
            port: 8000,
            db_path: tmp_dir.path().join("test.db"),
            ollama_url: mock_ollama.uri(),
            llm_model: "gemma4:12b".into(),
            embed_model: "nomic-embed-text".into(),
            num_ctx: 8192,
            top_k: 5,
            dev_frontend: None,
            max_upload_bytes: 10 * 1024 * 1024,
        };

        let state = AppState {
            config: config.clone(),
            db: Database::open(&config.db_path).unwrap(),
            ollama: OllamaClient::new(
                config.ollama_url.clone(),
                config.llm_model.clone(),
                config.embed_model.clone(),
                config.num_ctx,
            ),
            upload_jobs: Arc::new(RwLock::new(HashMap::new())),
            eval_jobs: Arc::new(RwLock::new(HashMap::new())),
        };
        let app = build_router(state);

        // 1. /health reports local Ollama ready
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health["ollama"]["llm_ready"], true);
        assert_eq!(health["ollama"]["embed_ready"], true);

        // 2. Upload DOCX via multipart
        let boundary = "----BOUNDARY123";
        let docx_bytes = make_test_docx();
        let mut payload = Vec::new();
        payload.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"nda.docx\"\r\nContent-Type: application/vnd.openxmlformats-officedocument.wordprocessingml.document\r\n\r\n"
            )
            .as_bytes(),
        );
        payload.extend_from_slice(&docx_bytes);
        payload.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let up_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/upload")
                    .header(
                        "content-type",
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(Body::from(payload))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(up_resp.status(), StatusCode::OK);
        let up_json: serde_json::Value =
            serde_json::from_slice(&up_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let job_id = up_json["job_id"].as_str().unwrap().to_string();

        // Poll upload job until done
        let mut doc_id = String::new();
        for _ in 0..30 {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let st_resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!("/upload/status/{job_id}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let st_json: serde_json::Value =
                serde_json::from_slice(&st_resp.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            if st_json["status"] == "done" {
                doc_id = st_json["result"]["doc_id"].as_str().unwrap().to_string();
                break;
            }
            assert_ne!(st_json["status"], "error", "upload failed: {st_json}");
        }
        assert!(!doc_id.is_empty());

        // 3. Query indexed DOCX (including table content)
        let q_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/query")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "question": "What is the Liability Cap?" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(q_resp.status(), StatusCode::OK);
        let q_json: serde_json::Value =
            serde_json::from_slice(&q_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert!(q_json["answer"].as_str().unwrap().contains("$500,000"));
        assert_eq!(q_json["chunks_retrieved"], 1);

        // 4. Delete document
        let del_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/documents/{doc_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn rejects_non_legal_upload_and_off_topic_query() {
        let mock_ollama = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/api/embed"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "embeddings": [[0.0, 0.0, 0.0, 1.0]]
            })))
            .mount(&mock_ollama)
            .await;

        let tmp_dir = tempfile::tempdir().unwrap();
        let db = Database::open(&tmp_dir.path().join("test.db")).unwrap();

        // Seed one legal chunk with orthogonal vector [1, 0, 0, 0]
        db.insert_document_with_chunks(
            "doc-legal",
            "nda.docx",
            "hash-legal",
            100,
            1,
            &[crate::db::NewChunkRecord {
                page: 1,
                pair: crate::chunker::ChunkPair {
                    chunk_idx: 0,
                    section_title: "1. Confidentiality".into(),
                    child_text: "Confidential Information lasts five years.".into(),
                    parent_text: "Confidential Information lasts five years.".into(),
                    char_start: 0,
                    char_end: 40,
                },
                embedding: vec![1.0, 0.0, 0.0, 0.0],
            }],
        )
        .unwrap();

        let config = AppConfig {
            host: "127.0.0.1".into(),
            port: 8000,
            db_path: tmp_dir.path().join("test.db"),
            ollama_url: mock_ollama.uri(),
            llm_model: "gemma4:12b".into(),
            embed_model: "nomic-embed-text".into(),
            num_ctx: 8192,
            top_k: 5,
            dev_frontend: None,
            max_upload_bytes: 10 * 1024 * 1024,
        };
        let state = AppState {
            config: config.clone(),
            db,
            ollama: OllamaClient::new(
                config.ollama_url.clone(),
                config.llm_model.clone(),
                config.embed_model.clone(),
                config.num_ctx,
            ),
            upload_jobs: Arc::new(RwLock::new(HashMap::new())),
            eval_jobs: Arc::new(RwLock::new(HashMap::new())),
        };
        let app = build_router(state);

        // 1. Upload non-legal recipe DOCX -> rejected
        let recipe = make_docx_from_body(
            "<w:p><w:r><w:t>Chocolate Cake Recipe: Mix 2 cups flour, 1 cup sugar, bake at 350F.</w:t></w:r></w:p>",
        );
        let boundary = "----NONLEGAL";
        let up_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/upload")
                    .header(
                        "content-type",
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(Body::from(multipart_body(boundary, "recipe.docx", &recipe)))
                    .unwrap(),
            )
            .await
            .unwrap();
        let up_json: serde_json::Value =
            serde_json::from_slice(&up_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let job_id = up_json["job_id"].as_str().unwrap();

        let mut final_status = String::new();
        for _ in 0..30 {
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            let st_resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!("/upload/status/{job_id}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let st_json: serde_json::Value =
                serde_json::from_slice(&st_resp.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            if st_json["status"] == "error" || st_json["status"] == "done" {
                final_status = st_json["status"].as_str().unwrap().to_string();
                break;
            }
        }
        assert_eq!(final_status, "error");

        // 2. Ask off-topic question -> refused without LLM call
        let q_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/query")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "question": "How do I bake pancakes?" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let q_json: serde_json::Value =
            serde_json::from_slice(&q_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(q_json["answer"], crate::ollama::LEGAL_ONLY_REFUSAL);
    }
}
