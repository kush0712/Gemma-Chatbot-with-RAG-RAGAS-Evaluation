use clap::Parser;
use std::path::PathBuf;

/// BarPal.ai — 100% Local-First Legal Document RAG Assistant
#[derive(Parser, Debug, Clone)]
#[command(name = "barpal", version, about)]
pub struct CliArgs {
    /// Port for the local HTTP server
    #[arg(long, env = "BARPAL_PORT", default_value_t = 8000)]
    pub port: u16,

    /// Host interface to bind (default localhost for local privacy)
    #[arg(long, env = "BARPAL_HOST", default_value = "127.0.0.1")]
    pub host: String,

    /// Directory where SQLite database (barpal.db) is stored
    #[arg(long, env = "BARPAL_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    /// Ollama API base URL
    #[arg(long, env = "OLLAMA_URL", default_value = "http://127.0.0.1:11434")]
    pub ollama_url: String,

    /// Ollama chat/reasoning model (16 GB Mac default: gemma4:12b)
    #[arg(long, env = "LLM_MODEL", default_value = "gemma4:12b")]
    pub model: String,

    /// Ollama embedding model
    #[arg(long, env = "EMBED_MODEL", default_value = "nomic-embed-text")]
    pub embed_model: String,

    /// Context window size for local Ollama inference (guards KV-cache RAM)
    #[arg(long, env = "NUM_CTX", default_value_t = 4096)]
    pub num_ctx: usize,

    /// Top-K chunks passed to the LLM after hybrid fusion
    #[arg(long, env = "TOP_K_RESULTS", default_value_t = 3)]
    pub top_k: usize,

    /// Serve frontend files from disk instead of embedded assets (for UI development)
    #[arg(long, env = "BARPAL_DEV_FRONTEND")]
    pub dev_frontend: Option<PathBuf>,

    /// Do not automatically open the browser on startup
    #[arg(long, default_value_t = false)]
    pub no_open: bool,
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub db_path: PathBuf,
    pub ollama_url: String,
    pub llm_model: String,
    pub embed_model: String,
    pub num_ctx: usize,
    pub top_k: usize,
    pub dev_frontend: Option<PathBuf>,
    pub max_upload_bytes: usize,
}

impl AppConfig {
    pub fn from_cli(args: &CliArgs) -> Self {
        let data_dir = args.data_dir.clone().unwrap_or_else(default_data_dir);
        let _ = std::fs::create_dir_all(&data_dir);
        let db_path = data_dir.join("barpal.db");

        Self {
            host: args.host.clone(),
            port: args.port,
            db_path,
            ollama_url: args.ollama_url.trim_end_matches('/').to_string(),
            llm_model: args.model.clone(),
            embed_model: args.embed_model.clone(),
            num_ctx: args.num_ctx,
            top_k: args.top_k,
            dev_frontend: args.dev_frontend.clone(),
            max_upload_bytes: 50 * 1024 * 1024, // 50 MB upload cap
        }
    }
}

fn default_data_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".barpal")
    } else {
        PathBuf::from("./.barpal")
    }
}
