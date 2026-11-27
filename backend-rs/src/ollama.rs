use crate::error::{AppError, AppResult};
use async_stream::try_stream;
use futures::Stream;
use futures::StreamExt;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use tokio::sync::Semaphore;

pub const LEGAL_ONLY_REFUSAL: &str =
    "BarPal.ai only answers legal questions grounded in your uploaded legal documents.";

pub const LEGAL_SYSTEM_PROMPT: &str = r#"You are BarPal.ai, a precise and cautious legal document assistant for startups and SMEs.

You ONLY answer based on the document excerpts provided to you in the context. Follow these rules strictly:

1. **Ground every answer** in the provided context. Quote relevant clauses verbatim when helpful.
2. **Cite your sources**: always mention the document name and page number (and section if shown) at the end of your answer.
3. **Be explicit about uncertainty**: if the context does not contain enough information to answer, say "The provided documents do not contain sufficient information to answer this question."
4. **Never provide general legal advice** not grounded in the specific documents.
5. **Highlight risk terms**: flag clauses that could be high-risk for a startup (e.g., broad IP assignment, perpetual non-competes, unlimited liability).
6. **Structure your answer** with clear headings or bullet points when answering multi-part questions.
7. Do NOT hallucinate or invent contract terms.
8. **Legal Scope Only**: You ONLY answer legal, contractual, regulatory, compliance, or policy questions grounded in the uploaded documents. If the user asks anything non-legal (e.g., general chat, coding, recipes, trivia, creative writing), even if it borrows words from the excerpts, refuse with: "BarPal.ai only answers legal questions grounded in your uploaded legal documents.""#;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OllamaHealth {
    pub reachable: bool,
    pub llm_ready: bool,
    pub embed_ready: bool,
    pub llm_model: String,
    pub embed_model: String,
    pub available_models: Vec<String>,
    pub message: Option<String>,
}

#[derive(Clone)]
pub struct OllamaClient {
    http: Client,
    pub base_url: String,
    pub llm_model: String,
    pub embed_model: String,
    pub num_ctx: usize,
}

#[derive(Deserialize)]
struct TagsResponse {
    models: Vec<TagModel>,
}

#[derive(Deserialize)]
struct TagModel {
    name: String,
}

#[derive(Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

#[derive(Serialize)]
struct OllamaChatOptions {
    temperature: f32,
    num_ctx: usize,
    num_predict: i32,
}

#[derive(Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
    options: OllamaChatOptions,
}

#[derive(Deserialize)]
struct OllamaChatChunk {
    #[serde(default)]
    message: Option<OllamaChatMsg>,
    #[serde(default)]
    done: bool,
}

#[derive(Deserialize)]
struct OllamaChatMsg {
    #[serde(default)]
    content: String,
}

impl OllamaClient {
    pub fn new(base_url: String, llm_model: String, embed_model: String, num_ctx: usize) -> Self {
        let http = Client::builder()
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .expect("reqwest client builds");

        Self {
            http,
            base_url: base_url.trim_end_matches('/').to_string(),
            llm_model,
            embed_model,
            num_ctx,
        }
    }

    pub async fn check_health(&self) -> OllamaHealth {
        let url = format!("{}/api/tags", self.base_url);
        let resp = match self.http.get(&url).send().await {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                return OllamaHealth {
                    reachable: false,
                    llm_ready: false,
                    embed_ready: false,
                    llm_model: self.llm_model.clone(),
                    embed_model: self.embed_model.clone(),
                    available_models: Vec::new(),
                    message: Some(format!("Ollama returned HTTP {}", r.status())),
                };
            }
            Err(e) => {
                return OllamaHealth {
                    reachable: false,
                    llm_ready: false,
                    embed_ready: false,
                    llm_model: self.llm_model.clone(),
                    embed_model: self.embed_model.clone(),
                    available_models: Vec::new(),
                    message: Some(format!("Cannot reach Ollama at {}: {e}", self.base_url)),
                };
            }
        };

        let parsed: TagsResponse = match resp.json().await {
            Ok(p) => p,
            Err(e) => {
                return OllamaHealth {
                    reachable: true,
                    llm_ready: false,
                    embed_ready: false,
                    llm_model: self.llm_model.clone(),
                    embed_model: self.embed_model.clone(),
                    available_models: Vec::new(),
                    message: Some(format!("Failed to parse Ollama model list: {e}")),
                };
            }
        };

        let names: Vec<String> = parsed.models.into_iter().map(|m| m.name).collect();
        let llm_ready = model_present(&names, &self.llm_model);
        let embed_ready = model_present(&names, &self.embed_model);

        let mut missing = Vec::new();
        if !llm_ready {
            missing.push(format!("ollama pull {}", self.llm_model));
        }
        if !embed_ready {
            missing.push(format!("ollama pull {}", self.embed_model));
        }

        let message = if missing.is_empty() {
            None
        } else {
            Some(format!(
                "Missing local model(s): run `{}`",
                missing.join(" && ")
            ))
        };

        OllamaHealth {
            reachable: true,
            llm_ready,
            embed_ready,
            llm_model: self.llm_model.clone(),
            embed_model: self.embed_model.clone(),
            available_models: names,
            message,
        }
    }

    /// Embed all texts in parallel batches via Ollama `/api/embed` and L2-normalize
    /// so SQLite L2 distance equals exact cosine distance.
    pub async fn embed_texts(&self, texts: &[String]) -> AppResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        const BATCH_SIZE: usize = 32;
        const MAX_CONCURRENT: usize = 4;

        let sem = Arc::new(Semaphore::new(MAX_CONCURRENT));
        let batches: Vec<Vec<String>> = texts.chunks(BATCH_SIZE).map(|c| c.to_vec()).collect();
        let mut handles = Vec::with_capacity(batches.len());

        for (idx, batch) in batches.into_iter().enumerate() {
            let client = self.clone();
            let sem_clone = Arc::clone(&sem);
            handles.push(tokio::spawn(async move {
                let _permit = sem_clone
                    .acquire()
                    .await
                    .map_err(|e| AppError::Internal(format!("Semaphore error: {e}")))?;
                let vecs = client.embed_batch(&batch).await?;
                Ok::<(usize, Vec<Vec<f32>>), AppError>((idx, vecs))
            }));
        }

        let mut ordered: Vec<(usize, Vec<Vec<f32>>)> = Vec::with_capacity(handles.len());
        for handle in handles {
            let res = handle
                .await
                .map_err(|e| AppError::Internal(format!("Embed task panicked: {e}")))??;
            ordered.push(res);
        }
        ordered.sort_by_key(|(idx, _)| *idx);

        let mut flat = Vec::with_capacity(texts.len());
        for (_, mut vecs) in ordered {
            for v in &mut vecs {
                l2_normalize(v);
            }
            flat.extend(vecs);
        }
        Ok(flat)
    }

    async fn embed_batch(&self, batch: &[String]) -> AppResult<Vec<Vec<f32>>> {
        let url = format!("{}/api/embed", self.base_url);
        let req = EmbedRequest {
            model: &self.embed_model,
            input: batch,
        };

        let resp = self.http.post(&url).json(&req).send().await.map_err(|e| {
            AppError::OllamaUnavailable(format!(
                "Failed to connect to Ollama at {}: {e}. Start Ollama with `ollama serve`.",
                self.base_url
            ))
        })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if body.contains("not found") {
                return Err(AppError::OllamaUnavailable(format!(
                    "Embedding model '{}' is not installed. Run `ollama pull {}`.",
                    self.embed_model, self.embed_model
                )));
            }
            return Err(AppError::Internal(format!(
                "Ollama embed API error ({status}): {body}"
            )));
        }

        let parsed: EmbedResponse = resp
            .json()
            .await
            .map_err(|e| AppError::Internal(format!("Invalid Ollama embed response: {e}")))?;

        if parsed.embeddings.len() != batch.len() {
            return Err(AppError::Internal(format!(
                "Ollama returned {} embeddings for {} inputs",
                parsed.embeddings.len(),
                batch.len()
            )));
        }

        Ok(parsed.embeddings)
    }

    async fn post_chat(
        &self,
        messages: &[ChatMessage],
        stream: bool,
        temperature: f32,
        num_predict: i32,
    ) -> AppResult<reqwest::Response> {
        let url = format!("{}/api/chat", self.base_url);
        for think_opt in [Some(false), None] {
            let req = OllamaChatRequest {
                model: &self.llm_model,
                messages,
                stream,
                think: think_opt,
                options: OllamaChatOptions {
                    temperature,
                    num_ctx: self.num_ctx,
                    num_predict,
                },
            };

            let resp = self.http.post(&url).json(&req).send().await.map_err(|e| {
                AppError::OllamaUnavailable(format!(
                    "Failed to connect to Ollama at {}: {e}. Start Ollama with `ollama serve`.",
                    self.base_url
                ))
            })?;

            if resp.status().is_success() {
                return Ok(resp);
            }

            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if think_opt.is_some()
                && status == reqwest::StatusCode::BAD_REQUEST
                && body.to_lowercase().contains("think")
            {
                continue;
            }
            if body.contains("not found") {
                return Err(AppError::OllamaUnavailable(format!(
                    "Model '{}' is not installed. Run `ollama pull {}`.",
                    self.llm_model, self.llm_model
                )));
            }
            return Err(AppError::Internal(format!(
                "Ollama chat API error ({status}): {body}"
            )));
        }

        Err(AppError::Internal("Ollama chat request failed.".into()))
    }

    /// Non-streaming chat completion (used for query contextualization, JSON evaluation, and /query).
    pub async fn chat_complete(
        &self,
        messages: &[ChatMessage],
        temperature: f32,
        num_predict: i32,
    ) -> AppResult<String> {
        let resp = self
            .post_chat(messages, false, temperature, num_predict)
            .await?;

        let parsed: OllamaChatChunk = resp
            .json()
            .await
            .map_err(|e| AppError::Internal(format!("Invalid Ollama chat response: {e}")))?;

        let raw = parsed.message.map(|m| m.content).unwrap_or_default();
        let cleaned = strip_think_blocks(&raw);
        if cleaned.is_empty() {
            return Err(AppError::Internal(
                "Received an empty response from the local model.".into(),
            ));
        }
        Ok(cleaned)
    }

    /// Stream tokens directly from Ollama `/api/chat` NDJSON response,
    /// suppressing `<think>...</think>` blocks if a reasoning model emits them.
    pub fn chat_stream(
        &self,
        messages: Vec<ChatMessage>,
        temperature: f32,
        num_predict: i32,
    ) -> Pin<Box<dyn Stream<Item = AppResult<String>> + Send>> {
        let client = self.clone();
        Box::pin(try_stream! {
            let resp = client.post_chat(&messages, true, temperature, num_predict).await?;

            let mut byte_stream = resp.bytes_stream();
            let mut line_buf = String::new();
            let mut think_filter = ThinkStreamFilter::new();

            while let Some(chunk_res) = byte_stream.next().await {
                let bytes = chunk_res
                    .map_err(|e| AppError::Internal(format!("Stream read error: {e}")))?;
                let text = String::from_utf8_lossy(&bytes);
                line_buf.push_str(&text);

                while let Some(newline_pos) = line_buf.find('\n') {
                    let line = line_buf[..newline_pos].trim().to_string();
                    line_buf.drain(..=newline_pos);

                    if line.is_empty() {
                        continue;
                    }
                    if let Ok(parsed) = serde_json::from_str::<OllamaChatChunk>(&line) {
                        if let Some(msg) = parsed.message {
                            if !msg.content.is_empty() {
                                let visible = think_filter.push(&msg.content);
                                if !visible.is_empty() {
                                    yield visible;
                                }
                            }
                        }
                        if parsed.done {
                            let tail = think_filter.flush();
                            if !tail.is_empty() {
                                yield tail;
                            }
                            return;
                        }
                    }
                }
            }

            let tail = think_filter.flush();
            if !tail.is_empty() {
                yield tail;
            }
        })
    }

    /// Rewrite follow-up questions into standalone search queries using recent chat turns.
    pub async fn contextualize_question(
        &self,
        history: &[ChatMessage],
        latest_question: &str,
    ) -> String {
        if history.is_empty() {
            return latest_question.to_string();
        }
        let recent: Vec<String> = history
            .iter()
            .rev()
            .take(6)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|m| {
                let snippet: String = m.content.chars().take(280).collect();
                format!("{}: {}", m.role, snippet)
            })
            .collect();

        let prompt = format!(
            "Rewrite the follow-up legal question into a self-contained search query using the conversation history. Return ONLY the rewritten query with no explanation.\n\nHistory:\n{}\n\nFollow-up question: {}\n\nStandalone query:",
            recent.join("\n"),
            latest_question
        );

        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: prompt,
        }];

        match self.chat_complete(&msgs, 0.0, 128).await {
            Ok(rewritten) if !rewritten.trim().is_empty() => rewritten.trim().to_string(),
            _ => latest_question.to_string(),
        }
    }

    /// Reject non-legal documents before indexing.
    /// Uses a deterministic multi-signal legal scorer for instant (<1 ms) classification
    /// of clear legal contracts and clear non-legal files, falling back to the LLM
    /// only on ambiguous borderline excerpts.
    pub async fn verify_legal_document(&self, sample_text: &str) -> AppResult<()> {
        match classify_legal_signals(sample_text) {
            LegalSignalDecision::ClearLegal => return Ok(()),
            LegalSignalDecision::ClearNonLegal => {
                return Err(AppError::BadRequest(
                    "Rejected: document does not appear to be a legal, contractual, or policy document."
                        .into(),
                ));
            }
            LegalSignalDecision::Borderline => {}
        }

        let excerpt: String = sample_text.chars().take(2000).collect();
        let prompt = format!(
            "Classify whether the excerpt below is from an actual legal, contractual, regulatory, compliance, or corporate policy document (e.g., NDA, contract, bylaws, terms of service, privacy policy, legal filing, or statute). Reject resumes, textbooks, articles, recipes, code, or general prose.\n\nEXCERPT:\n{excerpt}\n\nRespond ONLY with valid JSON: {{\"legal\": true|false, \"reason\": \"<under 8 words>\"}}"
        );

        let raw = self
            .chat_complete(
                &[ChatMessage {
                    role: "user".into(),
                    content: prompt,
                }],
                0.0,
                64,
            )
            .await?;

        parse_legal_verdict(&raw)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LegalSignalDecision {
    ClearNonLegal,
    Borderline,
    ClearLegal,
}

#[derive(Deserialize)]
struct LegalVerdict {
    legal: bool,
    #[serde(default)]
    reason: String,
}

fn classify_legal_signals(text: &str) -> LegalSignalDecision {
    const LEGAL_TERMS: &[&str] = &[
        "agreement",
        "contract",
        "party",
        "parties",
        "hereby",
        "liability",
        "indemnif",
        "confidential",
        "termination",
        "governing law",
        "arbitration",
        "warranty",
        "covenant",
        "bylaws",
        "statute",
        "clause",
        "compliance",
        "obligations",
        "license",
        "privacy policy",
        "terms of service",
        "jurisdiction",
        "dispute",
        "memorandum",
        "affidavit",
        "court",
        "plaintiff",
        "defendant",
        "disclosing party",
        "receiving party",
        "intellectual property",
        "severability",
        "force majeure",
        "effective date",
        "counterparts",
    ];
    const STRONG_STRUCTURAL_SIGNALS: &[&str] = &[
        "whereas",
        "now, therefore",
        "in witness whereof",
        "hereinafter",
        "non-disclosure agreement",
        "disclosing party",
        "receiving party",
        "governing law",
        "entire agreement",
        "terms of service",
        "privacy policy",
        "entered into by and between",
    ];

    let lower: String = text.chars().take(6000).collect::<String>().to_lowercase();
    let term_hits = LEGAL_TERMS.iter().filter(|m| lower.contains(**m)).count();

    if term_hits == 0 {
        return LegalSignalDecision::ClearNonLegal;
    }

    let strong_hits = STRONG_STRUCTURAL_SIGNALS
        .iter()
        .filter(|s| lower.contains(**s))
        .count();

    if term_hits >= 6 || (term_hits >= 3 && strong_hits >= 1) {
        LegalSignalDecision::ClearLegal
    } else {
        LegalSignalDecision::Borderline
    }
}

fn parse_legal_verdict(raw: &str) -> AppResult<()> {
    if let (Some(start), Some(end)) = (raw.find('{'), raw.rfind('}')) {
        if start < end {
            if let Ok(verdict) = serde_json::from_str::<LegalVerdict>(&raw[start..=end]) {
                if verdict.legal {
                    return Ok(());
                }
                let reason = verdict.reason.trim();
                let msg = if reason.is_empty() {
                    "Rejected: document is not a legal document.".to_string()
                } else {
                    format!("Rejected non-legal document: {reason}")
                };
                return Err(AppError::BadRequest(msg));
            }
        }
    }
    Err(AppError::BadRequest(
        "Rejected: could not verify document as a legal document.".into(),
    ))
}

pub fn model_present(installed: &[String], target: &str) -> bool {
    let target_base = target.split(':').next().unwrap_or(target);
    installed
        .iter()
        .any(|m| m == target || (!target.contains(':') && m == &format!("{target_base}:latest")))
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

static THINK_RE: OnceLock<Regex> = OnceLock::new();

pub fn strip_think_blocks(raw: &str) -> String {
    let re = THINK_RE
        .get_or_init(|| Regex::new(r"(?s)<think>.*?</think>\s*").expect("valid think regex"));
    re.replace_all(raw, "").trim().to_string()
}

/// Incremental filter that suppresses `<think>...</think>` blocks during SSE streaming.
struct ThinkStreamFilter {
    pending: String,
    in_think: bool,
    started_visible: bool,
}

impl ThinkStreamFilter {
    fn new() -> Self {
        Self {
            pending: String::new(),
            in_think: false,
            started_visible: false,
        }
    }

    fn push(&mut self, delta: &str) -> String {
        self.pending.push_str(delta);
        let mut out = String::new();

        loop {
            if self.in_think {
                if let Some(end_idx) = self.pending.find("</think>") {
                    self.pending.drain(..end_idx + "</think>".len());
                    self.in_think = false;
                } else {
                    // Keep last 8 bytes in case `</think>` spans chunks
                    let keep = self.pending.len().min(8);
                    let drop_len = self.pending.len() - keep;
                    if drop_len > 0 && self.pending.is_char_boundary(drop_len) {
                        self.pending.drain(..drop_len);
                    }
                    break;
                }
            } else if let Some(start_idx) = self.pending.find("<think>") {
                let before: String = self.pending.drain(..start_idx).collect();
                out.push_str(&before);
                self.pending.drain(.."<think>".len());
                self.in_think = true;
            } else {
                // Hold trailing bytes if they could be the start of `<think>`
                let hold = if self.pending.ends_with('<')
                    || self.pending.ends_with("<t")
                    || self.pending.ends_with("<th")
                    || self.pending.ends_with("<thi")
                    || self.pending.ends_with("<thin")
                    || self.pending.ends_with("<think")
                {
                    self.pending
                        .rfind('<')
                        .map(|i| self.pending.len() - i)
                        .unwrap_or(0)
                } else {
                    0
                };
                let emit_len = self.pending.len() - hold;
                if emit_len > 0 {
                    let chunk: String = self.pending.drain(..emit_len).collect();
                    out.push_str(&chunk);
                }
                break;
            }
        }

        if !self.started_visible {
            let trimmed = out.trim_start().to_string();
            if !trimmed.is_empty() {
                self.started_visible = true;
            }
            trimmed
        } else {
            out
        }
    }

    fn flush(&mut self) -> String {
        if self.in_think {
            self.pending.clear();
            String::new()
        } else {
            std::mem::take(&mut self.pending)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_think_handles_reasoning_prefix() {
        let s = "<think>\nchecking clause 4...\n</think>\n\n**Answer:** Five years.";
        assert_eq!(strip_think_blocks(s), "**Answer:** Five years.");
    }

    #[test]
    fn stream_filter_suppresses_chunked_think_tags() {
        let mut f = ThinkStreamFilter::new();
        let mut combined = String::new();
        for piece in [
            "<thi",
            "nk>secret",
            " reasoning</thi",
            "nk>\n\nHello ",
            "world!",
        ] {
            combined.push_str(&f.push(piece));
        }
        combined.push_str(&f.flush());
        assert_eq!(combined, "Hello world!");
    }

    #[test]
    fn legal_marker_and_verdict_parsing() {
        assert_eq!(
            classify_legal_signals("Preheat oven to 350F and mix flour, sugar, and cocoa powder."),
            LegalSignalDecision::ClearNonLegal
        );
        assert_eq!(
            classify_legal_signals("Senior Engineer: managed vendor contracts and compliance."),
            LegalSignalDecision::Borderline
        );
        assert_eq!(
            classify_legal_signals(
                "MUTUAL NON-DISCLOSURE AGREEMENT. WHEREAS the Disclosing Party and Receiving Party hereby agree to Governing Law and Liability limits."
            ),
            LegalSignalDecision::ClearLegal
        );
        assert!(
            parse_legal_verdict("```json\n{\"legal\": true, \"reason\": \"NDA\"}\n```").is_ok()
        );
        assert!(parse_legal_verdict("{\"legal\": false, \"reason\": \"Recipe\"}").is_err());
        assert!(parse_legal_verdict("not json").is_err());
    }
}
