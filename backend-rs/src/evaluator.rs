use crate::db::RetrievedChunk;
use crate::error::AppResult;
use crate::ollama::{ChatMessage, OllamaClient};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricScore {
    pub score: f64,
    pub reason: String,
    pub label: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalMetrics {
    pub faithfulness: MetricScore,
    pub answer_relevance: MetricScore,
    pub context_precision: MetricScore,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSource {
    pub filename: String,
    pub page: usize,
    pub section_title: String,
    pub score: f64,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub question: String,
    pub answer: String,
    pub overall_score: f64,
    pub metrics: EvalMetrics,
    pub chunks_used: usize,
    pub sources: Vec<EvalSource>,
}

#[derive(Deserialize)]
struct SimpleJudge {
    score: f64,
    #[serde(default)]
    reason: String,
}

#[derive(Deserialize)]
struct ClaimVerdict {
    claim: String,
    supported: bool,
}

#[derive(Deserialize)]
struct PassageVerdict {
    #[allow(dead_code)]
    passage: usize,
    relevant: bool,
}

static JSON_OBJ_RE: OnceLock<Regex> = OnceLock::new();
static JSON_ARR_RE: OnceLock<Regex> = OnceLock::new();
static NUM_RE: OnceLock<Regex> = OnceLock::new();

fn json_obj_re() -> &'static Regex {
    JSON_OBJ_RE.get_or_init(|| Regex::new(r"(?s)\{[^{}]*\}").expect("valid obj regex"))
}

fn json_arr_re() -> &'static Regex {
    JSON_ARR_RE.get_or_init(|| Regex::new(r"(?s)\[.*\]").expect("valid arr regex"))
}

fn num_re() -> &'static Regex {
    NUM_RE.get_or_init(|| Regex::new(r"(\d+\.?\d*)").expect("valid num regex"))
}

/// Claim-level Faithfulness:
/// 1) Extract atomic factual claims from the answer.
/// 2) Verify each claim against the retrieved source passages.
pub async fn evaluate_faithfulness(
    ollama: &OllamaClient,
    question: &str,
    answer: &str,
    passages: &[String],
) -> AppResult<MetricScore> {
    let ctx_block = passages
        .iter()
        .enumerate()
        .map(|(i, p)| format!("[Passage {}]:\n{}", i + 1, p))
        .collect::<Vec<_>>()
        .join("\n\n");

    let extract_prompt = format!(
        "Break the following answer into a concise list of atomic factual claims (maximum 8 claims). Respond ONLY with a JSON array of strings.\n\nQUESTION: {question}\n\nANSWER:\n{answer}\n\nJSON array:"
    );
    let claims_raw = ollama
        .chat_complete(
            &[ChatMessage {
                role: "user".into(),
                content: extract_prompt,
            }],
            0.0,
            512,
        )
        .await?;

    let mut claims: Vec<String> = json_arr_re()
        .find(&claims_raw)
        .and_then(|m| serde_json::from_str::<Vec<String>>(m.as_str()).ok())
        .unwrap_or_default()
        .into_iter()
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .collect();

    if claims.is_empty() {
        // Fallback: split answer into non-empty sentences
        claims = answer
            .split(['.', '\n'])
            .map(|s| s.trim().to_string())
            .filter(|s| s.len() > 15)
            .take(6)
            .collect();
    }

    if claims.is_empty() {
        return Ok(MetricScore {
            score: 1.0,
            reason: "No factual claims extracted to verify.".into(),
            label: "Faithfulness".into(),
            description:
                "Fraction of factual claims in the answer supported by retrieved passages.".into(),
        });
    }

    let claims_json = serde_json::to_string_pretty(&claims).unwrap_or_default();
    let verify_prompt = format!(
        "Verify whether EACH claim below is directly supported by the Source Passages. Do NOT use outside knowledge.\n\nSOURCE PASSAGES:\n{ctx_block}\n\nCLAIMS:\n{claims_json}\n\nRespond ONLY with a JSON array of objects: [{{\"claim\": \"...\", \"supported\": true|false}}]"
    );

    let verify_raw = ollama
        .chat_complete(
            &[ChatMessage {
                role: "user".into(),
                content: verify_prompt,
            }],
            0.0,
            768,
        )
        .await?;

    let verdicts: Vec<ClaimVerdict> = json_arr_re()
        .find(&verify_raw)
        .and_then(|m| serde_json::from_str::<Vec<ClaimVerdict>>(m.as_str()).ok())
        .unwrap_or_default();

    let (score, reason) = if !verdicts.is_empty() {
        let total = verdicts.len();
        let supported = verdicts.iter().filter(|v| v.supported).count();
        let unsupported: Vec<String> = verdicts
            .iter()
            .filter(|v| !v.supported)
            .map(|v| v.claim.chars().take(60).collect::<String>())
            .take(2)
            .collect();
        let s = (supported as f64 / total as f64).clamp(0.0, 1.0);
        let r = if unsupported.is_empty() {
            format!("All {total} extracted factual claims are supported by the retrieved passages.")
        } else {
            format!(
                "{supported}/{total} claims supported. Unsupported: {}",
                unsupported.join("; ")
            )
        };
        (round3(s), r)
    } else {
        // Fallback single-shot judge if model output wasn't valid JSON array
        let (s, r) = parse_score_fallback(&verify_raw);
        (s, r)
    };

    Ok(MetricScore {
        score,
        reason,
        label: "Faithfulness".into(),
        description: "Fraction of factual claims in the answer supported by retrieved passages."
            .into(),
    })
}

pub async fn evaluate_answer_relevance(
    ollama: &OllamaClient,
    question: &str,
    answer: &str,
) -> AppResult<MetricScore> {
    let prompt = format!(
        "Evaluate ANSWER RELEVANCE on a scale from 0.0 to 1.0.\n1.0 = directly and completely addresses the question.\n0.0 = off-topic or refuses despite available context.\n\nQUESTION:\n{question}\n\nANSWER:\n{answer}\n\nRespond ONLY with valid JSON: {{\"score\": <float 0.0-1.0>, \"reason\": \"<one concise sentence>\"}}"
    );

    let raw = ollama
        .chat_complete(
            &[ChatMessage {
                role: "user".into(),
                content: prompt,
            }],
            0.0,
            256,
        )
        .await?;

    let (score, reason) = parse_simple_judge(&raw);
    Ok(MetricScore {
        score,
        reason,
        label: "Answer Relevance".into(),
        description: "Does the answer directly and completely address the user's question?".into(),
    })
}

/// Per-passage Context Precision: judges each retrieved passage individually.
pub async fn evaluate_context_precision(
    ollama: &OllamaClient,
    question: &str,
    passages: &[String],
) -> AppResult<MetricScore> {
    if passages.is_empty() {
        return Ok(MetricScore {
            score: 0.0,
            reason: "No passages retrieved.".into(),
            label: "Context Precision".into(),
            description:
                "Fraction of retrieved document passages relevant to answering the question.".into(),
        });
    }

    let ctx_block = passages
        .iter()
        .enumerate()
        .map(|(i, p)| format!("[Passage {}]:\n{}", i + 1, p))
        .collect::<Vec<_>>()
        .join("\n\n");

    let prompt = format!(
        "For EACH retrieved passage (1 to {}), judge whether it contains useful evidence for answering the question.\n\nQUESTION:\n{question}\n\nPASSAGES:\n{ctx_block}\n\nRespond ONLY with a JSON array: [{{\"passage\": 1, \"relevant\": true|false}}, ...]",
        passages.len()
    );

    let raw = ollama
        .chat_complete(
            &[ChatMessage {
                role: "user".into(),
                content: prompt,
            }],
            0.0,
            512,
        )
        .await?;

    let verdicts: Vec<PassageVerdict> = json_arr_re()
        .find(&raw)
        .and_then(|m| serde_json::from_str::<Vec<PassageVerdict>>(m.as_str()).ok())
        .unwrap_or_default();

    let (score, reason) = if !verdicts.is_empty() {
        let total = verdicts.len();
        let rel = verdicts.iter().filter(|v| v.relevant).count();
        (
            round3((rel as f64 / total as f64).clamp(0.0, 1.0)),
            format!("{rel} of {total} retrieved passages contained relevant evidence."),
        )
    } else {
        parse_score_fallback(&raw)
    };

    Ok(MetricScore {
        score,
        reason,
        label: "Context Precision".into(),
        description: "Fraction of retrieved document passages relevant to answering the question."
            .into(),
    })
}

pub async fn run_full_evaluation(
    ollama: &OllamaClient,
    question: &str,
    answer: &str,
    chunks: &[RetrievedChunk],
) -> AppResult<EvaluationReport> {
    let passages: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();

    let (faith_res, rel_res, prec_res) = tokio::join!(
        evaluate_faithfulness(ollama, question, answer, &passages),
        evaluate_answer_relevance(ollama, question, answer),
        evaluate_context_precision(ollama, question, &passages),
    );

    let faithfulness = faith_res?;
    let answer_relevance = rel_res?;
    let context_precision = prec_res?;

    let scores = [
        faithfulness.score,
        answer_relevance.score,
        context_precision.score,
    ];
    let overall = if scores.iter().all(|&s| s > 0.0) {
        round3(scores.len() as f64 / scores.iter().map(|s| 1.0 / s).sum::<f64>())
    } else {
        0.0
    };

    Ok(EvaluationReport {
        question: question.to_string(),
        answer: answer.to_string(),
        overall_score: overall,
        metrics: EvalMetrics {
            faithfulness,
            answer_relevance,
            context_precision,
        },
        chunks_used: chunks.len(),
        sources: chunks
            .iter()
            .map(|c| EvalSource {
                filename: c.source.clone(),
                page: c.page,
                section_title: c.section_title.clone(),
                score: c.score,
                snippet: c.text.clone(),
            })
            .collect(),
    })
}

fn parse_simple_judge(raw: &str) -> (f64, String) {
    if let Some(m) = json_obj_re().find(raw) {
        if let Ok(parsed) = serde_json::from_str::<SimpleJudge>(m.as_str()) {
            let reason = parsed.reason.trim().chars().take(280).collect();
            return (round3(parsed.score.clamp(0.0, 1.0)), reason);
        }
    }
    parse_score_fallback(raw)
}

fn parse_score_fallback(raw: &str) -> (f64, String) {
    let mut score = num_re()
        .captures(raw)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<f64>().ok())
        .unwrap_or(0.5);
    if score > 1.0 {
        score /= 10.0;
    }
    let reason: String = raw.trim().chars().take(200).collect();
    (round3(score.clamp(0.0, 1.0)), reason)
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_wrapped_in_markdown_fences() {
        let raw =
            "```json\n{\"score\": 0.85, \"reason\": \"Directly answers notice period.\"}\n```";
        let (s, r) = parse_simple_judge(raw);
        assert_eq!(s, 0.85);
        assert_eq!(r, "Directly answers notice period.");
    }
}
