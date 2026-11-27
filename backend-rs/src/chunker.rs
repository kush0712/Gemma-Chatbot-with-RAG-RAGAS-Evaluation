use regex::Regex;
use std::sync::OnceLock;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkPair {
    pub chunk_idx: usize,
    pub section_title: String,
    pub child_text: String,
    pub parent_text: String,
    pub char_start: usize,
    pub char_end: usize,
}

#[derive(Debug, Clone)]
pub struct ChunkerConfig {
    pub child_size: usize,
    pub child_overlap: usize,
    pub parent_context_padding: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            child_size: 480,
            child_overlap: 60,
            parent_context_padding: 280,
        }
    }
}

static SECTION_RE: OnceLock<Regex> = OnceLock::new();

fn section_regex() -> &'static Regex {
    SECTION_RE.get_or_init(|| {
        Regex::new(r"(?m)^(?:Section|Article|Clause|SCHEDULE|EXHIBIT)?\s*(?:\d+(?:\.\d+)*|[IVX]+)[.:)]\s+[A-Z][^\n]{2,80}$|^[A-Z][A-Z0-9\s,&-]{4,60}$")
            .expect("valid section regex")
    })
}

/// Detect the most recent section/clause heading appearing at or before `offset`.
fn detect_section_title(text: &str, offset: usize) -> String {
    let prefix = safe_slice_to(text, offset);
    let mut last_heading = String::new();
    for m in section_regex().find_iter(prefix) {
        let candidate = m.as_str().trim();
        if candidate.len() >= 4 {
            last_heading = candidate.to_string();
        }
    }
    last_heading
}

/// Ensure any byte index falls on a valid UTF-8 char boundary <= `idx`.
fn floor_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Ensure any byte index falls on a valid UTF-8 char boundary >= `idx`.
fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn safe_slice_to(s: &str, idx: usize) -> &str {
    &s[..floor_char_boundary(s, idx)]
}

/// Truly recursive character text splitter.
/// Unlike the legacy Python splitter, oversized segments recurse into finer
/// separators (`\n\n` -> `\n` -> `. ` -> ` ` -> char boundary) so NO chunk
/// ever exceeds `max_chars` (counted in Unicode scalar values).
pub fn split_recursive(
    text: &str,
    max_chars: usize,
    overlap_chars: usize,
) -> Vec<(usize, usize, String)> {
    let trimmed = text.trim();
    if trimmed.is_empty() || max_chars == 0 {
        return Vec::new();
    }

    let separators = ["\n\n", "\n", ". ", " "];
    let mut raw_pieces: Vec<String> = Vec::new();
    recurse_split(
        trimmed,
        0,
        &separators,
        max_chars,
        overlap_chars,
        &mut raw_pieces,
    );

    // Map each piece back to approximate byte offsets in `text` for parent windowing
    let mut results = Vec::with_capacity(raw_pieces.len());
    let mut search_from = 0usize;
    for piece in raw_pieces {
        let p = piece.trim();
        if p.is_empty() {
            continue;
        }
        let anchor_len = p.chars().take(32).map(|c| c.len_utf8()).sum::<usize>();
        let anchor = &p[..anchor_len];
        let start = if let Some(rel) = text[search_from..].find(anchor) {
            search_from + rel
        } else if let Some(abs) = text.find(anchor) {
            abs
        } else {
            search_from
        };
        let end = floor_char_boundary(text, (start + p.len()).min(text.len()));
        if end > start {
            // Advance search cursor slightly past start so overlapping chunks stay monotonic
            search_from = ceil_char_boundary(text, (start + (p.len() / 3).max(1)).min(text.len()));
        }
        results.push((start, end, p.to_string()));
    }

    results
}

fn recurse_split(
    text: &str,
    sep_idx: usize,
    separators: &[&str],
    max_chars: usize,
    overlap_chars: usize,
    out: &mut Vec<String>,
) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }

    if trimmed.chars().count() <= max_chars {
        out.push(trimmed.to_string());
        return;
    }

    // Hard UTF-8 char-level split as final fallback
    if sep_idx >= separators.len() {
        hard_char_split(trimmed, max_chars, overlap_chars, out);
        return;
    }

    let sep = separators[sep_idx];
    let parts: Vec<&str> = trimmed
        .split(sep)
        .filter(|p| !p.trim().is_empty())
        .collect();

    // If separator did not split the string, immediately recurse to finer separator
    if parts.len() <= 1 {
        recurse_split(
            trimmed,
            sep_idx + 1,
            separators,
            max_chars,
            overlap_chars,
            out,
        );
        return;
    }

    let mut current = String::new();
    for part in parts {
        let part_trimmed = part.trim();
        let part_chars = part_trimmed.chars().count();

        // If a single atomic piece still exceeds max_chars, flush current and recurse on piece
        if part_chars > max_chars {
            if !current.trim().is_empty() {
                out.push(current.trim().to_string());
                current.clear();
            }
            recurse_split(
                part_trimmed,
                sep_idx + 1,
                separators,
                max_chars,
                overlap_chars,
                out,
            );
            continue;
        }

        let candidate_chars = if current.is_empty() {
            part_chars
        } else {
            current.chars().count() + sep.chars().count() + part_chars
        };

        if candidate_chars <= max_chars {
            if !current.is_empty() {
                current.push_str(sep);
            }
            current.push_str(part_trimmed);
        } else {
            let finalized = current.trim().to_string();
            if !finalized.is_empty() {
                out.push(finalized.clone());
            }
            let overlap_tail = tail_chars(&finalized, overlap_chars);
            current.clear();
            if !overlap_tail.is_empty()
                && overlap_tail.chars().count() + sep.chars().count() + part_chars <= max_chars
            {
                current.push_str(&overlap_tail);
                current.push_str(sep);
            }
            current.push_str(part_trimmed);
        }
    }

    if !current.trim().is_empty() {
        out.push(current.trim().to_string());
    }
}

fn hard_char_split(text: &str, max_chars: usize, overlap_chars: usize, out: &mut Vec<String>) {
    let chars: Vec<char> = text.chars().collect();
    let step = max_chars.saturating_sub(overlap_chars).max(1);
    let mut start = 0;
    while start < chars.len() {
        let end = (start + max_chars).min(chars.len());
        let slice: String = chars[start..end].iter().collect();
        if !slice.trim().is_empty() {
            out.push(slice.trim().to_string());
        }
        if end == chars.len() {
            break;
        }
        start += step;
    }
}

fn tail_chars(s: &str, n: usize) -> String {
    if n == 0 {
        return String::new();
    }
    let total = s.chars().count();
    if total <= n {
        return s.to_string();
    }
    let raw: String = s.chars().skip(total - n).collect();
    // Snap forward to word boundary so overlap doesn't start mid-word
    if let Some(space_pos) = raw.find(' ') {
        raw[space_pos + 1..].trim_start().to_string()
    } else {
        raw
    }
}

/// Produce child chunks (for dense + BM25 indexing) paired with expanded
/// parent context windows (for LLM synthesis).
pub fn build_parent_child_chunks(page_text: &str, cfg: &ChunkerConfig) -> Vec<ChunkPair> {
    let children = split_recursive(page_text, cfg.child_size, cfg.child_overlap);
    let mut pairs = Vec::with_capacity(children.len());

    for (idx, (start, end, child_text)) in children.into_iter().enumerate() {
        let section_title = detect_section_title(page_text, end);

        // Expand around the child span to form a coherent parent clause window
        let win_start_raw = start.saturating_sub(cfg.parent_context_padding);
        let win_end_raw = (end + cfg.parent_context_padding).min(page_text.len());

        let mut win_start = floor_char_boundary(page_text, win_start_raw);
        let mut win_end = ceil_char_boundary(page_text, win_end_raw);

        // Snap to clean whitespace boundaries when possible
        if win_start > 0 {
            if let Some(rel) = page_text[win_start..start].find(char::is_whitespace) {
                win_start += rel + 1;
            }
        }
        if win_end < page_text.len() {
            if let Some(rel) = page_text[end..win_end].rfind(char::is_whitespace) {
                win_end = end + rel;
            }
        }

        let parent_body = page_text[win_start..win_end].trim();
        let parent_text = if !section_title.is_empty() && !parent_body.contains(&section_title) {
            format!("[{section_title}]\n{parent_body}")
        } else {
            parent_body.to_string()
        };

        pairs.push(ChunkPair {
            chunk_idx: idx,
            section_title,
            child_text,
            parent_text,
            char_start: start,
            char_end: end,
        });
    }

    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_paragraph_never_exceeds_max_chars() {
        let long_para = "Confidential Information includes all technical data, trade secrets, algorithms, financial models, customer lists, and business plans disclosed by either party. ".repeat(15);
        let chunks = split_recursive(&long_para, 480, 60);
        assert!(chunks.len() > 3);
        for (_, _, c) in &chunks {
            assert!(
                c.chars().count() <= 480,
                "chunk exceeded limit: {} chars",
                c.chars().count()
            );
        }
    }

    #[test]
    fn hard_split_handles_continuous_non_ascii_utf8() {
        let token = "§".repeat(1200);
        let chunks = split_recursive(&token, 300, 50);
        assert!(chunks.len() >= 4);
        for (_, _, c) in &chunks {
            assert!(c.chars().count() <= 300);
        }
    }

    #[test]
    fn parent_child_captures_section_heading() {
        let doc = "1. CONFIDENTIALITY\n\nThe Receiving Party shall hold all Confidential Information in strict confidence for a period of five (5) years from the Effective Date.";
        let pairs = build_parent_child_chunks(doc, &ChunkerConfig::default());
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].section_title, "1. CONFIDENTIALITY");
        assert!(pairs[0].parent_text.contains("five (5) years"));
    }
}
