use crate::error::{AppError, AppResult};
use quick_xml::events::Event;
use quick_xml::Reader;
use std::io::{Cursor, Read};
use std::path::Path;
use std::process::Command;
use zip::ZipArchive;

#[derive(Debug, Clone)]
pub struct ExtractedPage {
    pub page: usize,
    pub text: String,
    pub ocr_used: bool,
}

#[derive(Debug, Clone)]
pub struct ExtractionResult {
    pub pages: Vec<ExtractedPage>,
    pub ocr_pages: usize,
}

pub fn extract_document(bytes: &[u8], ext: &str) -> AppResult<ExtractionResult> {
    match ext.to_lowercase().as_str() {
        ".pdf" => extract_pdf(bytes),
        ".docx" => extract_docx(bytes),
        ".doc" => Err(AppError::BadRequest(
            "Legacy .doc binary format is not supported. Please save as .docx or .pdf.".into(),
        )),
        other => Err(AppError::BadRequest(format!(
            "Unsupported file type '{other}'. Only PDF and DOCX are supported."
        ))),
    }
}

fn extract_pdf(bytes: &[u8]) -> AppResult<ExtractionResult> {
    let tmp = tempfile::NamedTempFile::with_suffix(".pdf")
        .map_err(|e| AppError::Internal(format!("Failed to create temp PDF: {e}")))?;
    std::fs::write(tmp.path(), bytes)
        .map_err(|e| AppError::Internal(format!("Failed to write temp PDF: {e}")))?;

    // 1. Prefer Poppler `pdftotext` when available (best multi-column legal layout fidelity)
    let mut pages = extract_pdf_with_pdftotext(tmp.path())
        // 2. Fallback to pure-Rust lopdf per-page extraction
        .or_else(|| extract_pdf_with_lopdf(bytes))
        // 3. Final fallback to pdf-extract full-document parser
        .unwrap_or_else(|| extract_pdf_with_pdf_extract(bytes));

    // Determine total page count via lopdf for scanned-page OCR fallback
    let total_pages = lopdf::Document::load_mem(bytes)
        .map(|d| d.get_pages().len())
        .unwrap_or_else(|_| pages.iter().map(|p| p.page).max().unwrap_or(0));

    if total_pages > 0 && has_binary("pdftoppm") && has_binary("tesseract") {
        // Fill in any blank/scanned pages (< 30 chars) via local Tesseract OCR
        let mut page_map: std::collections::BTreeMap<usize, ExtractedPage> =
            pages.into_iter().map(|p| (p.page, p)).collect();

        for page_num in 1..=total_pages {
            let needs_ocr = page_map
                .get(&page_num)
                .map(|p| p.text.trim().chars().count() < 30)
                .unwrap_or(true);

            if needs_ocr {
                if let Some(ocr_text) = ocr_pdf_page(tmp.path(), page_num) {
                    let existing_len = page_map
                        .get(&page_num)
                        .map(|p| p.text.trim().len())
                        .unwrap_or(0);
                    if ocr_text.trim().len() > existing_len {
                        page_map.insert(
                            page_num,
                            ExtractedPage {
                                page: page_num,
                                text: ocr_text,
                                ocr_used: true,
                            },
                        );
                    }
                }
            }
        }
        pages = page_map.into_values().collect();
    }

    let non_empty: Vec<ExtractedPage> = pages
        .into_iter()
        .filter(|p| !p.text.trim().is_empty())
        .collect();
    let ocr_pages = non_empty.iter().filter(|p| p.ocr_used).count();

    if non_empty.is_empty() {
        return Err(AppError::BadRequest(
            "No extractable text found in PDF. If this is a scanned document, ensure `tesseract` and `poppler` are installed for OCR.".into(),
        ));
    }

    Ok(ExtractionResult {
        pages: non_empty,
        ocr_pages,
    })
}

fn extract_pdf_with_pdftotext(path: &Path) -> Option<Vec<ExtractedPage>> {
    let output = Command::new("pdftotext")
        .arg("-layout")
        .arg(path)
        .arg("-")
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let full = String::from_utf8_lossy(&output.stdout);
    let mut pages = Vec::new();
    for (idx, raw_page) in full.split('\x0c').enumerate() {
        let cleaned = normalize_whitespace(raw_page);
        if !cleaned.is_empty() || idx == 0 {
            pages.push(ExtractedPage {
                page: idx + 1,
                text: cleaned,
                ocr_used: false,
            });
        }
    }
    if pages.iter().any(|p| !p.text.is_empty()) {
        Some(pages)
    } else {
        None
    }
}

fn extract_pdf_with_lopdf(bytes: &[u8]) -> Option<Vec<ExtractedPage>> {
    let doc = lopdf::Document::load_mem(bytes).ok()?;
    let page_numbers: Vec<u32> = doc.get_pages().keys().copied().collect();
    let mut pages = Vec::with_capacity(page_numbers.len());

    for page_num in page_numbers {
        let raw = doc.extract_text(&[page_num]).unwrap_or_default();
        let cleaned = normalize_whitespace(&raw);
        pages.push(ExtractedPage {
            page: page_num as usize,
            text: cleaned,
            ocr_used: false,
        });
    }

    if pages.iter().any(|p| !p.text.is_empty()) {
        Some(pages)
    } else {
        None
    }
}

fn extract_pdf_with_pdf_extract(bytes: &[u8]) -> Vec<ExtractedPage> {
    match pdf_extract::extract_text_from_mem(bytes) {
        Ok(text) => {
            let mut pages = Vec::new();
            for (idx, raw_page) in text.split('\x0c').enumerate() {
                let cleaned = normalize_whitespace(raw_page);
                if !cleaned.is_empty() {
                    pages.push(ExtractedPage {
                        page: idx + 1,
                        text: cleaned,
                        ocr_used: false,
                    });
                }
            }
            if pages.is_empty() && !text.trim().is_empty() {
                pages.push(ExtractedPage {
                    page: 1,
                    text: normalize_whitespace(&text),
                    ocr_used: false,
                });
            }
            pages
        }
        Err(_) => Vec::new(),
    }
}

fn ocr_pdf_page(pdf_path: &Path, page_num: usize) -> Option<String> {
    let img_dir = tempfile::tempdir().ok()?;
    let prefix = img_dir.path().join("page");
    let page_str = page_num.to_string();

    let render = Command::new("pdftoppm")
        .args(["-png", "-r", "200", "-f", &page_str, "-l", &page_str])
        .arg(pdf_path)
        .arg(&prefix)
        .output()
        .ok()?;

    if !render.status.success() {
        return None;
    }

    // Find generated PNG file (e.g., page-1.png or page-01.png)
    let img_path = std::fs::read_dir(img_dir.path())
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))?;

    let ocr = Command::new("tesseract")
        .arg(&img_path)
        .arg("stdout")
        .args(["--psm", "6"])
        .output()
        .ok()?;

    if !ocr.status.success() {
        return None;
    }
    let text = normalize_whitespace(&String::from_utf8_lossy(&ocr.stdout));
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn has_binary(name: &str) -> bool {
    Command::new("which")
        .arg(name)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Extract DOCX paragraphs AND tables cleanly by parsing `word/document.xml`.
pub fn extract_docx(bytes: &[u8]) -> AppResult<ExtractionResult> {
    let reader = Cursor::new(bytes);
    let mut archive = ZipArchive::new(reader)
        .map_err(|e| AppError::BadRequest(format!("Invalid DOCX archive: {e}")))?;

    let mut xml_content = String::new();
    {
        let mut doc_file = archive
            .by_name("word/document.xml")
            .map_err(|_| AppError::BadRequest("DOCX missing word/document.xml".into()))?;
        doc_file
            .read_to_string(&mut xml_content)
            .map_err(|e| AppError::BadRequest(format!("Failed to read DOCX XML: {e}")))?;
    }

    let text = parse_docx_xml(&xml_content)?;
    let cleaned = normalize_whitespace(&text);
    if cleaned.is_empty() {
        return Err(AppError::BadRequest(
            "No extractable text found in DOCX document.".into(),
        ));
    }

    Ok(ExtractionResult {
        pages: vec![ExtractedPage {
            page: 1,
            text: cleaned,
            ocr_used: false,
        }],
        ocr_pages: 0,
    })
}

fn parse_docx_xml(xml: &str) -> AppResult<String> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);

    let mut out = String::new();
    let mut buf = Vec::new();

    let mut in_text = false;
    let mut table_depth = 0usize;
    let mut in_cell = false;
    let mut current_para = String::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut current_cell = String::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let local = e.local_name();
                match local.as_ref() {
                    b"tbl" => table_depth += 1,
                    b"tr" if table_depth > 0 => current_row.clear(),
                    b"tc" if table_depth > 0 => {
                        in_cell = true;
                        current_cell.clear();
                    }
                    b"p" => current_para.clear(),
                    b"t" => in_text = true,
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                let local = e.local_name();
                match local.as_ref() {
                    b"tab" => current_para.push('\t'),
                    b"br" | b"cr" => current_para.push('\n'),
                    _ => {}
                }
            }
            Ok(Event::Text(e)) if in_text => {
                let txt = e
                    .unescape()
                    .map_err(|err| AppError::Internal(format!("DOCX XML unescape error: {err}")))?;
                current_para.push_str(&txt);
            }
            Ok(Event::End(e)) => {
                let local = e.local_name();
                match local.as_ref() {
                    b"t" => in_text = false,
                    b"p" => {
                        let p = current_para.trim();
                        if !p.is_empty() {
                            if in_cell {
                                if !current_cell.is_empty() {
                                    current_cell.push(' ');
                                }
                                current_cell.push_str(p);
                            } else {
                                if !out.is_empty() {
                                    out.push_str("\n\n");
                                }
                                out.push_str(p);
                            }
                        }
                        current_para.clear();
                    }
                    b"tc" if table_depth > 0 => {
                        in_cell = false;
                        current_row.push(current_cell.trim().to_string());
                        current_cell.clear();
                    }
                    b"tr" if table_depth > 0 => {
                        if current_row.iter().any(|c| !c.is_empty()) {
                            if !out.is_empty() {
                                out.push('\n');
                            }
                            out.push_str("| ");
                            out.push_str(&current_row.join(" | "));
                            out.push_str(" |");
                        }
                        current_row.clear();
                    }
                    b"tbl" => {
                        table_depth = table_depth.saturating_sub(1);
                        if table_depth == 0 && !out.is_empty() {
                            out.push('\n');
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => return Err(AppError::BadRequest(format!("Malformed DOCX XML: {err}"))),
            _ => {}
        }
        buf.clear();
    }

    Ok(out)
}

fn normalize_whitespace(raw: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut blank_streak = 0usize;

    for line in raw.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let trimmed = line.trim_end();
        if trimmed.trim().is_empty() {
            blank_streak += 1;
            if blank_streak == 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            blank_streak = 0;
            lines.push(trimmed.to_string());
        }
    }

    lines.join("\n").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn docx_extracts_paragraphs_and_tables() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p><w:r><w:t>1. FEE SCHEDULE</w:t></w:r></w:p>
            <w:tbl>
              <w:tr>
                <w:tc><w:p><w:r><w:t>Tier</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>Liability Cap</w:t></w:r></w:p></w:tc>
              </w:tr>
              <w:tr>
                <w:tc><w:p><w:r><w:t>Enterprise</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>$500,000</w:t></w:r></w:p></w:tc>
              </w:tr>
            </w:tbl>
          </w:body>
        </w:document>"#;

        let mut buf = Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut buf);
            let opts = zip::write::SimpleFileOptions::default();
            zip.start_file("word/document.xml", opts).unwrap();
            zip.write_all(xml.as_bytes()).unwrap();
            zip.finish().unwrap();
        }

        let res = extract_docx(&buf.into_inner()).unwrap();
        assert_eq!(res.pages.len(), 1);
        assert!(res.pages[0].text.contains("1. FEE SCHEDULE"));
        assert!(res.pages[0].text.contains("| Enterprise | $500,000 |"));
    }

    #[test]
    fn doc_extension_rejected_cleanly() {
        let err = extract_document(b"legacy", ".doc").unwrap_err();
        assert!(err.to_string().contains("Legacy .doc"));
    }
}
