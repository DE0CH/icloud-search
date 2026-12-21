//! Pure query parsing, CJK character spacing, filename tokenization, stopword filtering,
//! per-file 3-leg Reciprocal-Rank Fusion, snippet centering, and Postgres text sanitization.

use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const RRF_K: f64 = 60.0;

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "did", "do", "does", "for", "from",
    "had", "has", "have", "how", "i", "in", "is", "it", "its", "my", "of", "on", "or", "our", "so",
    "that", "the", "their", "them", "then", "there", "this", "to", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "you", "your", "file", "files", "find",
];

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xAC00..=0xD7AF
            | 0x20000..=0x2FFFF
    )
}

/// Insert spaces around every CJK character so Postgres `'simple'` tsvector tokenizes CJK cleanly.
pub fn cjk_space(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        if is_cjk(c) {
            out.push(' ');
            out.push(c);
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Split camelCase and letter/digit transitions (e.g. `IMG_2811` -> `IMG 2811`, `HKPassport` -> `HK Passport`).
pub fn split_identifier(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 8);
    for (i, &c) in chars.iter().enumerate() {
        if i > 0 {
            let prev = chars[i - 1];
            let boundary = (prev.is_ascii_lowercase() && c.is_ascii_uppercase())
                || (prev.is_ascii_alphabetic() && c.is_ascii_digit())
                || (prev.is_ascii_digit() && c.is_ascii_alphabetic());
            if boundary {
                out.push(' ');
            }
        }
        out.push(c);
    }
    out
}

/// Produce `(name_text, dir_text)` for weighted `name_tsv` indexing of a file path.
pub fn name_tokens(path: &str) -> (String, String) {
    let (dir, name) = match path.rsplit_once('/') {
        Some((d, n)) => (d, n),
        None => ("", path),
    };
    let n_txt = cjk_space(&format!("{name} {}", split_identifier(name)));
    let d_txt = cjk_space(&format!("{dir} {}", split_identifier(dir)));
    (n_txt, d_txt)
}

/// Strip NUL (`0x00`) bytes which SQLite TEXT allows but PostgreSQL TEXT forbids.
pub fn pg_clean(s: &str) -> String {
    if s.contains('\0') {
        s.replace('\0', "")
    } else {
        s.to_string()
    }
}

pub fn pg_clean_opt(s: Option<&str>) -> Option<String> {
    s.map(pg_clean)
}

/// Clean legacy repeated note strings like `"only the first 400000 characters indexed; ..."` into unique parts.
pub fn dedup_note(note: Option<&str>) -> Option<String> {
    let raw = note?.trim();
    if raw.is_empty() {
        return None;
    }
    let cleaned = pg_clean(raw);
    let mut seen = HashSet::new();
    let mut parts = Vec::new();
    for part in cleaned.split(';') {
        let p = part.trim();
        if !p.is_empty() && seen.insert(p.to_string()) {
            parts.push(p.to_string());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("; "))
    }
}

#[derive(Debug, Clone)]
pub struct ParsedQuery {
    pub phrases: Vec<String>,
    pub words: Vec<String>,
    pub highlight: Vec<String>,
}

fn quote_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#""([^"]+)""#).unwrap())
}

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\p{L}+|\p{N}+").unwrap())
}

fn to_ts_phrase(raw: &str) -> Option<String> {
    let spaced = cjk_space(raw).to_lowercase();
    let toks: Vec<String> = token_re()
        .find_iter(&spaced)
        .map(|m| m.as_str().replace('\'', ""))
        .filter(|t| !t.is_empty())
        .collect();
    if toks.is_empty() {
        None
    } else if toks.len() == 1 {
        Some(format!("'{}'", toks[0]))
    } else {
        Some(format!(
            "({})",
            toks.iter()
                .map(|t| format!("'{t}'"))
                .collect::<Vec<_>>()
                .join(" <-> ")
        ))
    }
}

fn is_stopword(w: &str) -> bool {
    let lower = w.to_ascii_lowercase();
    STOPWORDS.binary_search(&lower.as_str()).is_ok() || STOPWORDS.contains(&lower.as_str())
}

pub fn parse_query(q: &str) -> ParsedQuery {
    let mut phrases_raw = Vec::new();
    for cap in quote_re().captures_iter(q) {
        if let Some(m) = cap.get(1) {
            let p = m.as_str().trim();
            if !p.is_empty() {
                phrases_raw.push(p.to_string());
            }
        }
    }
    let rest = quote_re().replace_all(q, " ");
    let mut loose = Vec::new();
    let mut highlight_raw = Vec::new();
    for p in &phrases_raw {
        highlight_raw.push(p.clone());
    }

    for w in rest.split_whitespace() {
        highlight_raw.push(w.to_string());
        let chars: Vec<char> = w.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if is_cjk(chars[i]) {
                let start = i;
                while i < chars.len() && is_cjk(chars[i]) {
                    i += 1;
                }
                let run: Vec<char> = chars[start..i].to_vec();
                if run.len() <= 2 {
                    let s: String = run.iter().collect();
                    loose.push(s.clone());
                    highlight_raw.push(s);
                } else {
                    for win in run.windows(2) {
                        let bg: String = win.iter().collect();
                        loose.push(bg.clone());
                        highlight_raw.push(bg);
                    }
                }
            } else {
                let start = i;
                while i < chars.len() && !is_cjk(chars[i]) {
                    i += 1;
                }
                let seg: String = chars[start..i].iter().collect();
                if !seg.is_empty() {
                    loose.push(seg);
                }
            }
        }
    }

    // Filter out filler stopwords unless the entire query consists of stopwords.
    let content_words: Vec<String> = loose.iter().filter(|w| !is_stopword(w)).cloned().collect();
    let effective_words = if content_words.is_empty() {
        loose
    } else {
        content_words
    };

    let mut seen_p = HashSet::new();
    let phrases: Vec<String> = phrases_raw
        .iter()
        .filter_map(|p| to_ts_phrase(p))
        .filter(|p| seen_p.insert(p.clone()))
        .collect();

    let mut seen_w = HashSet::new();
    let words: Vec<String> = effective_words
        .iter()
        .filter_map(|w| to_ts_phrase(w))
        .filter(|w| seen_w.insert(w.clone()))
        .collect();

    let mut seen_h = HashSet::new();
    let highlight: Vec<String> = highlight_raw
        .into_iter()
        .filter(|h| (h.chars().count() > 1 || h.chars().any(is_cjk)) && !is_stopword(h))
        .filter(|h| seen_h.insert(h.to_lowercase()))
        .collect();

    ParsedQuery {
        phrases,
        words,
        highlight,
    }
}

impl ParsedQuery {
    /// Strict AND query: all exact phrases AND all content words.
    pub fn tsquery_all(&self) -> Option<String> {
        let mut parts = Vec::new();
        parts.extend(self.phrases.iter().cloned());
        parts.extend(self.words.iter().cloned());
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" & "))
        }
    }

    /// Relaxed OR query: all exact phrases AND (any content word).
    pub fn tsquery_any(&self) -> Option<String> {
        if self.phrases.is_empty() && self.words.is_empty() {
            return None;
        }
        if self.words.is_empty() {
            return Some(self.phrases.join(" & "));
        }
        let or_words = format!("({})", self.words.join(" | "));
        if self.phrases.is_empty() {
            Some(or_words)
        } else {
            Some(format!("{} & {or_words}", self.phrases.join(" & ")))
        }
    }
}

/// Fuse 3 per-file ranked lists (`names`, `content`, `semantic`) using Reciprocal-Rank Fusion.
/// When `has_phrases` is true, require hits to appear in either `names` or `content`.
pub fn rrf_fuse_files(
    names_ids: &[i64],
    content_ids: &[i64],
    semantic_ids: &[i64],
    has_phrases: bool,
) -> Vec<(i64, f64)> {
    let mut scores: HashMap<i64, f64> = HashMap::new();
    let mut kw_set: HashSet<i64> = HashSet::new();

    for (rank, &fid) in names_ids.iter().enumerate() {
        *scores.entry(fid).or_default() += 1.0 / (RRF_K + rank as f64 + 1.0);
        kw_set.insert(fid);
    }
    for (rank, &fid) in content_ids.iter().enumerate() {
        *scores.entry(fid).or_default() += 1.0 / (RRF_K + rank as f64 + 1.0);
        kw_set.insert(fid);
    }
    for (rank, &fid) in semantic_ids.iter().enumerate() {
        if has_phrases && !kw_set.contains(&fid) {
            continue;
        }
        *scores.entry(fid).or_default() += 1.0 / (RRF_K + rank as f64 + 1.0);
    }

    let mut out: Vec<(i64, f64)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

pub fn build_snippet(text: &str, terms: &[String], width: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= width {
        return text.to_string();
    }
    let low_text: String = text.to_lowercase();
    let mut char_positions: Vec<usize> = Vec::new();
    for t in terms {
        let lt = t.to_lowercase();
        if lt.is_empty() {
            continue;
        }
        let mut start = 0;
        let mut hits = 0;
        while let Some(pos) = low_text[start..].find(&lt) {
            let byte_idx = start + pos;
            let char_idx = low_text[..byte_idx].chars().count();
            char_positions.push(char_idx);
            start = byte_idx + lt.len();
            hits += 1;
            if hits >= 40 {
                break;
            }
        }
    }
    if char_positions.is_empty() {
        let s: String = chars[..width].iter().collect();
        return format!("{s}…");
    }
    char_positions.sort_unstable();
    let window = (width as f64 * 0.8) as usize;
    let mut best_pos = char_positions[0];
    let mut best_cnt = 0usize;
    for (i, &p) in char_positions.iter().enumerate() {
        let cnt = char_positions[i..]
            .iter()
            .take_while(|&&q| q < p + window)
            .count();
        if cnt > best_cnt {
            best_cnt = cnt;
            best_pos = p;
        }
    }
    let s = best_pos.saturating_sub(width / 5);
    let e = (s + width).min(chars.len());
    let mut out = String::new();
    if s > 0 {
        out.push('…');
    }
    out.extend(&chars[s..e]);
    if e < chars.len() {
        out.push('…');
    }
    out
}

pub fn normalize_f32(v: &[f32]) -> Vec<f32> {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter().map(|x| x / norm).collect()
    } else {
        v.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_identifiers_and_cjk() {
        assert_eq!(
            split_identifier("HKPassport2026.pdf"),
            "HKPassport 2026.pdf"
        );
        assert_eq!(split_identifier("camelCase123Test"), "camel Case 123 Test");
        let (n, d) = name_tokens("Documents/证件/毕业证.pdf");
        assert!(n.contains("毕") && n.contains("业"));
        assert!(d.contains("证") && d.contains("Documents"));
    }

    #[test]
    fn strips_stopwords_outside_quotes() {
        let pq = parse_query(r#"how do i find my "HK passport" scan"#);
        assert_eq!(pq.phrases, vec!["('hk' <-> 'passport')"]);
        assert_eq!(pq.words, vec!["'scan'"]);
        assert_eq!(
            pq.tsquery_all().as_deref(),
            Some("('hk' <-> 'passport') & 'scan'")
        );
    }

    #[test]
    fn preserves_stopwords_when_query_is_only_stopwords() {
        let pq = parse_query("how are you");
        assert!(!pq.words.is_empty());
    }

    #[test]
    fn rrf_fuses_three_legs_and_enforces_phrases() {
        let fused = rrf_fuse_files(&[1, 2], &[2, 3], &[2, 99], false);
        assert_eq!(fused[0].0, 2); // appears in all 3 legs
        assert!(fused.iter().any(|(id, _)| *id == 99));

        let strict = rrf_fuse_files(&[1], &[2], &[99], true);
        assert!(!strict.iter().any(|(id, _)| *id == 99));
    }

    #[test]
    fn cleans_nul_and_dedups_notes() {
        assert_eq!(pg_clean("abc\0def"), "abcdef");
        assert_eq!(
            dedup_note(Some(
                "only the first 400000 characters indexed; only the first 400000 characters indexed; extra"
            )),
            Some("only the first 400000 characters indexed; extra".to_string())
        );
    }
}
