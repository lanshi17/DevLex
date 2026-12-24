//! Fast zero-dependency lexical + alias + slang + CJK-bigram retriever for DevLex.
//!
//! Supports 1:1 jargon mapping, 1:N vague UI descriptions, N:1 community slang,
//! domain filtering, confusable-term disambiguation, and Reverse Terminology Search.

use crate::catalog::{Concept, domain_label};
use std::collections::{BTreeSet, HashMap};

/// Retrieval mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Jargon / colloquial description -> canonical concepts.
    Resolve,
    /// Aesthetic or engineering goal -> canonical concepts + English search keywords.
    Reverse,
}

/// One ranked concept hit.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit<'a> {
    /// Matched concept.
    pub concept: &'a Concept,
    /// Relevance score (higher is better).
    pub score: f64,
    /// True when the query exactly matched canonical term, Chinese term, alias, or slang.
    pub exact_match: bool,
}

/// Tokenize mixed English/ASCII and CJK text into lowercase words and CJK bigrams/unigrams.
///
/// ```
/// let toks = devlex::retriever::tokenize("毛玻璃效果 Glassmorphism");
/// assert!(toks.contains(&"毛玻".to_string()));
/// assert!(toks.contains(&"glassmorphism".to_string()));
/// ```
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut ascii = String::new();
    let mut cjk = Vec::new();

    let flush_ascii = |buf: &mut String, out: &mut Vec<String>| {
        if !buf.is_empty() {
            let lower = buf.to_ascii_lowercase();
            out.push(lower.clone());
            if lower.contains('-') || lower.contains('/') {
                for part in lower.split(['-', '/']) {
                    if !part.is_empty() {
                        out.push(part.to_string());
                    }
                }
            }
            buf.clear();
        }
    };

    let flush_cjk = |chars: &mut Vec<char>, out: &mut Vec<String>| {
        if chars.is_empty() {
            return;
        }
        if chars.len() >= 2 {
            for w in chars.windows(2) {
                let mut s = String::new();
                s.push(w[0]);
                s.push(w[1]);
                out.push(s);
            }
        }
        for &c in chars.iter() {
            out.push(c.to_string());
        }
        chars.clear();
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '+' | '#' | '-' | '/') {
            flush_cjk(&mut cjk, &mut out);
            ascii.push(ch);
        } else if ('\u{4e00}'..='\u{9fff}').contains(&ch) {
            flush_ascii(&mut ascii, &mut out);
            cjk.push(ch);
        } else {
            flush_ascii(&mut ascii, &mut out);
            flush_cjk(&mut cjk, &mut out);
        }
    }
    flush_ascii(&mut ascii, &mut out);
    flush_cjk(&mut cjk, &mut out);
    out
}

fn token_set(text: &str) -> BTreeSet<String> {
    tokenize(text).into_iter().collect()
}

fn overlap_score(
    q_tokens: &[String],
    doc_tokens: &BTreeSet<String>,
    idf: &HashMap<String, f64>,
) -> f64 {
    let mut score = 0.0;
    let mut seen = BTreeSet::new();
    for t in q_tokens {
        if seen.insert(t) && doc_tokens.contains(t) {
            let w = *idf.get(t).unwrap_or(&1.0);
            // Multi-char tokens (ASCII words or CJK bigrams) carry more weight than single CJK chars.
            let len_boost = if t.chars().count() >= 2 { 2.0 } else { 0.4 };
            score += w * len_boost;
        }
    }
    score
}

struct ConceptTokens<'a> {
    concept: &'a Concept,
    canon: BTreeSet<String>,
    alias: BTreeSet<String>,
    slang: BTreeSet<String>,
    def: BTreeSet<String>,
    kw: BTreeSet<String>,
}

/// Search `concepts` for `query`, optionally filtered to `domain`.
pub fn search<'a>(
    concepts: &'a [Concept],
    query: &str,
    domain: Option<&str>,
    mode: Mode,
    top_k: usize,
) -> Result<Vec<SearchHit<'a>>, String> {
    if let Some(d) = domain
        && domain_label(d).is_none()
    {
        return Err(format!("unknown domain {d:?}"));
    }
    let q_trim = query.trim();
    if q_trim.is_empty() {
        return Err("query must not be empty".into());
    }
    let q_lower = q_trim.to_lowercase();
    let q_tokens = tokenize(q_trim);

    // Compute corpus document frequencies for IDF weighting.
    let mut df: HashMap<String, usize> = HashMap::new();
    let mut field_sets: Vec<ConceptTokens<'a>> = Vec::new();

    for c in concepts {
        let canon = token_set(&format!("{} {}", c.canonical_term, c.chinese_term));
        let alias = token_set(&c.aliases.join(" "));
        let slang = token_set(&c.slang.join(" "));
        let def = token_set(&format!("{} {}", c.definition, c.disambiguation));
        let kw = token_set(&c.search_keywords.join(" "));
        let mut union = BTreeSet::new();
        for s in [&canon, &alias, &slang, &def, &kw] {
            union.extend(s.iter().cloned());
        }
        for t in union {
            *df.entry(t).or_insert(0) += 1;
        }
        field_sets.push(ConceptTokens {
            concept: c,
            canon,
            alias,
            slang,
            def,
            kw,
        });
    }

    let n = concepts.len().max(1) as f64;
    let idf: HashMap<String, f64> = df
        .into_iter()
        .map(|(t, c)| (t, ((n + 1.0) / (c as f64 + 1.0)).ln() + 1.0))
        .collect();

    let (w_canon, w_alias, w_slang, w_def, w_kw) = match mode {
        Mode::Resolve => (3.5, 2.8, 3.2, 1.2, 1.5),
        Mode::Reverse => (2.5, 2.2, 3.0, 1.5, 3.5),
    };

    let mut hits = Vec::new();
    for entry in field_sets {
        let c = entry.concept;
        let (canon, alias, slang, def, kw) =
            (entry.canon, entry.alias, entry.slang, entry.def, entry.kw);
        if let Some(d) = domain
            && c.domain != d
        {
            continue;
        }
        let exact_match = c.canonical_term.to_lowercase() == q_lower
            || c.chinese_term.to_lowercase() == q_lower
            || c.aliases.iter().any(|a| a.to_lowercase() == q_lower)
            || c.slang.iter().any(|s| s.to_lowercase() == q_lower);

        let substr_bonus = if c
            .slang
            .iter()
            .any(|s| s.to_lowercase().contains(&q_lower) || q_lower.contains(&s.to_lowercase()))
            || c.aliases
                .iter()
                .any(|a| a.to_lowercase().contains(&q_lower))
        {
            8.0
        } else {
            0.0
        };

        let score = (if exact_match { 25.0 } else { 0.0 })
            + substr_bonus
            + w_canon * overlap_score(&q_tokens, &canon, &idf)
            + w_alias * overlap_score(&q_tokens, &alias, &idf)
            + w_slang * overlap_score(&q_tokens, &slang, &idf)
            + w_def * overlap_score(&q_tokens, &def, &idf)
            + w_kw * overlap_score(&q_tokens, &kw, &idf);

        if score > 0.0 {
            hits.push(SearchHit {
                concept: c,
                score,
                exact_match,
            });
        }
    }

    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.concept.concept_id.cmp(&b.concept.concept_id))
    });
    hits.truncate(top_k.clamp(1, 15));
    Ok(hits)
}

/// Collect deduplicated English search keywords from reverse-search hits.
pub fn collect_search_keywords(hits: &[SearchHit<'_>], limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for h in hits {
        for kw in &h.concept.search_keywords {
            if seen.insert(kw.to_lowercase()) {
                out.push(kw.clone());
                if out.len() >= limit {
                    return out;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::load_catalog;
    use std::path::Path;

    fn catalog() -> Vec<Concept> {
        load_catalog(&Path::new(env!("CARGO_MANIFEST_DIR")).join("data/concepts")).unwrap()
    }

    #[test]
    fn resolves_jargon_and_slang() {
        let c = catalog();
        let hits = search(&c, "毛玻璃效果", None, Mode::Resolve, 3).unwrap();
        assert_eq!(hits[0].concept.concept_id, "visual.glassmorphism");
        let hits = search(&c, "给 AI 喂上下文", None, Mode::Resolve, 3).unwrap();
        assert_eq!(hits[0].concept.concept_id, "ai.context_engineering");
        let hits = search(&c, "屎山代码", None, Mode::Resolve, 3).unwrap();
        assert_eq!(hits[0].concept.concept_id, "se.legacy_code");
    }

    #[test]
    fn reverse_search_returns_keywords_for_apple_style() {
        let c = catalog();
        let hits = search(
            &c,
            "我想让页面有那种苹果官网一样的高级、干净、通透的感觉",
            None,
            Mode::Reverse,
            5,
        )
        .unwrap();
        let ids: Vec<_> = hits.iter().map(|h| h.concept.concept_id.as_str()).collect();
        assert!(ids.contains(&"visual.minimalism"), "{ids:?}");
        assert!(ids.contains(&"visual.whitespace"), "{ids:?}");
        assert!(!collect_search_keywords(&hits, 8).is_empty());
    }

    #[test]
    fn domain_filter_restricts_results() {
        let c = catalog();
        let hits = search(&c, "组件", Some("frontend_architecture"), Mode::Resolve, 5).unwrap();
        assert!(!hits.is_empty());
        assert!(
            hits.iter()
                .all(|h| h.concept.domain == "frontend_architecture")
        );
        assert!(search(&c, "test", Some("nonexistent"), Mode::Resolve, 5).is_err());
    }
}
