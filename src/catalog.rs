//! DevLex 6-domain terminology catalog schema and validator.

use crate::json::{Json, parse};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

/// The six DevLex terminology domains.
pub const DOMAINS: &[(&str, &str, &str)] = &[
    ("ai_agent", "AI / Agent Engineering", "P0"),
    ("software_engineering", "Software Engineering", "P0"),
    ("frontend_architecture", "Frontend / Architecture", "P0"),
    ("visual_design", "Visual Design", "P1"),
    ("ui_ux", "UI / UX Design", "P1"),
    ("community_slang", "Developer Community Slang", "P1"),
];

/// Allowed lexical registers for tracking formal terms vs temporary slang.
pub const REGISTERS: &[&str] = &[
    "formal_standard",
    "industry_common",
    "community_slang",
    "emerging_concept",
    "ephemeral_meme",
];

/// Provenance entry for community slang so temporary memes are tracked cleanly.
#[derive(Debug, Clone, PartialEq)]
pub struct SlangRecord {
    /// Colloquial expression or community slang.
    pub expr: String,
    /// Lexical register.
    pub register: String,
    /// Origin or community attribution.
    pub source: String,
    /// Date recorded (YYYY-MM).
    pub recorded_at: String,
}

/// One verified canonical concept in the DevLex terminology catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct Concept {
    /// Unique dotted concept ID (e.g. `visual.hierarchy`).
    pub concept_id: String,
    /// Standard English canonical term.
    pub canonical_term: String,
    /// Standard Chinese term.
    pub chinese_term: String,
    /// One of [`DOMAINS`] slugs.
    pub domain: String,
    /// P0 or P1.
    pub priority: String,
    /// Category such as `design_principle`, `visual_style`, `ai_technique`.
    pub concept_type: String,
    /// Lexical register.
    pub register: String,
    /// Formal synonyms, abbreviations, and aliases.
    pub aliases: Vec<String>,
    /// Colloquial expressions, community slang, and visual symptoms.
    pub slang: Vec<String>,
    /// Slang provenance and temporal records.
    pub slang_records: Vec<SlangRecord>,
    /// Clear engineering/design definition.
    pub definition: String,
    /// Related canonical concepts.
    pub related_terms: Vec<String>,
    /// Easily confused concepts (for disambiguation & hard negatives).
    pub confusable_terms: Vec<String>,
    /// Short note distinguishing this concept from confusable terms.
    pub disambiguation: String,
    /// English search keywords for Reverse Terminology Search.
    pub search_keywords: Vec<String>,
    /// Attribution sources.
    pub source: Vec<String>,
    /// Verification status (e.g. `verified`).
    pub status: String,
}

/// Human-readable display label for a domain slug.
pub fn domain_label(slug: &str) -> Option<&'static str> {
    DOMAINS
        .iter()
        .find(|(s, _, _)| *s == slug)
        .map(|(_, l, _)| *l)
}

fn req_str(
    obj: &std::collections::BTreeMap<String, Json>,
    key: &str,
    ctx: &str,
) -> Result<String, String> {
    obj.get(key)
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("{ctx}: missing or empty string field {key:?}"))
}

fn opt_str(obj: &std::collections::BTreeMap<String, Json>, key: &str, default: &str) -> String {
    obj.get(key)
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default)
        .to_string()
}

fn req_str_list(
    obj: &std::collections::BTreeMap<String, Json>,
    key: &str,
    ctx: &str,
) -> Result<Vec<String>, String> {
    let arr = obj
        .get(key)
        .and_then(Json::as_array)
        .ok_or_else(|| format!("{ctx}: missing array field {key:?}"))?;
    arr.iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("{ctx}: non-string item in {key:?}"))
        })
        .collect()
}

/// Provenance accepts either a single source string (web-extracted v3
/// candidates) or a list of source strings (the verified catalog).
fn req_source_list(
    obj: &std::collections::BTreeMap<String, Json>,
    key: &str,
    ctx: &str,
) -> Result<Vec<String>, String> {
    match obj.get(key) {
        Some(Json::Str(s)) => Ok(if s.trim().is_empty() {
            Vec::new()
        } else {
            vec![s.clone()]
        }),
        Some(Json::Array(_)) => req_str_list(obj, key, ctx),
        Some(_) => Err(format!(
            "{ctx}: field {key:?} must be a string or string array"
        )),
        None => Err(format!("{ctx}: missing field {key:?}")),
    }
}

fn opt_str_list(obj: &std::collections::BTreeMap<String, Json>, key: &str) -> Vec<String> {
    obj.get(key)
        .and_then(Json::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// Parse and validate a JSON array of [`Concept`] items.
pub fn parse_concepts_json(text: &str, source_label: &str) -> Result<Vec<Concept>, String> {
    let root = parse(text).map_err(|e| format!("{source_label}: {e}"))?;
    let items = root
        .as_array()
        .ok_or_else(|| format!("{source_label}: top-level JSON must be an array"))?;
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let ctx = format!("{source_label}[{idx}]");
        let obj = item
            .as_object()
            .ok_or_else(|| format!("{ctx}: concept must be an object"))?;
        let domain = req_str(obj, "domain", &ctx)?;
        if domain_label(&domain).is_none() {
            return Err(format!("{ctx}: unknown domain {domain:?}"));
        }
        let register = opt_str(obj, "register", "formal_standard");
        if !REGISTERS.contains(&register.as_str()) {
            return Err(format!("{ctx}: unknown register {register:?}"));
        }
        let mut slang_records = Vec::new();
        if let Some(arr) = obj.get("slang_records").and_then(Json::as_array) {
            for (r_idx, rec) in arr.iter().enumerate() {
                let r_ctx = format!("{ctx}.slang_records[{r_idx}]");
                let r_obj = rec
                    .as_object()
                    .ok_or_else(|| format!("{r_ctx}: must be an object"))?;
                let r_reg = req_str(r_obj, "register", &r_ctx)?;
                if !REGISTERS.contains(&r_reg.as_str()) {
                    return Err(format!("{r_ctx}: unknown register {r_reg:?}"));
                }
                slang_records.push(SlangRecord {
                    expr: req_str(r_obj, "expr", &r_ctx)?,
                    register: r_reg,
                    source: req_str(r_obj, "source", &r_ctx)?,
                    recorded_at: req_str(r_obj, "recorded_at", &r_ctx)?,
                });
            }
        }
        let default_prio = DOMAINS
            .iter()
            .find(|(s, _, _)| *s == domain)
            .map(|(_, _, p)| *p)
            .unwrap_or("P1");
        out.push(Concept {
            concept_id: req_str(obj, "concept_id", &ctx)?,
            canonical_term: req_str(obj, "canonical_term", &ctx)?,
            chinese_term: req_str(obj, "chinese_term", &ctx)?,
            domain,
            priority: opt_str(obj, "priority", default_prio),
            concept_type: req_str(obj, "concept_type", &ctx)?,
            register,
            aliases: req_str_list(obj, "aliases", &ctx)?,
            slang: req_str_list(obj, "slang", &ctx)?,
            slang_records,
            definition: req_str(obj, "definition", &ctx)?,
            related_terms: req_str_list(obj, "related_terms", &ctx)?,
            confusable_terms: req_str_list(obj, "confusable_terms", &ctx)?,
            disambiguation: opt_str(obj, "disambiguation", ""),
            search_keywords: opt_str_list(obj, "search_keywords"),
            source: req_source_list(obj, "source", &ctx)?,
            status: req_str(obj, "status", &ctx)?,
        });
    }
    Ok(out)
}

/// Load and validate all `*.json` concept files under `dir`.
pub fn load_catalog(dir: &Path) -> Result<Vec<Concept>, String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let mut files: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!(
            "no concept JSON files found under {}",
            dir.display()
        ));
    }
    let mut all = Vec::new();
    let mut seen = BTreeSet::new();
    for path in files {
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let batch = parse_concepts_json(&text, &path.display().to_string())?;
        for c in batch {
            if !seen.insert(c.concept_id.clone()) {
                return Err(format!("duplicate concept_id {:?}", c.concept_id));
            }
            all.push(c);
        }
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_repo_six_domain_catalog() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/concepts");
        let concepts = load_catalog(&dir).unwrap();
        assert!(
            concepts.len() >= 80,
            "expected >= 80 concepts, got {}",
            concepts.len()
        );
        let domains: BTreeSet<_> = concepts.iter().map(|c| c.domain.as_str()).collect();
        for (slug, _, _) in DOMAINS {
            assert!(domains.contains(slug), "missing domain {slug}");
        }
    }

    #[test]
    fn loads_v3_candidate_catalog_with_string_and_list_sources() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/concepts_v3");
        let concepts = load_catalog(&dir).unwrap();
        assert_eq!(concepts.len(), 3000);
        let verified = concepts.iter().filter(|c| c.status == "verified").count();
        assert_eq!(verified, 300);
        assert!(
            concepts
                .iter()
                .all(|c| !c.source.is_empty() && !c.chinese_term.is_empty())
        );
    }

    #[test]
    fn rejects_unknown_domain_or_register() {
        let bad = r#"[{"concept_id":"x","canonical_term":"X","chinese_term":"甲","domain":"bogus","concept_type":"t","aliases":[],"slang":[],"definition":"d","related_terms":[],"confusable_terms":[],"source":[],"status":"verified"}]"#;
        assert!(
            parse_concepts_json(bad, "test")
                .unwrap_err()
                .contains("unknown domain")
        );
    }
}
