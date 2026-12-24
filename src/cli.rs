//! Command-line front end for DevLex. [`run`] holds all dispatch logic so it is
//! directly unit-tested; `src/main.rs` only forwards args and stdio.

use crate::catalog::{DOMAINS, domain_label, load_catalog};
use crate::json::{quote, str_array};
use crate::retriever::{Mode, SearchHit, collect_search_keywords, search};
use std::io::Write;
use std::path::{Path, PathBuf};

/// CLI usage summary.
pub const USAGE: &str = "\
devlex - Developer Language & Terminology Retrieval CLI

USAGE:
  devlex [version]
  devlex resolve QUERY [--domain DOMAIN] [--top-k N] [--data-dir DIR] [--json]
  devlex reverse QUERY [--domain DOMAIN] [--top-k N] [--data-dir DIR] [--json]
  devlex validate [--data-dir DIR]
  devlex list [--domain DOMAIN] [--data-dir DIR]
  devlex help

Default catalog: data/concepts_v3 (3,000 concepts; 300 verified + 2,700 candidates).
Use --data-dir data/concepts for the verified-only 300-concept catalog.

Domains:
  ai_agent, software_engineering, frontend_architecture (P0)
  visual_design, ui_ux, community_slang (P1)
";

#[derive(Debug, Default)]
struct Opts {
    domain: Option<String>,
    data_dir: Option<PathBuf>,
    top_k: usize,
    json: bool,
    positional: Vec<String>,
}

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        top_k: 5,
        ..Opts::default()
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |flag: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match a.as_str() {
            "--domain" => o.domain = Some(value(a)?),
            "--data-dir" => o.data_dir = Some(value(a)?.into()),
            "--top-k" => {
                let raw = value(a)?;
                o.top_k = raw
                    .parse::<usize>()
                    .map_err(|_| format!("--top-k must be a positive integer, got {raw:?}"))?;
            }
            "--json" => o.json = true,
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s => o.positional.push(s.to_string()),
        }
    }
    Ok(o)
}

fn default_data_dir() -> PathBuf {
    for candidate in ["data/concepts_v3", "data/concepts"] {
        let cwd = Path::new(candidate);
        if cwd.is_dir() {
            return cwd.to_path_buf();
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data/concepts_v3")
}

fn render_hits_text(query: &str, mode: Mode, hits: &[SearchHit<'_>]) -> String {
    let mut out = String::new();
    let label = match mode {
        Mode::Resolve => "Resolve",
        Mode::Reverse => "Reverse Terminology Search",
    };
    out.push_str(&format!("{label}: {query}\n"));
    if hits.is_empty() {
        out.push_str("  (no matching concepts)\n");
        return out;
    }
    for (idx, h) in hits.iter().enumerate() {
        let c = h.concept;
        let dom = domain_label(&c.domain).unwrap_or(&c.domain);
        out.push_str(&format!(
            "\n{}. {} ({}) [{} | {} | score={:.2}]\n",
            idx + 1,
            c.canonical_term,
            c.chinese_term,
            dom,
            c.concept_type,
            h.score
        ));
        out.push_str(&format!("   definition: {}\n", c.definition));
        if !c.related_terms.is_empty() {
            out.push_str(&format!("   related:    {}\n", c.related_terms.join(", ")));
        }
        if !c.confusable_terms.is_empty() {
            out.push_str(&format!(
                "   confusable: {}\n",
                c.confusable_terms.join(", ")
            ));
        }
        if !c.disambiguation.is_empty() {
            out.push_str(&format!("   note:       {}\n", c.disambiguation));
        }
    }
    if mode == Mode::Reverse {
        let kws = collect_search_keywords(hits, 8);
        if !kws.is_empty() {
            out.push_str(
                "\nSuggested English search keywords (Dribbble / Behance / Awwwards / GitHub):\n",
            );
            for kw in kws {
                out.push_str(&format!("  - {kw}\n"));
            }
        }
    }
    out
}

fn render_hits_json(
    query: &str,
    mode: Mode,
    domain: Option<&str>,
    hits: &[SearchHit<'_>],
) -> String {
    let mode_s = match mode {
        Mode::Resolve => "resolve",
        Mode::Reverse => "reverse",
    };
    let dom_json = domain.map_or("null".to_string(), quote);
    let items: Vec<String> = hits
        .iter()
        .map(|h| {
            let c = h.concept;
            format!(
                "{{\"concept_id\":{},\"canonical_term\":{},\"chinese_term\":{},\"domain\":{},\
                 \"concept_type\":{},\"register\":{},\"score\":{:.4},\"exact_match\":{},\
                 \"definition\":{},\"aliases\":{},\"slang\":{},\"related_terms\":{},\
                 \"confusable_terms\":{},\"disambiguation\":{},\"search_keywords\":{}}}",
                quote(&c.concept_id),
                quote(&c.canonical_term),
                quote(&c.chinese_term),
                quote(&c.domain),
                quote(&c.concept_type),
                quote(&c.register),
                h.score,
                h.exact_match,
                quote(&c.definition),
                str_array(&c.aliases),
                str_array(&c.slang),
                str_array(&c.related_terms),
                str_array(&c.confusable_terms),
                quote(&c.disambiguation),
                str_array(&c.search_keywords),
            )
        })
        .collect();
    let kws = if mode == Mode::Reverse {
        format!(
            ",\"suggested_search_keywords\":{}",
            str_array(&collect_search_keywords(hits, 8))
        )
    } else {
        String::new()
    };
    format!(
        "{{\"query\":{},\"mode\":{},\"domain_filter\":{},\"results\":[{}]{kws}}}\n",
        quote(query),
        quote(mode_s),
        dom_json,
        items.join(",")
    )
}

/// Run the DevLex CLI with `args` (excluding binary name). Returns process exit code.
pub fn run(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    match dispatch(args, out) {
        Ok(code) => code,
        Err(e) => {
            let _ = writeln!(err, "devlex: {e}");
            2
        }
    }
}

fn dispatch(args: &[String], out: &mut dyn Write) -> Result<i32, String> {
    let io = |r: std::io::Result<()>| r.map_err(|e| e.to_string());
    let (cmd, rest) = match args.split_first() {
        None => ("version", &[][..]),
        Some((c, r)) => (c.as_str(), r),
    };
    let o = parse_opts(rest)?;
    let data_dir = o.data_dir.unwrap_or_else(default_data_dir);

    match cmd {
        "version" | "--version" | "-V" => {
            io(writeln!(out, "devlex {}", crate::version()))?;
            Ok(0)
        }
        "help" | "--help" | "-h" => {
            io(write!(out, "{USAGE}"))?;
            Ok(0)
        }
        "validate" => {
            let concepts = load_catalog(&data_dir)?;
            let verified = concepts.iter().filter(|c| c.status == "verified").count();
            let candidates = concepts.len().saturating_sub(verified);
            io(writeln!(
                out,
                "OK: {} concepts ({} verified, {} web_extracted_candidate) across {} domains ({})",
                concepts.len(),
                verified,
                candidates,
                DOMAINS.len(),
                data_dir.display()
            ))?;
            Ok(0)
        }
        "list" => {
            let concepts = load_catalog(&data_dir)?;
            if let Some(d) = o.domain.as_deref()
                && domain_label(d).is_none()
            {
                return Err(format!("unknown domain {d:?}"));
            }
            for c in &concepts {
                if o.domain.as_deref().is_some_and(|d| c.domain != d) {
                    continue;
                }
                io(writeln!(
                    out,
                    "{:<28} {:<32} {}",
                    c.concept_id, c.canonical_term, c.chinese_term
                ))?;
            }
            Ok(0)
        }
        "resolve" | "reverse" => {
            let query = o.positional.join(" ");
            if query.trim().is_empty() {
                return Err(format!("{cmd} requires a QUERY"));
            }
            let mode = if cmd == "reverse" {
                Mode::Reverse
            } else {
                Mode::Resolve
            };
            let concepts = load_catalog(&data_dir)?;
            let hits = search(&concepts, &query, o.domain.as_deref(), mode, o.top_k)?;
            let text = if o.json {
                render_hits_json(&query, mode, o.domain.as_deref(), &hits)
            } else {
                render_hits_text(&query, mode, &hits)
            };
            io(write!(out, "{text}"))?;
            Ok(if hits.is_empty() { 1 } else { 0 })
        }
        other => Err(format!("unknown command {other:?}; run `devlex help`")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(args: &[&str]) -> (i32, String, String) {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = run(&args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    #[test]
    fn version_and_validate_work() {
        let (code, out, _) = call(&[]);
        assert_eq!(code, 0);
        assert_eq!(out, format!("devlex {}\n", crate::version()));
        let (code, out, err) = call(&["validate"]);
        assert_eq!(code, 0, "{err}");
        assert!(out.contains("OK:"));
    }

    #[test]
    fn resolve_and_reverse_cli() {
        let (code, out, _) = call(&["resolve", "氛围编程", "--json"]);
        assert_eq!(code, 0);
        assert!(out.contains("Vibe Coding"));
        let (code, out, _) = call(&["reverse", "苹果官网干净通透高级感", "--top-k", "3"]);
        assert_eq!(code, 0);
        assert!(out.contains("Suggested English search keywords"));
    }

    #[test]
    fn bad_usage_exits_2() {
        assert_eq!(call(&["unknown"]).0, 2);
        assert_eq!(call(&["resolve"]).0, 2);
        assert_eq!(call(&["list", "--domain", "bad"]).0, 2);
    }
}
