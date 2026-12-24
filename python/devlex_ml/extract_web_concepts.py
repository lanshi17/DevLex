"""Extract candidate DevLex concepts from open web/glossary repositories.

Reads downloaded open sources under --sources-root and writes a deduplicated
candidate JSONL plus extraction stats. Definitions are retained with source
provenance for later verification/rewording; this script does not modify the
verified ``data/concepts/`` catalog.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

PREFIX = {
    "ai_agent": "ai",
    "software_engineering": "se",
    "frontend_architecture": "fe",
    "visual_design": "visual",
    "ui_ux": "ux",
    "community_slang": "slang",
}


def slugify(text: str) -> str:
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace("&", " and ").replace("+", " plus ")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:64] or "term"


def clean_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # frontmatter
    if text.startswith("---\n"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            text = parts[2]
    # cut references/see-also/further-reading sections
    text = re.split(r"\n#{1,4}\s+(?:See also|Further reading|References|External links|参见|参考|延伸阅读)\b", text, maxsplit=1, flags=re.I)[0]
    text = re.sub(r"\{\{\s*Glossary\(\s*[\"']([^\"']+)[\"']\s*\)\s*\}\}", r"\1", text)
    text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"[*_]{1,2}([^*_]+)[*_]{1,2}", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def first_sentence_or_paragraph(text: str, limit: int = 900) -> str:
    text = clean_markdown(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    # prefer last sentence boundary
    pos = max(cut.rfind(". "), cut.rfind("。"), cut.rfind("\n"))
    return (cut[: pos + 1] if pos > limit * 0.45 else cut).strip()


def domain_by_keywords(term: str, text: str, default: str = "software_engineering") -> str:
    low = f" {term} {text} ".lower()
    visual = ("color", "colour", "typography", "font", "grid", "layout", "visual", "composition", "palette", "aesthetic", "gradient", "shadow", "illustration", "imagery", "branding", "texture", "chroma", "hue", "contrast", "whitespace", "spacing", "motion design", "glassmorphism")
    ux = ("usability", "user experience", "ux", "interaction design", "wireframe", "onboarding", "persona", "heuristic", "accessibility", "aria", "screen reader", "affordance", "navigation", "information architecture", "prototype", "mental model", "microcopy")
    ai = ("machine learning", "neural", "llm", "large language", "ai ", "agent", "transformer", "embedding", "inference", "model training", "reinforcement learning", "nlp", "retrieval-augmented", "rag", "prompt")
    if any(k in low for k in visual):
        return "visual_design"
    if any(k in low for k in ux):
        return "ui_ux"
    if any(k in low for k in ai):
        return "ai_agent"
    return default


def parse_mdn(src: Path) -> Iterable[dict[str, Any]]:
    base = src / "mdn-content" / "files" / "en-us" / "glossary"
    if not base.is_dir():
        return
    for path in sorted(base.glob("*/index.md")):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        title = path.parent.name.replace("-", " ")
        m = re.search(r"^title:\s*(.+)$", raw, re.M)
        if m:
            title = m.group(1).strip().strip("\"'")
        # first prose after frontmatter and before headings
        body = raw
        if body.startswith("---\n"):
            body = body.split("---", 2)[2]
        body = re.split(r"\n#{1,3}\s+", body, maxsplit=1)[0]
        definition = first_sentence_or_paragraph(body, 850)
        if len(definition) < 15:
            continue
        slug = path.parent.name
        yield {
            "canonical_term": title,
            "chinese_term": "",
            "domain": domain_by_keywords(title, definition, "frontend_architecture"),
            "concept_type": "web_platform_term",
            "definition": definition,
            "aliases": [slug.replace("-", " ")] if slug.replace("-", " ").lower() != title.lower() else [],
            "source": "web:MDN Glossary",
            "source_url": f"https://developer.mozilla.org/en-US/docs/Glossary/{slug}",
            "license": "CC-BY-SA-2.5",
            "language": "en",
        }


def parse_isaqb(src: Path) -> Iterable[dict[str, Any]]:
    base = src / "glossary" / "docs" / "1-terms"
    if not base.is_dir():
        return
    for path in sorted(base.glob("*/*.adoc")):
        if path.name.startswith("0-"):
            continue
        raw = path.read_text(encoding="utf-8", errors="ignore")
        en = raw
        m = re.search(r"//\s*tag::EN\[\](.*?)//\s*end::EN\[\]", raw, re.S)
        if m:
            en = m.group(1)
        title_m = re.search(r"^====\s+(.+)$", en, re.M)
        if not title_m:
            continue
        title = clean_markdown(title_m.group(1))
        rest = en[title_m.end() :]
        rest = re.sub(r"<<[^>]+,([^>]+)>>", r"\1", rest)
        rest = re.sub(r"<<[^>]+>>", "", rest)
        rest = re.sub(r"\[#.*?\]", "", rest)
        definition = first_sentence_or_paragraph(rest.split("\n\n")[1] if len(rest.split("\n\n")) > 1 else rest, 800)
        if len(definition) < 12:
            continue
        yield {
            "canonical_term": title,
            "chinese_term": "",
            "domain": "software_engineering",
            "concept_type": "software_architecture_term",
            "definition": definition,
            "aliases": [],
            "source": "web:iSAQB Glossary",
            "source_url": f"https://github.com/isaqb-org/glossary/blob/master/{path.relative_to(src / 'glossary').as_posix()}",
            "license": "CC-BY-SA-4.0",
            "language": "en",
        }


def parse_cncf(src: Path) -> Iterable[dict[str, Any]]:
    en_dir = src / "cncf-glossary" / "content" / "en"
    zh_dir = src / "cncf-glossary" / "content" / "zh-cn"
    if not en_dir.is_dir():
        return
    for path in sorted(en_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        title_m = re.search(r"^title:\s*(.+)$", raw, re.M)
        if not title_m:
            continue
        title = title_m.group(1).strip().strip("\"'")
        body = raw.split("---", 2)[2] if raw.startswith("---\n") else raw
        definition = first_sentence_or_paragraph(body, 900)
        if len(definition) < 15:
            continue
        zh_title = ""
        zh_path = zh_dir / path.name if zh_dir else None
        if zh_path and zh_path.is_file():
            zraw = zh_path.read_text(encoding="utf-8", errors="ignore")
            zm = re.search(r"^title:\s*(.+)$", zraw, re.M)
            if zm:
                zh_title = zm.group(1).strip().strip("\"'")
        tags_m = re.search(r"^tags:\s*\[(.*?)\]", raw, re.M)
        tags = tags_m.group(1) if tags_m else ""
        combined = title + " " + tags + " " + definition[:300]
        domain = domain_by_keywords(title, combined, "software_engineering")
        yield {
            "canonical_term": title,
            "chinese_term": zh_title,
            "domain": domain,
            "concept_type": "cloud_native_term",
            "definition": definition,
            "aliases": [],
            "source": "web:CNCF Cloud Native Glossary",
            "source_url": f"https://glossary.cncf.io/{path.stem}/",
            "license": "CC-BY-4.0",
            "language": "en",
            "translation_zh": "provided" if zh_title else "missing",
        }


def parse_design(src: Path) -> Iterable[dict[str, Any]]:
    base = src / "glossary-of-design" / "data"
    if not base.is_dir():
        return
    taxonomy = {}
    tax_path = base / "taxonomy.json"
    if tax_path.is_file():
        taxonomy = json.loads(tax_path.read_text(encoding="utf-8"))
    styles_path = base / "styles.json"
    if styles_path.is_file():
        for s in json.loads(styles_path.read_text(encoding="utf-8")):
            term = str(s.get("name_en") or "").strip()
            if not term:
                continue
            fam = s.get("family") or ""
            fam_en = (taxonomy.get("family", {}).get(fam) or {}).get("en", fam) if isinstance(taxonomy.get("family"), dict) else fam
            forms = ", ".join(s.get("form") or [])
            needs = ", ".join(s.get("needs") or [])
            definition = f"Visual style ({fam_en}); forms: {forms}; use cases: {needs}."
            yield {
                "canonical_term": term,
                "chinese_term": "",
                "domain": "visual_design",
                "concept_type": "visual_style",
                "definition": definition,
                "aliases": [s.get("keyword")] if s.get("keyword") and str(s.get("keyword")).lower() != term.lower() else [],
                "source": "web:Glossary of Design (styles)",
                "source_url": "https://github.com/alirezach/glossary-of-design",
                "license": "CC-BY-SA-4.0",
                "language": "en",
                "source_id": s.get("id"),
            }
    terms_path = base / "terms.json"
    if terms_path.is_file():
        data = json.loads(terms_path.read_text(encoding="utf-8"))
        terms = data.get("terms") if isinstance(data, dict) else data
        for t in terms or []:
            term = str(t.get("en") or "").strip()
            if not term:
                continue
            desc = str(t.get("desc") or "").strip()
            yield {
                "canonical_term": term,
                "chinese_term": "",
                "domain": "visual_design",
                "concept_type": f"design_term:{t.get('cat','general')}",
                "definition": desc[:900],
                "aliases": [t.get("fa")] if t.get("fa") else [],
                "source": "web:Glossary of Design (terms; original definitions from Lovart/Coursera/Canva/AI Scribbles attributed in source)",
                "source_url": "https://github.com/alirezach/glossary-of-design",
                "license": "CC-BY-SA-4.0",
                "language": "fa",
                "definition_language": "fa",
                "source_id": t.get("style"),
            }


def parse_knowledge_base(src: Path) -> Iterable[dict[str, Any]]:
    path = src / "knowledge-base" / "GLOSSARY.md"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"^\*\*(.+?)\*\*\s+—\s+(.*)$", line.strip())
        if not m:
            continue
        term_raw = clean_markdown(m.group(1)).strip()
        definition = clean_markdown(m.group(2))
        if not term_raw or len(definition) < 15:
            continue
        # split abbreviation notation: "ACR (Accessibility Conformance Report)"
        alias = ""
        term = term_raw
        am = re.match(r"^([A-Z][A-Za-z0-9./-]+)\s+\((.+)\)$", term_raw)
        if am:
            alias = am.group(1); term = am.group(2)
        yield {
            "canonical_term": term,
            "chinese_term": "",
            "domain": domain_by_keywords(term, definition, "frontend_architecture"),
            "concept_type": "design_system_term",
            "definition": definition[:1000],
            "aliases": [alias] if alias else [],
            "source": "web:adamforrester knowledge-base GLOSSARY",
            "source_url": "https://github.com/adamforrester/knowledge-base/blob/main/GLOSSARY.md",
            "license": "repository practice notes; attribute source; definitions to be reworded before publication",
            "language": "en",
        }


def parse_cloud(src: Path) -> Iterable[dict[str, Any]]:
    path = src / "cloud-computing" / "README.md"
    if not path.is_file():
        return
    raw = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"```json\s*(\{.*?\})\s*```", raw, re.S)
    if not m:
        return
    try:
        data = json.loads(m.group(1))
    except Exception:
        return
    for section, items in data.items():
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            term = str(it.get("topic") or "").strip()
            desc = str(it.get("description") or "").strip()
            if not term or not desc:
                continue
            domain = "ai_agent" if ("ai" in section.lower() or "ml" in section.lower()) else domain_by_keywords(term, desc, "software_engineering")
            yield {
                "canonical_term": term,
                "chinese_term": "",
                "domain": domain,
                "concept_type": f"cloud_term:{section}",
                "definition": desc[:800],
                "aliases": [],
                "source": "web:Cloud Computing Glossary (nirholas)",
                "source_url": "https://github.com/nirholas/cloud-computing",
                "license": "Copyright 2026 nirholas; all rights reserved (candidate reference only; rewrite before publication)",
                "language": "en",
            }


def parse_technical(src: Path) -> Iterable[dict[str, Any]]:
    path = src / "technical-glossary" / "README.md"
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8", errors="ignore")
    matches = list(re.finditer(r"^###\s+(.+?)\s*$", text, re.M))
    for i, m in enumerate(matches):
        title = clean_markdown(m.group(1))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end]
        body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
        definition = first_sentence_or_paragraph(body, 900)
        if len(definition) < 15:
            continue
        yield {
            "canonical_term": title,
            "chinese_term": "",
            "domain": domain_by_keywords(title, definition, "frontend_architecture"),
            "concept_type": "technical_glossary_term",
            "definition": definition,
            "aliases": [],
            "source": "web:dwyl technical-glossary",
            "source_url": "https://github.com/dwyl/technical-glossary/blob/main/README.md",
            "license": "GPL-2.0 (code/docs repository; attribute and rewrite before publication)",
            "language": "en",
        }


def extract(sources_root: Path, existing_terms: set[str] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from devlex_ml._web_extras import parse_ai_glossary, parse_ai_llm_bilingual, parse_dev_slang, parse_gen_ai_glossary, parse_howto_programmer, parse_software_craft, parse_syp_ux, parse_system_design, parse_warpech_ui, parse_jargon_file, parse_wikipedia_ai, parse_wikipedia_cs, parse_ai_glossary2
    parsers = [
        ("mdn", parse_mdn),
        ("isaqb", parse_isaqb),
        ("cncf", parse_cncf),
        ("design", parse_design),
        ("knowledge_base", parse_knowledge_base),
        ("cloud_computing", parse_cloud),
        ("technical_glossary", parse_technical),
        ("ai_llm_bilingual", parse_ai_llm_bilingual),
        ("ai_glossary", parse_ai_glossary),
        ("gen_ai_glossary", parse_gen_ai_glossary),
        ("syp_ux", parse_syp_ux),
        ("system_design", parse_system_design),
        ("howto_programmer", parse_howto_programmer),
        ("software_craft", parse_software_craft),
        ("warpech_ui", parse_warpech_ui),
        ("dev_slang", parse_dev_slang),
        ("jargon_file", parse_jargon_file),
        ("wikipedia_ai", parse_wikipedia_ai),
        ("wikipedia_cs", parse_wikipedia_cs),
        ("ai_glossary2", parse_ai_glossary2),
    ]
    raw_count: Counter[str] = Counter()
    rows: dict[str, dict[str, Any]] = {}
    existing_terms = existing_terms or set()

    def norm_key(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower().replace("_", " "))

    for name, parser in parsers:
        n = 0
        for row in parser(sources_root):
            n += 1
            key = norm_key(row["canonical_term"])
            if not key:
                continue
            if key in rows:
                # merge aliases/sources, keep first/longer definition
                prev = rows[key]
                if len(row.get("definition", "")) > len(prev.get("definition", "")):
                    prev["definition"] = row["definition"]
                for a in row.get("aliases", []):
                    if a and a not in prev["aliases"]:
                        prev["aliases"].append(a)
                prev.setdefault("source_secondary", []).append(row["source"])
                if row.get("chinese_term") and not prev.get("chinese_term"):
                    prev["chinese_term"] = row["chinese_term"]
                continue
            row = dict(row)
            row.setdefault("aliases", [])
            row.setdefault("slang", [])
            row.setdefault("related_terms", [])
            row.setdefault("confusable_terms", [])
            row.setdefault("disambiguation", "")
            row.setdefault("search_keywords", [])
            row["status"] = "web_extracted_candidate"
            row["candidate_id"] = f"{PREFIX[row['domain']]}.{slugify(row['canonical_term'])}"
            row["matches_existing_catalog"] = key in existing_terms
            rows[key] = row
        raw_count[name] = n

    out_rows = sorted(rows.values(), key=lambda r: (r["domain"], r["canonical_term"].lower()))
    stats = {
        "raw_counts": dict(raw_count),
        "unique_candidates": len(out_rows),
        "unique_new_candidates": sum(1 for r in out_rows if not r.get("matches_existing_catalog")),
        "overlap_existing_300": sum(1 for r in out_rows if r.get("matches_existing_catalog")),
        "by_domain": dict(sorted(Counter(r["domain"] for r in out_rows).items())),
        "by_source": dict(sorted(Counter(r["source"] for r in out_rows).items())),
        "with_chinese": sum(1 for r in out_rows if r.get("chinese_term")),
    }
    return out_rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-root", default="target/external_repos")
    parser.add_argument("--existing-concepts-dir", default="data/concepts")
    parser.add_argument("--output", default="data/concepts_v3_candidates/web_candidates.jsonl")
    parser.add_argument("--stats", default="data/concepts_v3_candidates/stats.json")
    args = parser.parse_args()
    existing = set()
    base = Path(args.existing_concepts_dir)
    if base.is_dir():
        for p in sorted(base.glob("*.json")):
            for c in json.loads(p.read_text(encoding="utf-8")):
                for field in ("canonical_term", "chinese_term"):
                    if c.get(field):
                        existing.add(re.sub(r"\s+", " ", str(c[field]).strip().lower()))
                for a in c.get("aliases", []):
                    existing.add(re.sub(r"\s+", " ", str(a).strip().lower()))
    rows, stats = extract(Path(args.sources_root), existing)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(args.stats).write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
