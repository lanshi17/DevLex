"""Build a 3,000-entry candidate concept catalog for v3.

Keeps the verified 300 concept catalog intact and adds 450 web-extracted
candidate concepts per domain from ``data/concepts_v3_candidates/web_candidates.jsonl``
to produce six domain files of 500 entries each under
``data/concepts_v3_candidates/catalog/``.

Candidates preserve provenance and are marked ``status=web_extracted_candidate``;
missing Chinese terms and slang are left explicitly pending enrichment.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from devlex_ml.catalog import DOMAINS, load_concepts, repo_root

PREFIX = {
    "ai_agent": "ai",
    "software_engineering": "se",
    "frontend_architecture": "fe",
    "visual_design": "visual",
    "ui_ux": "ux",
    "community_slang": "slang",
}
SOURCE_PRIORITY = {
    "ai_agent": [
        "web:Wikipedia Glossary of artificial intelligence",
        "web:JingHao-Leon ai-llm-glossary (bilingual)",
        "web:CNCF Cloud Native Glossary",
        "web:Cloud Computing Glossary (nirholas)",
        "web:ShaileshRawat1403 ai-glossary",
        "web:AdamSomers ai-glossary",
        "web:Danielskry gen-ai-glossary",
    ],
    "frontend_architecture": [
        "web:MDN Glossary",
        "web:SYPVN UX Glossary",
        "web:Learnmore-smart software-craft-glossary",
        "web:warpech UI patterns list",
        "web:adamforrester knowledge-base GLOSSARY",
        "web:CNCF Cloud Native Glossary",
    ],
    "software_engineering": [
        "web:iSAQB Glossary",
        "web:Wikipedia Glossary of computer science",
        "web:CNCF Cloud Native Glossary",
        "web:nimin1 system-design-vibecoding glossary",
        "web:Learnmore-smart software-craft-glossary",
        "web:Cloud Computing Glossary (nirholas)",
        "web:braydie HowToBeAProgrammer glossary",
        "web:adamforrester knowledge-base GLOSSARY",
    ],
    "ui_ux": [
        "web:SYPVN UX Glossary",
        "web:Learnmore-smart software-craft-glossary",
        "web:warpech UI patterns list",
        "web:adamforrester knowledge-base GLOSSARY",
        "web:MDN Glossary",
        "web:Glossary of Design (terms; original definitions from Lovart/Coursera/Canva/AI Scribbles attributed in source)",
    ],
    "visual_design": [
        "web:Glossary of Design (terms; original definitions from Lovart/Coursera/Canva/AI Scribbles attributed in source)",
        "web:Glossary of Design (styles)",
        "web:MDN Glossary",
        "web:Learnmore-smart software-craft-glossary",
        "web:SYPVN UX Glossary",
    ],
    "community_slang": [
        "web:DEV Community Dev's Slang",
        "web:Fively Coding Slang",
        "web:Jargon File (jinpark JSON gist, derived from ESR's Jargon File)",
        "web:braydie HowToBeAProgrammer glossary",
        "web:Learnmore-smart software-craft-glossary",
    ],
}
OFFENSIVE_RE = re.compile(
    r"\b(?:fuck|fucking|shit|bitch|asshole|porn|sex|sexual|nigger|nigga|whore|slut|cock|dick|cunt|rape)\b",
    re.I,
)


def slugify(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace("&", " and ").replace("+", " plus ")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:60] or "concept"


def norm_term(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def select_new(rows: list[dict[str, Any]], domain: str, need: int, existing_ids: set[str]) -> list[dict[str, Any]]:
    priority = {src: i for i, src in enumerate(SOURCE_PRIORITY.get(domain, []))}
    # exclude matches / collisions / unsafe rows
    rows = [
        r for r in rows
        if r.get("domain") == domain
        and not r.get("matches_existing_catalog")
        and r.get("canonical_term")
        and r.get("definition")
        and len(str(r.get("definition"))) >= 12
        and not OFFENSIVE_RE.search(str(r.get("canonical_term", "")))
        and not OFFENSIVE_RE.search(str(r.get("definition", "")))
    ]

    def score(r: dict[str, Any]) -> tuple:
        def_ = str(r.get("definition") or "")
        source = str(r.get("source") or "")
        style_penalty = 1 if "Glossary of Design (styles)" in source else 0
        non_english_penalty = 0 if r.get("language") == "en" else 1
        return (
            priority.get(source, 99),
            non_english_penalty,
            style_penalty,
            -min(len(def_), 400),
            str(r.get("canonical_term", "")).lower(),
        )

    rows.sort(key=score)
    chosen: list[dict[str, Any]] = []
    seen_terms = set()
    seen_ids = set(existing_ids)
    for r in rows:
        if len(chosen) >= need:
            break
        key = norm_term(r["canonical_term"])
        if key in seen_terms:
            continue
        base_id = r.get("candidate_id") or f"{PREFIX[domain]}.{slugify(r['canonical_term'])}"
        cid = base_id
        i = 2
        while cid in seen_ids:
            cid = f"{base_id}_{i}"; i += 1
        seen_terms.add(key); seen_ids.add(cid)
        item = dict(r)
        item["concept_id"] = cid
        chosen.append(item)
    return chosen


def normalize_candidate(row: dict[str, Any], domain: str) -> dict[str, Any]:
    term = str(row["canonical_term"]).strip()
    zh = str(row.get("chinese_term") or "").strip()
    aliases = [str(a).strip() for a in (row.get("aliases") or []) if str(a).strip()]
    definition = str(row.get("definition") or "").strip()
    return {
        "concept_id": row["concept_id"],
        "canonical_term": term,
        "chinese_term": zh,
        "domain": domain,
        "priority": DOMAINS[domain]["priority"],
        "concept_type": str(row.get("concept_type") or "web_extracted_term"),
        "register": "formal_standard",
        "aliases": aliases,
        "slang": [str(s).strip() for s in (row.get("slang") or []) if str(s).strip()],
        "slang_records": [],
        "definition": definition,
        "related_terms": [str(x).strip() for x in (row.get("related_terms") or []) if str(x).strip()],
        "confusable_terms": [str(x).strip() for x in (row.get("confusable_terms") or []) if str(x).strip()],
        "disambiguation": str(row.get("disambiguation") or "").strip(),
        "search_keywords": [str(x).strip() for x in (row.get("search_keywords") or []) if str(x).strip()],
        "source": str(row.get("source") or "web_extracted"),
        "source_url": row.get("source_url"),
        "license": row.get("license"),
        "definition_language": row.get("definition_language") or row.get("language") or "en",
        "translation_status": "provided" if zh else "pending",
        "status": "web_extracted_candidate",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-dir", default="data/concepts")
    parser.add_argument("--candidates-jsonl", default="data/concepts_v3_candidates/web_candidates.jsonl")
    parser.add_argument("--out-dir", default="data/concepts_v3_candidates/catalog")
    parser.add_argument("--per-domain-target", type=int, default=500)
    args = parser.parse_args()

    root = repo_root()
    existing_dir = root / args.existing_dir
    candidates_path = root / args.candidates_jsonl
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = load_concepts(existing_dir)
    existing_ids = {c["concept_id"] for c in existing}
    existing_terms = set()
    for c in existing:
        existing_terms.add(norm_term(c["canonical_term"]))
        existing_terms.add(norm_term(c["chinese_term"]))
        for a in c.get("aliases", []):
            existing_terms.add(norm_term(a))

    candidates = [json.loads(l) for l in candidates_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_domain_candidates: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAINS}
    for r in candidates:
        d = r.get("domain")
        if d in by_domain_candidates:
            by_domain_candidates[d].append(r)

    manifest = {"target_total": args.per_domain_target * len(DOMAINS), "domains": {}, "existing_count": len(existing)}
    for domain in DOMAINS:
        base_rows = [c for c in existing if c["domain"] == domain]
        need = args.per_domain_target - len(base_rows)
        chosen_raw = select_new(by_domain_candidates[domain], domain, need, existing_ids | {c["concept_id"] for c in existing if c["domain"] == domain})
        # filter any canonical term colliding with existing catalog (aliases etc)
        chosen = []
        seen_terms = set(existing_terms)
        for r in chosen_raw:
            key = norm_term(r["canonical_term"])
            if key in seen_terms:
                continue
            seen_terms.add(key)
            chosen.append(normalize_candidate(r, domain))
            if len(chosen) >= need:
                break
        rows = list(base_rows) + chosen
        # ensure unique ids
        ids = set(base_rows[i]["concept_id"] for i in range(len(base_rows)))
        for r in chosen:
            if r["concept_id"] in ids:
                base = r["concept_id"]; i = 2
                while f"{base}_{i}" in ids:
                    i += 1
                r["concept_id"] = f"{base}_{i}"
            ids.add(r["concept_id"])
        (out_dir / f"{domain}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest["domains"][domain] = {
            "verified_existing": len(base_rows),
            "new_candidates": len(chosen),
            "total": len(rows),
            "missing_chinese": sum(1 for r in chosen if not r.get("chinese_term")),
            "source_counts": dict(sorted(Counter(r.get("source", "") for r in chosen).items())),
        }
        print(f"{domain}: existing={len(base_rows)} new={len(chosen)} total={len(rows)}")

    # validate schema
    validated = load_concepts(out_dir)
    manifest["validated_count"] = len(validated)
    manifest["actual_total"] = len(validated)
    manifest["missing_chinese_total"] = sum(1 for c in validated if not c.get("chinese_term"))
    manifest["candidate_status_counts"] = dict(sorted(Counter(c.get("status", "verified") for c in validated).items()))
    (root / "data" / "concepts_v3_candidates" / "catalog_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
