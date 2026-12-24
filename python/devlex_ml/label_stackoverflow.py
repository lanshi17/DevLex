"""Label Stack Overflow question titles against the DevLex concept catalog.

This is a deterministic lexical silver-labeler:
  - matches canonical terms, aliases, search keywords, and slang phrases with
    token-sequence matching, plural stemming, CSV-domain gating, and
    case-sensitive handling for acronyms/CamelCase terms;
  - writes high-confidence single-label rows to `stackoverflow_labeled.jsonl`
    for training, and lower-confidence/ambiguous candidates to
    `stackoverflow_candidates.jsonl` for manual review.

Labels are silver labels (rule-derived), not human annotations.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from devlex_ml.catalog import load_concepts, repo_root

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:\+\+|#)?")
STOPWORDS = {
    "a",
    "an",
    "the",
    "to",
    "of",
    "in",
    "on",
    "for",
    "and",
    "or",
    "with",
    "without",
    "how",
    "why",
    "what",
    "when",
    "where",
    "which",
    "is",
    "are",
    "do",
    "does",
    "can",
    "i",
    "my",
    "use",
    "using",
    "used",
    "vs",
    "about",
    "from",
    "as",
    "at",
    "by",
    "it",
    "this",
    "that",
    "be",
    "been",
    "being",
}

BLOCKED_PHRASES: set[tuple[str, str]] = {
    ("fe.stores", "stores"),
    ("fe.stores", "store"),
    ("ai.model_evaluation", "model eval"),
}


def _raw_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def _stem(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _is_case_sensitive(phrase: str) -> bool:
    tokens = _raw_tokens(phrase)
    if len(tokens) != 1:
        return False
    token = tokens[0]
    return bool(re.search(r"[A-Z]", token) and (token.isupper() or re.search(r"[a-z][A-Z]", token) or "+" in token or "#" in token))


def _build_phrase(phrase: str) -> dict[str, Any] | None:
    tokens = _raw_tokens(phrase)
    if not tokens:
        return None
    if len(tokens) == 1 and (tokens[0].lower() in STOPWORDS or len(tokens[0]) < 2):
        return None
    return {
        "raw": phrase.strip(),
        "raw_tokens": tokens,
        "stems": [_stem(t.lower()) for t in tokens],
        "case_sensitive": _is_case_sensitive(phrase),
        "special_at": "@" in phrase,
    }


def build_concept_phrases(concept: dict[str, Any]) -> list[dict[str, Any]]:
    phrases: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, ...], bool]] = set()

    def add(term: str, weight: int, kind: str, split_slash: bool = False) -> None:
        term = str(term).strip()
        if not term or any("\u4e00" <= ch <= "\u9fff" for ch in term):
            return
        variants = [term]
        if split_slash and "/" in term:
            parts = [part.strip() for part in term.split("/") if part.strip()]
            if len(parts) > 1 and all(len("".join(_raw_tokens(part))) >= 6 for part in parts):
                variants = parts
        for variant in variants:
            phrase = _build_phrase(variant)
            if not phrase:
                continue
            key = (tuple(phrase["raw_tokens"]), phrase["case_sensitive"])
            if key in seen:
                continue
            if (concept["concept_id"], " ".join(phrase["raw_tokens"]).lower()) in BLOCKED_PHRASES:
                continue
            seen.add(key)
            phrase["weight"] = weight
            phrase["kind"] = kind
            phrases.append(phrase)

    add(concept["canonical_term"], 6, "canonical", split_slash=True)
    for alias in concept.get("aliases", []):
        add(alias, 5, "alias")
    for keyword in concept.get("search_keywords", []):
        add(keyword, 2, "keyword")
    for slang in concept.get("slang", []):
        add(slang, 1, "slang")
    return phrases


def _match_phrase(
    phrase: dict[str, Any],
    title_raw_tokens: list[str],
    title_stems: list[str],
) -> bool:
    if phrase["special_at"]:
        return False
    width = len(phrase["raw_tokens"])
    if width > len(title_stems):
        return False
    for start in range(len(title_stems) - width + 1):
        if phrase["case_sensitive"]:
            if title_raw_tokens[start : start + width] != phrase["raw_tokens"]:
                continue
        elif title_stems[start : start + width] != phrase["stems"]:
            continue
        return True
    return False


def score_title(
    title: str,
    domains: list[str],
    concepts: list[dict[str, Any]],
    phrase_index: list[tuple[dict[str, Any], list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    raw = html.unescape(title).replace("&#39;", "'").replace("&quot;", '"')
    title_raw_tokens = _raw_tokens(raw)
    title_lower = [t.lower() for t in title_raw_tokens]
    title_stems = [_stem(t) for t in title_lower]
    if phrase_index is None:
        phrase_index = [(c, build_concept_phrases(c)) for c in concepts]
    candidates: list[dict[str, Any]] = []
    for concept, phrases in phrase_index:
        domain = concept["domain"]
        if domain != "community_slang" and domain not in domains:
            continue
        score = 0
        evidence: list[dict[str, Any]] = []
        for phrase in phrases:
            if _match_phrase(phrase, title_raw_tokens, title_stems):
                score += phrase["weight"]
                evidence.append({"term": phrase["raw"], "kind": phrase["kind"], "weight": phrase["weight"]})
        if score <= 0:
            continue
        candidates.append(
            {
                "concept_id": concept["concept_id"],
                "canonical_term": concept["canonical_term"],
                "domain": domain,
                "score": score,
                "evidence": evidence,
            }
        )
    candidates.sort(key=lambda item: (-item["score"], item["concept_id"]))
    return {"query": raw.strip(), "candidates": candidates}


def _is_confident_label(candidates: list[dict[str, Any]], min_score: int = 5, min_margin: int = 2, min_ratio: float = 1.5) -> bool:
    if not candidates:
        return False
    top = candidates[0]["score"]
    second = candidates[1]["score"] if len(candidates) > 1 else 0
    if top < min_score:
        return False
    if second <= 0:
        return True
    return top - second >= min_margin or top >= second * min_ratio


def label_queries(
    queries: list[dict[str, Any]],
    concepts: list[dict[str, Any]],
    *,
    min_score: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    phrase_index = [(c, build_concept_phrases(c)) for c in concepts]
    by_id = {c["concept_id"]: c for c in concepts}
    labeled: list[dict[str, Any]] = []
    candidates_out: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    per_concept: Counter[str] = Counter()
    for row in queries:
        result = score_title(row.get("title", row.get("query", "")), list(row.get("domains", [])), concepts, phrase_index)
        query = result["query"]
        candidates = result["candidates"]
        top_candidates = candidates[:5]
        status = "unmatched"
        if candidates:
            if _is_confident_label(candidates, min_score=min_score):
                status = "auto_labeled"
                top = candidates[0]
                concept = by_id[top["concept_id"]]
                labeled.append(
                    {
                        "question_id": row.get("question_id"),
                        "query": query,
                        "concept_id": top["concept_id"],
                        "canonical_term": concept["canonical_term"],
                        "domain": concept["domain"],
                        "tags": row.get("tags", []),
                        "domains": row.get("domains", []),
                        "score": top["score"],
                        "second_score": candidates[1]["score"] if len(candidates) > 1 else 0,
                        "evidence": top["evidence"],
                        "link": row.get("link"),
                        "license": row.get("license") or row.get("content_license") or "CC BY-SA 4.0",
                        "content_license": row.get("content_license"),
                        "source": "stackexchange:stackoverflow",
                        "label_method": "rule_lexical_silver",
                    }
                )
                per_concept[top["concept_id"]] += 1
            elif candidates[0]["score"] >= min_score or len(candidates) > 1:
                status = "needs_review"
        status_counts[status] += 1
        if top_candidates:
            candidates_out.append(
                {
                    "question_id": row.get("question_id"),
                    "query": query,
                    "tags": row.get("tags", []),
                    "domains": row.get("domains", []),
                    "link": row.get("link"),
                    "license": row.get("license") or row.get("content_license") or "CC BY-SA 4.0",
                    "label_status": status,
                    "candidates": top_candidates,
                    "source": "stackexchange:stackoverflow",
                }
            )
    summary = {
        "input_count": len(queries),
        "auto_labeled_count": len(labeled),
        "concepts_covered": len(per_concept),
        "status_counts": dict(status_counts),
        "top_concepts": per_concept.most_common(20),
    }
    return labeled, candidates_out, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Label Stack Overflow titles against DevLex concepts.")
    parser.add_argument("--input", default=str(repo_root() / "data" / "external" / "stackoverflow_queries.jsonl"))
    parser.add_argument("--output-labeled", default=str(repo_root() / "data" / "external" / "stackoverflow_labeled.jsonl"))
    parser.add_argument("--output-candidates", default=str(repo_root() / "data" / "external" / "stackoverflow_candidates.jsonl"))
    parser.add_argument("--min-score", type=int, default=5)
    args = parser.parse_args()

    input_path = Path(args.input)
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    concepts = load_concepts(profile="verified")
    labeled, candidates, summary = label_queries(rows, concepts, min_score=args.min_score)
    for path, data in ((Path(args.output_labeled), labeled), (Path(args.output_candidates), candidates)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest_path = Path(args.output_labeled).parent / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = {s.get("name"): s for s in manifest.get("sources", []) if isinstance(s, dict)}
        entries["stackoverflow_labeled"] = {
            "name": "stackoverflow_labeled",
            "file": Path(args.output_labeled).name,
            "rows": len(labeled),
            "url": "derived from stackoverflow_queries.jsonl",
            "license": "CC BY-SA (per item; see source rows)",
            "notes": "Rule-based silver labels (rule_lexical_silver), not human annotations; high-confidence single-label rows only.",
            **summary,
        }
        entries["stackoverflow_candidates"] = {
            "name": "stackoverflow_candidates",
            "file": Path(args.output_candidates).name,
            "rows": len(candidates),
            "url": "derived from stackoverflow_queries.jsonl",
            "license": "CC BY-SA (per item; see source rows)",
            "notes": "Candidate concept shortlists with label_status (auto_labeled/needs_review/unmatched) for review.",
        }
        manifest["sources"] = list(entries.values())
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
