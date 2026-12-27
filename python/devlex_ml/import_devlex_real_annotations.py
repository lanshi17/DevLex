"""Import Label Studio dual annotations for DevLex-Real.

Normalizes annotator-provided concept identifiers to the DevLex 3,000 concept
catalog, computes raw/mapped inter-annotator agreement (including Cohen's
kappa), and writes annotated, evaluation-eligible, agreed, and disagreement
splits.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.build_devlex_real import compute_annotation_agreement, write_jsonl
from devlex_ml.catalog import load_concepts, repo_root

DOMAIN_PREFIX_MAP = {
    "software_engineering": "se",
    "frontend_architecture": "fe",
    "visual_design": "visual",
    "ui_ux": "ux",
    "ai_agent": "ai",
    "community_slang": "slang",
}
GENERIC_SUFFIXES = (
    "_pattern",
    "_principle",
    "_architecture",
    "_mechanism",
    "_technique",
    "_concept",
    "_model",
    "_headers",
    "_header",
    "_method",
)

# Explicit disambiguations for high-frequency human labels that match multiple
# catalog aliases (e.g. "cache" appears on several caching concepts).
LABEL_OVERRIDES: dict[str, str] = {
    "se.cache": "se.caching",
    "ai.function_calling": "ai.tool_calling",
    "se.disable_cache": "se.cache_control",
}


def normalize_label(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def normalize_domain_prefix(token: str) -> str:
    t = normalize_label(token).replace(" ", "_")
    if "." in t:
        prefix, rest = t.split(".", 1)
        t = DOMAIN_PREFIX_MAP.get(prefix, prefix) + "." + rest
    return t


def split_label_tokens(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"[,，\n;；]+", str(text or "")) if x.strip()]


def build_label_resolver(
    concepts: list[dict[str, Any]],
) -> Callable[[str], tuple[str | None, str]]:
    by_id = {str(c["concept_id"]): c for c in concepts}
    suffix_map: dict[str, set[str]] = defaultdict(set)
    term_map: dict[str, set[str]] = defaultdict(set)
    canonical_slug_map: dict[str, set[str]] = defaultdict(set)
    alias_slug_map: dict[str, set[str]] = defaultdict(set)
    for c in concepts:
        cid = str(c["concept_id"])
        suffix = cid.split(".", 1)[1] if "." in cid else cid
        suffix_map[suffix].add(cid)
        for key in (
            c.get("canonical_term"),
            c.get("chinese_term"),
            *(c.get("aliases") or []),
            *(c.get("search_keywords") or []),
        ):
            nk = normalize_label(str(key or ""))
            if nk:
                term_map[nk].add(cid)
                alias_slug_map[slugify(nk)].add(cid)
        canonical_slug_map[slugify(str(c.get("canonical_term") or ""))].add(cid)

    def _pick(cands: set[str], prefix: str | None) -> tuple[str | None, str]:
        if not cands:
            return None, "unresolved"
        if prefix:
            same_domain = sorted(cid for cid in cands if cid.startswith(prefix + "."))
            if len(same_domain) == 1:
                return same_domain[0], "domain_match"
            if len(same_domain) > 1:
                return None, "ambiguous_domain_match"
        if len(cands) == 1:
            return next(iter(cands)), "unique"
        return None, "ambiguous"

    def resolve(token: str) -> tuple[str | None, str]:
        raw = normalize_label(token)
        if not raw:
            return None, "empty"
        norm = normalize_domain_prefix(raw)
        if norm in LABEL_OVERRIDES:
            return LABEL_OVERRIDES[norm], "explicit_override"
        if norm in by_id:
            return norm, "exact_id"
        prefix = norm.split(".", 1)[0] if "." in norm else None
        rest = norm.split(".", 1)[1] if "." in norm else norm
        for candidate_rest in [rest] + [
            rest[: -len(suffix)] for suffix in GENERIC_SUFFIXES if rest.endswith(suffix)
        ]:
            cid, why = _pick(suffix_map.get(candidate_rest, set()), prefix)
            if cid:
                return cid, f"suffix_{why}"
            phrase = normalize_label(candidate_rest.replace("_", " "))
            for key in (phrase, candidate_rest, slugify(phrase)):
                cands = (
                    term_map.get(key, set())
                    | canonical_slug_map.get(key, set())
                    | alias_slug_map.get(key, set())
                )
                cid, why = _pick(cands, prefix)
                if cid:
                    return cid, f"term_{why}"
        return None, "unresolved"

    return resolve


def _parse_result(result: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in result or []:
        name = item.get("from_name")
        value = item.get("value") or {}
        if item.get("type") == "choices":
            choices = value.get("choices") or []
            out[name] = str(choices[0]) if choices else ""
        elif item.get("type") == "textarea":
            texts = value.get("text") or []
            out[name] = str(texts[0]) if texts else ""
    return out


def _annotation_user_id(annotation: dict[str, Any]) -> str:
    completed_by = annotation.get("completed_by")
    if isinstance(completed_by, dict):
        return str(completed_by.get("id", ""))
    return str(completed_by or "")


def parse_labelstudio_export(
    export_path: str | Path,
    concepts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    concepts = concepts or load_concepts(profile="v3_ext")
    valid_ids = {str(c["concept_id"]) for c in concepts}
    resolve = build_label_resolver(concepts)
    tasks = json.loads(Path(export_path).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for task in tasks:
        data = task.get("data") or {}
        annotations = sorted(
            task.get("annotations") or [],
            key=lambda a: (_annotation_user_id(a), a.get("id") or 0),
        )
        parsed = [_parse_result(a.get("result") or []) for a in annotations]
        while len(parsed) < 2:
            parsed.append({})
        annotators: list[dict[str, Any]] = []
        for idx, p in enumerate(parsed[:2]):
            raw_labels = split_label_tokens(p.get("expected_ids", ""))
            mapping_details: list[dict[str, Any]] = []
            mapped: list[str] = []
            unresolved: list[str] = []
            for raw_label in raw_labels:
                cid, method = resolve(raw_label)
                mapping_details.append({"raw": raw_label, "mapped_id": cid, "method": method})
                if cid is not None and cid in valid_ids:
                    if cid not in mapped:
                        mapped.append(cid)
                else:
                    unresolved.append(normalize_domain_prefix(raw_label))
            annotators.append(
                {
                    "annotator": "a" if idx == 0 else "b",
                    "user_id": _annotation_user_id(annotations[idx]) if idx < len(annotations) else "",
                    "task": str(p.get("task", "")),
                    "domain": str(p.get("domain", "")),
                    "confidence": str(p.get("confidence", "")),
                    "expected_ids_raw": raw_labels,
                    "expected_ids_mapped": sorted(mapped),
                    "unresolved_labels": unresolved,
                    "accepted_aliases": split_label_tokens(p.get("accepted_aliases", "")),
                    "notes": str(p.get("notes", "")),
                    "mapping_details": mapping_details,
                }
            )
        a, b = annotators
        set_a = set(a["expected_ids_mapped"])
        set_b = set(b["expected_ids_mapped"])
        union = sorted(set_a | set_b)
        if set_a == set_b and set_a:
            merge_status = "agreed"
        elif not set_a and not set_b:
            merge_status = "out_of_taxonomy_only"
        elif not set_a or not set_b:
            merge_status = "single_annotator_mapped"
        elif set_a & set_b:
            merge_status = "partial_overlap_needs_adjudication"
        else:
            merge_status = "disjoint_needs_adjudication"
        rows.append(
            {
                "query_id": str(data.get("query_id", "")),
                "question_id": str(data.get("question_id", "")),
                "query": str(data.get("query", "")),
                "source": str(data.get("source", "")),
                "license": str(data.get("license", "")),
                "link": str(data.get("link", "")),
                "source_domains": split_label_tokens(data.get("domains", "")),
                "annotator_a": a,
                "annotator_b": b,
                "mapped_ids_a": sorted(set_a),
                "mapped_ids_b": sorted(set_b),
                "expected_ids_union": union,
                "expected_ids_intersection": sorted(set_a & set_b),
                "merge_status": merge_status,
                "needs_adjudication": merge_status
                in {
                    "partial_overlap_needs_adjudication",
                    "disjoint_needs_adjudication",
                    "single_annotator_mapped",
                },
                "task_agreement": a["task"] == b["task"] and bool(a["task"]),
                "domain_agreement": a["domain"] == b["domain"] and bool(a["domain"]),
                "raw_exact_agreement": set(a["expected_ids_raw"]) == set(b["expected_ids_raw"]),
            }
        )
    return rows


def analyze_annotations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw_a: dict[str, list[str]] = {}
    raw_b: dict[str, list[str]] = {}
    mapped_a: dict[str, list[str]] = {}
    mapped_b: dict[str, list[str]] = {}
    for row in rows:
        qid = row["query_id"]
        raw_a[qid] = [normalize_domain_prefix(x) for x in row["annotator_a"]["expected_ids_raw"]]
        raw_b[qid] = [normalize_domain_prefix(x) for x in row["annotator_b"]["expected_ids_raw"]]
        mapped_a[qid] = row["mapped_ids_a"]
        mapped_b[qid] = row["mapped_ids_b"]
    mapped_both = [q for q in mapped_a if mapped_a[q] and mapped_b[q]]
    mapped_any = [q for q in mapped_a if mapped_a[q] or mapped_b[q]]
    raw_all = compute_annotation_agreement(raw_a, raw_b)
    mapped_all = compute_annotation_agreement(mapped_a, mapped_b)
    mapped_any_stats = compute_annotation_agreement(
        {q: mapped_a[q] for q in mapped_any}, {q: mapped_b[q] for q in mapped_any}
    )
    mapped_both_stats = compute_annotation_agreement(
        {q: mapped_a[q] for q in mapped_both}, {q: mapped_b[q] for q in mapped_both}
    )
    status_counts = Counter(row["merge_status"] for row in rows)
    methods = Counter(
        detail["method"]
        for row in rows
        for side in ("annotator_a", "annotator_b")
        for detail in row[side]["mapping_details"]
    )
    unresolved_counter = Counter(
        label
        for row in rows
        for side in ("annotator_a", "annotator_b")
        for label in row[side]["unresolved_labels"]
    )
    total_tokens = sum(methods.values())
    mapped_tokens = total_tokens - methods.get("unresolved", 0) - methods.get("empty", 0)
    return {
        "queries": len(rows),
        "annotation_pairs": 2 * len(rows),
        "mapped_coverage": round(mapped_tokens / max(1, total_tokens), 4),
        "mapped_tokens": mapped_tokens,
        "total_tokens": total_tokens,
        "mapping_methods": dict(methods),
        "merge_status_counts": dict(status_counts),
        "in_taxonomy_queries": len(mapped_any),
        "both_annotators_mapped_queries": len(mapped_both),
        "task_agreement_rate": round(
            sum(1 for row in rows if row["task_agreement"]) / max(1, len(rows)), 4
        ),
        "domain_agreement_rate": round(
            sum(1 for row in rows if row["domain_agreement"]) / max(1, len(rows)), 4
        ),
        "raw_agreement": raw_all,
        "mapped_agreement": mapped_all,
        "mapped_agreement_in_taxonomy_queries": mapped_any_stats,
        "mapped_agreement_both_mapped": mapped_both_stats,
        "top_unresolved_labels": unresolved_counter.most_common(50),
    }


def write_annotation_splits(
    rows: list[dict[str, Any]],
    report_path: str | Path,
    *,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    report = analyze_annotations(rows)
    out = Path(out_dir) if out_dir else Path(report_path).parent
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "devlex_real_dual_annotations.jsonl", rows)
    eval_rows = []
    agreed_rows = []
    disagreement_rows = []
    for row in rows:
        if row["merge_status"] == "agreed":
            agreed_rows.append(row)
        if row["merge_status"] != "agreed":
            disagreement_rows.append(row)
        if row["expected_ids_union"]:
            a, b = row["annotator_a"], row["annotator_b"]
            eval_rows.append(
                {
                    "query_id": row["query_id"],
                    "query": row["query"],
                    "source": row["source"],
                    "license": row["license"],
                    "link": row["link"],
                    "domain": a["domain"] if row["domain_agreement"] else "disputed",
                    "task": a["task"] if row["task_agreement"] else "disputed",
                    "mode": "reverse" if (a["task"] == "reverse_search" or b["task"] == "reverse_search") else "resolve",
                    "expected_ids": row["expected_ids_union"],
                    "expected_ids_agreed": row["expected_ids_intersection"],
                    "merge_status": row["merge_status"],
                    "annotation_confidence_a": a["confidence"],
                    "annotation_confidence_b": b["confidence"],
                    "annotator_a_raw_ids": a["expected_ids_raw"],
                    "annotator_b_raw_ids": b["expected_ids_raw"],
                    "label_status": "human_dual_mapped_union"
                    if row["merge_status"] != "agreed"
                    else "human_dual_agreed",
                }
            )
    write_jsonl(out / "devlex_real_eval.jsonl", eval_rows)
    write_jsonl(out / "devlex_real_agreed.jsonl", agreed_rows)
    write_jsonl(out / "devlex_real_disagreements.jsonl", disagreement_rows)
    report["outputs"] = {
        "dual_annotations": str((out / "devlex_real_dual_annotations.jsonl").name),
        "eval_rows": len(eval_rows),
        "agreed_rows": len(agreed_rows),
        "disagreement_or_unmapped_rows": len(disagreement_rows),
    }
    Path(report_path).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        default=str(repo_root() / "data" / "eval_v4" / "labelstudio_project132_export.json"),
    )
    parser.add_argument("--out-dir", default=str(repo_root() / "data" / "eval_v4"))
    parser.add_argument(
        "--report",
        default=str(repo_root() / "data" / "eval_v4" / "devlex_real_annotation_report.json"),
    )
    parser.add_argument(
        "--concepts-dir",
        default=str(repo_root() / "data" / "concepts_v3_ext"),
    )
    args = parser.parse_args(argv)
    concepts = load_concepts(args.concepts_dir)
    rows = parse_labelstudio_export(args.export, concepts=concepts)
    report = write_annotation_splits(rows, args.report, out_dir=args.out_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
