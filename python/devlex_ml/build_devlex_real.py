"""DevLex-Real benchmark builder and dual-annotation agreement tool.

The seed benchmark is derived from real Stack Overflow question titles with
CC BY-SA attribution.  The existing silver labels are rule-derived, so the seed
is explicitly marked ``silver_seed`` until two independent human annotators
complete the 500-query annotation template.  The same module computes Cohen's
kappa agreement and merges adjudicated dual annotations into a final benchmark.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import load_concepts, repo_root


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def cohen_kappa(labels_a: list[Any], labels_b: list[Any]) -> float:
    """Categorical Cohen's kappa for two parallel rater label sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Rater label sequences must have equal length")
    n = len(labels_a)
    if n == 0:
        return 0.0
    cats = sorted({str(x) for x in labels_a} | {str(x) for x in labels_b})
    observed = sum(1 for a, b in zip(labels_a, labels_b) if str(a) == str(b)) / n
    counts_a = Counter(str(x) for x in labels_a)
    counts_b = Counter(str(x) for x in labels_b)
    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in cats)
    if expected >= 1.0 - 1e-12:
        return 1.0 if observed >= 1.0 - 1e-12 else 0.0
    return (observed - expected) / (1.0 - expected)


def compute_annotation_agreement(
    annotations_a: dict[str, list[str]],
    annotations_b: dict[str, list[str]],
) -> dict[str, float]:
    """Compute exact-match and per-concept multi-label agreement metrics."""
    common = sorted(set(annotations_a) & set(annotations_b))
    if not common:
        return {
            "n_queries": 0,
            "exact_match_rate": 0.0,
            "cohen_kappa_exact": 0.0,
            "cohen_kappa_per_concept": 0.0,
            "mean_jaccard": 0.0,
        }
    exact_a: list[str] = []
    exact_b: list[str] = []
    jaccards: list[float] = []
    concepts: set[str] = set()
    for qid in common:
        a = {str(x) for x in annotations_a[qid]}
        b = {str(x) for x in annotations_b[qid]}
        exact_a.append("|".join(sorted(a)))
        exact_b.append("|".join(sorted(b)))
        union = a | b
        concepts.update(a | b)
        jaccards.append(len(a & b) / len(union) if union else 1.0)
    # Per-concept binary kappa is computed over every (query, concept) indicator.
    actual_a: list[bool] = []
    actual_b: list[bool] = []
    for qid in common:
        a = set(annotations_a[qid])
        b = set(annotations_b[qid])
        for cid in sorted(concepts):
            actual_a.append(cid in a)
            actual_b.append(cid in b)
    return {
        "n_queries": len(common),
        "exact_match_rate": round(
            sum(1 for x, y in zip(exact_a, exact_b) if x == y) / len(common), 6
        ),
        "cohen_kappa_exact": round(cohen_kappa(exact_a, exact_b), 6),
        "cohen_kappa_per_concept": round(cohen_kappa(actual_a, actual_b), 6),
        "mean_jaccard": round(sum(jaccards) / len(jaccards), 6),
    }


def merge_annotations(
    annotations_a: dict[str, list[str]],
    annotations_b: dict[str, list[str]],
    adjudication: dict[str, list[str]] | None = None,
    *,
    keep_unadjudicated_disagreements: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge dual annotations; disagreements require explicit adjudication."""
    adjudication = adjudication or {}
    merged: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    for qid in sorted(set(annotations_a) | set(annotations_b)):
        a = sorted({str(x) for x in annotations_a.get(qid, [])})
        b = sorted({str(x) for x in annotations_b.get(qid, [])})
        if a == b:
            merged.append({"query_id": qid, "expected_ids": a, "agreement": "agreed"})
            continue
        if qid in adjudication:
            merged.append(
                {
                    "query_id": qid,
                    "expected_ids": sorted({str(x) for x in adjudication[qid]}),
                    "agreement": "adjudicated",
                }
            )
            continue
        item = {"query_id": qid, "annotator_a_ids": a, "annotator_b_ids": b}
        disagreements.append(item)
        if keep_unadjudicated_disagreements:
            merged.append(
                {
                    "query_id": qid,
                    "expected_ids": a,
                    "agreement": "unadjudicated_annotator_a",
                }
            )
    return merged, disagreements


def build_seed(
    *,
    labeled_path: str | Path,
    query_pool_path: str | Path,
    concepts: list[dict[str, Any]],
    target_template_size: int = 500,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build the silver seed benchmark and an unlabelled dual-annotation template."""
    valid_ids = {str(c["concept_id"]) for c in concepts}
    labeled = read_jsonl(labeled_path)
    pool = read_jsonl(query_pool_path)
    seed_rows: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    for r in labeled:
        cid = str(r.get("concept_id", ""))
        if cid not in valid_ids:
            continue
        qid = f"so-{r.get('question_id')}"
        if qid in seen_qids:
            continue
        seen_qids.add(qid)
        seed_rows.append(
            {
                "query_id": qid,
                "question_id": r.get("question_id"),
                "query": str(r["query"]),
                "source": r.get("source", "stackexchange:stackoverflow"),
                "license": r.get("license") or r.get("content_license") or "",
                "link": r.get("link", ""),
                "domain": r.get("domain"),
                "task": "one_to_one",
                "mode": "resolve",
                "expected_ids": [cid],
                "label_status": "silver_seed",
                "label_method": r.get("label_method", "rule_lexical_silver"),
            }
        )

    template_rows: list[dict[str, Any]] = []
    for r in seed_rows:
        template_rows.append(
            {
                "query_id": r["query_id"],
                "question_id": r["question_id"],
                "query": r["query"],
                "source": r["source"],
                "license": r["license"],
                "link": r["link"],
                "domains": [r["domain"]] if r["domain"] else [],
                "task": "",
                "mode": "resolve",
                "annotator_a_ids": [],
                "annotator_b_ids": [],
                "annotation_notes": "",
            }
        )
    existing_qids = {str(r.get("question_id")) for r in labeled}
    remaining_pool = [r for r in pool if str(r.get("question_id")) not in existing_qids]
    remaining_pool.sort(
        key=lambda r: (int(r.get("score") or 0), int(r.get("view_count") or 0)),
        reverse=True,
    )
    need = max(0, int(target_template_size) - len(template_rows))
    for r in remaining_pool[:need]:
        template_rows.append(
            {
                "query_id": f"so-{r.get('question_id')}",
                "question_id": r.get("question_id"),
                "query": str(r["query"]),
                "source": r.get("source", "stackexchange:stackoverflow"),
                "license": r.get("license") or r.get("content_license") or "",
                "link": r.get("link", ""),
                "domains": r.get("domains") or [],
                "task": "",
                "mode": "resolve",
                "annotator_a_ids": [],
                "annotator_b_ids": [],
                "annotation_notes": "",
            }
        )
    stats = {
        "seed_queries": len(seed_rows),
        "template_queries": len(template_rows),
        "target_template_queries": int(target_template_size),
        "seed_label_status": "silver_seed",
        "domains": dict(Counter(r.get("domain") or "unknown" for r in seed_rows)),
        "licenses": dict(Counter(r.get("license") or "unknown" for r in seed_rows)),
        "requires_human_dual_annotation": True,
    }
    return seed_rows, template_rows, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", default=str(repo_root() / "data" / "external" / "stackoverflow_labeled.jsonl"))
    parser.add_argument("--query-pool", default=str(repo_root() / "data" / "external" / "stackoverflow_queries.jsonl"))
    parser.add_argument("--out-dir", default=str(repo_root() / "data" / "eval_v4"))
    parser.add_argument("--target-template-size", type=int, default=500)
    parser.add_argument("--merge-a", default=None, help="Annotator A JSONL path to merge.")
    parser.add_argument("--merge-b", default=None, help="Annotator B JSONL path to merge.")
    parser.add_argument("--adjudication", default=None, help="Optional adjudication JSONL path.")
    parser.add_argument("--min-kappa", type=float, default=0.0, help="Warn/fail below this kappa when merging.")
    args = parser.parse_args(argv)

    if args.merge_a and args.merge_b:
        rows_a = read_jsonl(args.merge_a)
        rows_b = read_jsonl(args.merge_b)
        ann_a = {str(r["query_id"]): list(r.get("expected_ids") or r.get("ids") or []) for r in rows_a}
        ann_b = {str(r["query_id"]): list(r.get("expected_ids") or r.get("ids") or []) for r in rows_b}
        agreement = compute_annotation_agreement(ann_a, ann_b)
        adj = None
        if args.adjudication:
            adj = {
                str(r["query_id"]): list(r.get("expected_ids") or [])
                for r in read_jsonl(args.adjudication)
            }
        merged, disagreements = merge_annotations(ann_a, ann_b, adj)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(out_dir / "devlex_real_merged.jsonl", merged)
        write_jsonl(out_dir / "devlex_real_disagreements.jsonl", disagreements)
        report = {
            "agreement": agreement,
            "merged_rows": len(merged),
            "disagreements": len(disagreements),
            "min_kappa": args.min_kappa,
            "kappa_pass": agreement["cohen_kappa_exact"] >= args.min_kappa,
        }
        (out_dir / "devlex_real_agreement.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["kappa_pass"]:
            raise SystemExit(1)
        return

    concepts = load_concepts()
    seed_rows, template_rows, stats = build_seed(
        labeled_path=args.labeled,
        query_pool_path=args.query_pool,
        concepts=concepts,
        target_template_size=args.target_template_size,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "devlex_real_seed.jsonl", seed_rows)
    write_jsonl(out_dir / "devlex_real_annotation_template.jsonl", template_rows)
    manifest = {
        "dataset": "DevLex-Real",
        "status": "seed_from_real_stackoverflow_with_silver_labels",
        "source": "Stack Overflow public question titles (CC BY-SA)",
        "cross_family_reference": "data/external/ai_vague_queries_300_qwen3_4b.jsonl",
        "cross_family_set": {
            "train_family_generator": "Qwen4-35B-A3B (same-family training/eval)",
            "cross_family_generator": "Qwen3-4B",
            "queries": 1500,
            "catalog": "data/concepts (verified 300)",
        },
        **stats,
    }
    (out_dir / "devlex_real_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
