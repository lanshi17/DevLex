"""Prepare the DevLex v5 benchmark staging assets from v4 dual annotations.

The v4 dual-annotated queries remain the source of truth. This script does not
alter labels; it freezes evaluation splits, extracts adjudication queues, and
records catalog-gap queries so v5 experiments can report both a clean
agreed-only core and a larger sensitivity split.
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

from devlex_ml.build_devlex_real import write_jsonl
from devlex_ml.catalog import repo_root

CONFLICT_STATUSES = {
    "partial_overlap_needs_adjudication",
    "disjoint_needs_adjudication",
}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _adjudication_record(row: dict[str, Any]) -> dict[str, Any]:
    a = row["annotator_a"]
    b = row["annotator_b"]
    return {
        "query_id": row["query_id"],
        "query": row["query"],
        "source": row["source"],
        "license": row["license"],
        "link": row["link"],
        "source_domains": row["source_domains"],
        "merge_status": row["merge_status"],
        "adjudication_reason": (
            "conflict_both_mapped"
            if row["merge_status"] in CONFLICT_STATUSES
            else "single_annotator_mapped"
        ),
        "task_a": a["task"],
        "task_b": b["task"],
        "domain_a": a["domain"],
        "domain_b": b["domain"],
        "confidence_a": a["confidence"],
        "confidence_b": b["confidence"],
        "raw_ids_a": a["expected_ids_raw"],
        "raw_ids_b": b["expected_ids_raw"],
        "mapped_ids_a": row["mapped_ids_a"],
        "mapped_ids_b": row["mapped_ids_b"],
        "intersection": row["expected_ids_intersection"],
        "unresolved_a": a["unresolved_labels"],
        "unresolved_b": b["unresolved_labels"],
        "aliases_a": a["accepted_aliases"],
        "aliases_b": b["accepted_aliases"],
        "notes_a": a["notes"],
        "notes_b": b["notes"],
    }


def _catalog_gap_record(row: dict[str, Any]) -> dict[str, Any]:
    a = row["annotator_a"]
    b = row["annotator_b"]
    unresolved = sorted(set(a["unresolved_labels"]) | set(b["unresolved_labels"]))
    return {
        "query_id": row["query_id"],
        "query": row["query"],
        "source": row["source"],
        "license": row["license"],
        "link": row["link"],
        "source_domains": row["source_domains"],
        "task_a": a["task"],
        "task_b": b["task"],
        "domain_a": a["domain"],
        "domain_b": b["domain"],
        "raw_ids_a": a["expected_ids_raw"],
        "raw_ids_b": b["expected_ids_raw"],
        "unresolved_labels": unresolved,
        "notes_a": a["notes"],
        "notes_b": b["notes"],
    }


def prepare_v5_benchmark(
    dual_annotations_path: str | Path | None = None,
    eval_all_path: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    root = repo_root()
    dual_path = (
        Path(dual_annotations_path)
        if dual_annotations_path
        else root / "data" / "eval_v4" / "devlex_real_dual_annotations.jsonl"
    )
    eval_path = (
        Path(eval_all_path)
        if eval_all_path
        else root / "data" / "eval_v4" / "devlex_real_eval.jsonl"
    )
    out = Path(out_dir) if out_dir else root / "data" / "eval_v5"
    out.mkdir(parents=True, exist_ok=True)
    dual_rows = read_jsonl(dual_path)
    eval_rows = read_jsonl(eval_path)
    by_qid = {row["query_id"]: row for row in dual_rows}
    conflicts = [
        row for row in dual_rows if row["merge_status"] in CONFLICT_STATUSES
    ]
    single_mapped = [
        row for row in dual_rows if row["merge_status"] == "single_annotator_mapped"
    ]
    adjudication_rows = [
        row for row in dual_rows if row.get("needs_adjudication")
    ]
    oos_rows = [
        row for row in dual_rows if row["merge_status"] == "out_of_taxonomy_only"
    ]
    agreed_eval = [
        row for row in eval_rows if row.get("merge_status") == "agreed"
    ]
    both_mapped_eval = [
        row
        for row in eval_rows
        if row.get("merge_status")
        in {"agreed"} | CONFLICT_STATUSES
    ]
    adjudication_queue = [_adjudication_record(row) for row in adjudication_rows]
    catalog_gap_queue = [_catalog_gap_record(row) for row in oos_rows]
    write_jsonl(out / "devlex_real_v5_adjudication_queue.jsonl", adjudication_queue)
    write_jsonl(out / "devlex_real_v5_catalog_gap_queue.jsonl", catalog_gap_queue)
    write_jsonl(out / "devlex_real_v5_eval_all.jsonl", eval_rows)
    write_jsonl(out / "devlex_real_v5_eval_agreed_only.jsonl", agreed_eval)
    write_jsonl(out / "devlex_real_v5_eval_both_mapped.jsonl", both_mapped_eval)
    manifest = {
        "dataset": "DevLex-Real-v5",
        "status": "benchmark_prepared_pending_adjudication",
        "source_dual_annotations": str(dual_path),
        "source_eval": str(eval_path),
        "source_queries": len(dual_rows),
        "eval_ready_all": len(eval_rows),
        "eval_ready_agreed_only": len(agreed_eval),
        "eval_ready_both_mapped": len(both_mapped_eval),
        "adjudication_queue": len(adjudication_queue),
        "adjudication_breakdown": {
            "both_mapped_conflicts": len(conflicts),
            "single_annotator_mapped": len(single_mapped),
        },
        "catalog_gap_queue": len(catalog_gap_queue),
        "merge_status_counts": dict(
            Counter(row["merge_status"] for row in dual_rows)
        ),
        "recommended_primary_eval": "devlex_real_v5_eval_agreed_only.jsonl",
        "recommended_sensitivity_eval": [
            "devlex_real_v5_eval_both_mapped.jsonl",
            "devlex_real_v5_eval_all.jsonl",
        ],
        "warnings": [
            "agreed_only has 138 queries; all has 326; both_mapped has 217.",
            "79 both-mapped conflicts and 109 single-annotator-mapped rows need adjudication before expanding the clean core.",
            "174 out-of-taxonomy rows require catalog expansion or relabeling; keep them separate from taxonomy-constrained recall.",
        ],
        "outputs": {
            "adjudication_queue": "devlex_real_v5_adjudication_queue.jsonl",
            "catalog_gap_queue": "devlex_real_v5_catalog_gap_queue.jsonl",
            "eval_all": "devlex_real_v5_eval_all.jsonl",
            "eval_agreed_only": "devlex_real_v5_eval_agreed_only.jsonl",
            "eval_both_mapped": "devlex_real_v5_eval_both_mapped.jsonl",
        },
    }
    manifest_path = out / "devlex_real_v5_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dual-annotations", default=None)
    parser.add_argument("--eval-all", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    manifest = prepare_v5_benchmark(
        dual_annotations_path=args.dual_annotations,
        eval_all_path=args.eval_all,
        out_dir=args.out_dir,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
