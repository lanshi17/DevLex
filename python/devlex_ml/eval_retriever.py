"""Evaluate the DevLex hybrid retriever (dense + FTS5 + optional reranker)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import load_concepts, repo_root
from devlex_ml.eval_encoder import (
    _score_predictions,
    bootstrap_ci,
    classify_seen_split,
    compute_cardinality_metrics,
)
from devlex_ml.multi_concept import ORCPConfig
from devlex_ml.retriever import DevLexRetriever


def _avg_metrics(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    keys = items[0].keys()
    return {k: round(sum(x[k] for x in items) / len(items), 4) for k in keys}


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    arr = sorted(values)
    idx = min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))
    return round(arr[idx], 3)


def evaluate_retriever(
    retriever: DevLexRetriever,
    rows: list[dict[str, Any]],
    *,
    top_k: int = 5,
    multi_concept_strategy: str | None = None,
    seen_concept_ids: set[str] | None = None,
) -> dict[str, Any]:
    if seen_concept_ids is None:
        statuses = {c.get("status") for c in retriever.concepts.values()}
        if "verified" in statuses and len(statuses) > 1:
            seen_concept_ids = {
                cid for cid, c in retriever.concepts.items() if c.get("status") == "verified"
            }

    all_scores: list[dict[str, float]] = []
    per_task: dict[str, list[dict[str, float]]] = {}
    per_seen: dict[str, list[dict[str, float]]] = {}
    cardinality_records: list[tuple[bool, bool]] = []
    latencies_ms: list[float] = []

    for row in rows:
        t0 = time.perf_counter()
        out = retriever.resolve(
            row["query"],
            domain=row.get("domain"),
            mode=row.get("mode", "resolve"),
            top_k=top_k,
            multi_concept_strategy=multi_concept_strategy,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ranked_ids = [r["concept_id"] for r in out["results"]]
        scores = _score_predictions(ranked_ids, row["expected_ids"], k=top_k)
        all_scores.append(scores)
        per_task.setdefault(row.get("task", "unknown"), []).append(scores)
        if seen_concept_ids is not None:
            split = classify_seen_split(row["expected_ids"], seen_concept_ids)
            per_seen.setdefault(split, []).append(scores)
        cardinality_records.append((len(row["expected_ids"]) >= 2, out.get("intent_cardinality") == "1:N"))

    has_multi_gold = any(gold for gold, _ in cardinality_records)
    return {
        "benchmark_count": len(rows),
        "top_k": top_k,
        "retriever": retriever.meta.get("base_model") or "",
        "reranker": retriever.reranker_name,
        "multi_concept_strategy": multi_concept_strategy or retriever.orcp_config.strategy,
        "latency_ms_p50": _percentile(latencies_ms, 0.50),
        "latency_ms_p95": _percentile(latencies_ms, 0.95),
        "benchmark_overall": _avg_metrics(all_scores),
        "benchmark_ci95": bootstrap_ci(all_scores),
        "benchmark_by_task": {t: _avg_metrics(v) for t, v in sorted(per_task.items())},
        "benchmark_by_task_ci95": {t: bootstrap_ci(v) for t, v in sorted(per_task.items())},
        "benchmark_by_seen_split": {s: _avg_metrics(v) for s, v in sorted(per_seen.items())},
        "benchmark_by_seen_split_ci95": {s: bootstrap_ci(v) for s, v in sorted(per_seen.items())},
        "seen_split_counts": {s: len(v) for s, v in sorted(per_seen.items())},
        "cardinality_metrics": compute_cardinality_metrics(cardinality_records) if has_multi_gold else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DevLex hybrid retriever on a JSONL benchmark.")
    parser.add_argument("--db", default=str(repo_root() / "artifacts" / "devlex.sqlite"))
    parser.add_argument("--benchmark", default=str(repo_root() / "data" / "training" / "eval_benchmark.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument("--fts-only", action="store_true")
    parser.add_argument(
        "--multi-concept-strategy",
        choices=["topk", "mmr", "residual"],
        default="topk",
    )
    parser.add_argument("--no-graph", action="store_true", help="Disable taxonomy graph modulation in ORCP.")
    parser.add_argument("--seen-concepts-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.benchmark).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen_ids = (
        {c["concept_id"] for c in load_concepts(args.seen_concepts_dir)}
        if args.seen_concepts_dir
        else None
    )
    orcp_cfg = ORCPConfig(strategy=args.multi_concept_strategy, use_graph=not args.no_graph)
    retriever = DevLexRetriever(
        args.db,
        enable_dense=not args.fts_only,
        device=args.device,
        reranker_model=args.reranker_model,
        candidate_k=args.candidate_k,
        orcp_config=orcp_cfg,
    )
    try:
        report = evaluate_retriever(retriever, rows, top_k=args.top_k, seen_concept_ids=seen_ids)
    finally:
        retriever.close()
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
