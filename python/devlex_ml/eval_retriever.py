"""Evaluate the DevLex hybrid retriever (dense + FTS5 + optional reranker)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import repo_root
from devlex_ml.eval_encoder import _score_predictions, bootstrap_ci
from devlex_ml.retriever import DevLexRetriever


def _avg_metrics(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    keys = items[0].keys()
    return {k: round(sum(x[k] for x in items) / len(items), 4) for k in keys}


def evaluate_retriever(
    retriever: DevLexRetriever,
    rows: list[dict[str, Any]],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    all_scores: list[dict[str, float]] = []
    per_task: dict[str, list[dict[str, float]]] = {}
    for row in rows:
        out = retriever.resolve(
            row["query"],
            domain=row.get("domain"),
            mode=row.get("mode", "resolve"),
            top_k=top_k,
        )
        ranked_ids = [r["concept_id"] for r in out["results"]]
        scores = _score_predictions(ranked_ids, row["expected_ids"], k=top_k)
        all_scores.append(scores)
        per_task.setdefault(row.get("task", "unknown"), []).append(scores)
    return {
        "benchmark_count": len(rows),
        "top_k": top_k,
        "retriever": retriever.meta.get("base_model") or "",
        "reranker": retriever.reranker_name,
        "benchmark_overall": _avg_metrics(all_scores),
        "benchmark_ci95": bootstrap_ci(all_scores),
        "benchmark_by_task": {t: _avg_metrics(v) for t, v in sorted(per_task.items())},
        "benchmark_by_task_ci95": {t: bootstrap_ci(v) for t, v in sorted(per_task.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DevLex hybrid retriever on a JSONL benchmark.")
    parser.add_argument("--db", default=str(repo_root() / "artifacts" / "devlex.sqlite"))
    parser.add_argument("--benchmark", default=str(repo_root() / "data" / "training" / "eval_benchmark.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument("--fts-only", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.benchmark).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retriever = DevLexRetriever(
        args.db,
        enable_dense=not args.fts_only,
        device=args.device,
        reranker_model=args.reranker_model,
        candidate_k=args.candidate_k,
    )
    try:
        report = evaluate_retriever(retriever, rows, top_k=args.top_k)
    finally:
        retriever.close()
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
