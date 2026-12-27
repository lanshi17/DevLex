"""Run the strong-LLM baseline CLI against a local mock server on v5 splits.

This validates the end-to-end v5 benchmark flow without external API calls:
split loading -> v3_ext catalog mapping -> mock OpenAI-compatible HTTP calls ->
zero_shot/few_shot/RAG prompts -> metrics, consistency, latency and cost report.
The mock oracle deliberately returns wrong catalog concepts for every
`--wrong-every` row and OOS/unknown terms for every `--oos-every` row that is
not already assigned wrong-injection (wrong takes precedence on collision), so
the scoring and hallucination paths are exercised, not just all-perfect
responses.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import load_concepts, repo_root
from devlex_ml.eval_encoder import _score_predictions
from devlex_ml.eval_llm_baseline import build_concept_lookup

SPLIT_FILES = {
    "agreed_only": "devlex_real_v5_eval_agreed_only.jsonl",
    "both_mapped": "devlex_real_v5_eval_both_mapped.jsonl",
    "all": "devlex_real_v5_eval_all.jsonl",
}


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_mock_responses(
    rows: list[dict[str, Any]],
    concepts: list[dict[str, Any]],
    *,
    oos_every: int = 10,
    wrong_every: int = 0,
) -> tuple[dict[str, dict[str, list[str]]], list[dict[str, Any]]]:
    """Build deterministic mock responses and expected per-row scoring records."""
    canonical = {str(c["concept_id"]): str(c["canonical_term"]) for c in concepts}
    lookup = build_concept_lookup(concepts)
    ordered_ids = sorted(canonical)

    def term_for(cid: str) -> str:
        term = canonical[cid]
        norm = " ".join(term.strip().lower().split())
        if lookup.get(norm) == cid:
            return term
        # Canonical-term collisions (e.g. two concepts named "Modem") are
        # unresolvable from the text alone; emit the catalog ID for the oracle.
        return cid

    responses: dict[str, dict[str, list[str]]] = {}
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        query = str(row["query"])
        expected_ids = [str(x) for x in (row.get("expected_ids") or [])]
        is_wrong = bool(wrong_every and idx % wrong_every == 0)
        if is_wrong:
            expected_set = set(expected_ids)
            wrong_candidates = [cid for cid in ordered_ids if cid not in expected_set]
            if not wrong_candidates:
                is_wrong = False
        is_oos = bool(oos_every and idx % oos_every == 0 and not is_wrong)
        if is_wrong:
            wrong_id = wrong_candidates[0]
            terms = [term_for(wrong_id)]
            pred_ids = [wrong_id]
            unknown_count = 0
        else:
            pred_ids = list(expected_ids)
            terms = [term_for(cid) for cid in expected_ids]
            unknown_count = 1 if is_oos else 0
            if is_oos:
                terms.append(f"Unmapped Mock Concept {idx}")
        if query in responses:
            raise ValueError(f"Duplicate benchmark query cannot be keyed by query: {query!r}")
        responses[query] = {"concepts": terms}
        records.append(
            {
                "query": query,
                "expected_ids": expected_ids,
                "predicted_ids": pred_ids,
                "unknown_count": unknown_count,
                "kind": "wrong" if is_wrong else ("oos" if is_oos else "oracle"),
            }
        )
    return responses, records


def expected_baseline_metrics(
    records: list[dict[str, Any]],
    *,
    price_per_1m_input: float = 1.0,
    price_per_1m_output: float = 2.0,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
) -> dict[str, Any]:
    scores = [
        _score_predictions(
            rec["predicted_ids"],
            rec["expected_ids"],
            k=5,
        )
        for rec in records
    ]
    n = max(1, len(records))
    mapped_total = sum(len(rec["predicted_ids"]) for rec in records)
    unknown_total = sum(int(rec["unknown_count"]) for rec in records)
    pred_total = mapped_total + unknown_total
    rows_with_unknown = sum(1 for rec in records if rec["unknown_count"] > 0)
    rows_with_prediction = sum(
        1 for rec in records if rec["predicted_ids"] or rec["unknown_count"]
    )
    call_cost = (
        prompt_tokens * price_per_1m_input / 1_000_000.0
        + completion_tokens * price_per_1m_output / 1_000_000.0
    )
    return {
        "r1": round(sum(s["r1"] for s in scores) / n, 4),
        "r5": round(sum(s["r5"] for s in scores) / n, 4),
        "ndcg5": round(sum(s["ndcg5"] for s in scores) / n, 4),
        "in_taxonomy_rate": round(mapped_total / pred_total, 4) if pred_total else 0.0,
        "out_of_taxonomy_rate": round(unknown_total / pred_total, 4) if pred_total else 0.0,
        "hallucination_query_rate": round(rows_with_unknown / n, 4),
        "answered_query_rate": round(rows_with_prediction / n, 4),
        "consistency_rate": 1.0,
        "mean_cost_usd_per_call": round(call_cost, 6),
        "cost_usd_per_1000_calls": round(1000.0 * call_cost, 4),
    }


def _run_one_split(
    split: str,
    *,
    root: Path,
    out_dir: Path,
    concepts: list[dict[str, Any]],
    modes: list[str],
    repeats: int,
    top_k: int,
    oos_every: int,
    wrong_every: int,
) -> dict[str, Any]:
    sys.path.insert(0, str(root / "tests"))
    from mock_openai_server import MockOpenAIServer

    rows = _read_jsonl(root / "data" / "eval_v5" / SPLIT_FILES[split])
    valid_ids = {str(c["concept_id"]) for c in concepts}
    for row in rows:
        if not row.get("expected_ids"):
            raise ValueError(f"{split}: {row.get('query_id')} missing expected_ids")
        bad = [cid for cid in row["expected_ids"] if cid not in valid_ids]
        if bad:
            raise ValueError(f"{split}: {row['query_id']} has unknown ids {bad}")
    responses, records = build_mock_responses(
        rows, concepts, oos_every=oos_every, wrong_every=wrong_every
    )
    expected = expected_baseline_metrics(records)
    output_path = out_dir / f"{split}_llm_baseline.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "python")
    with MockOpenAIServer(
        responses,
        expected_api_key="mock-v5-key",
        expected_model="mock-v5-strong-llm",
    ) as server:
        env["DEVLEX_LLM_BASE_URL"] = server.base_url
        env["DEVLEX_LLM_API_KEY"] = "mock-v5-key"
        env["DEVLEX_LLM_MODEL"] = "mock-v5-strong-llm"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "devlex_ml.eval_llm_baseline",
                "--benchmark",
                str(root / "data" / "eval_v5" / SPLIT_FILES[split]),
                "--concepts-dir",
                str(root / "data" / "concepts_v3_ext"),
                "--modes",
                ",".join(modes),
                "--top-k",
                str(top_k),
                "--repeats",
                str(repeats),
                "--price-per-1m-input",
                "1.0",
                "--price-per-1m-output",
                "2.0",
                "--output",
                str(output_path),
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{split} baseline CLI failed rc={proc.returncode}\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )
        request_count = len(server.requests)
        auth_ok = all(r["authorization"] == "Bearer mock-v5-key" for r in server.requests)
        model_ok = all(r["model"] == "mock-v5-strong-llm" for r in server.requests)
        path_ok = all(r["path"] == "/v1/chat/completions" for r in server.requests)
        rag_prompt_ok = any(
            "Retrieved candidate concepts:" in str(r["messages"][-1]["content"])
            for r in server.requests
        )
        message_lengths = {len(r["messages"]) for r in server.requests}
        expected_requests = len(rows) * len(modes) * repeats
        if request_count != expected_requests:
            raise AssertionError(
                f"{split}: request count {request_count} != expected {expected_requests}"
            )
        if not (auth_ok and model_ok and path_ok and rag_prompt_ok):
            raise AssertionError(
                f"{split}: protocol check failed auth={auth_ok} model={model_ok} "
                f"path={path_ok} rag_prompt={rag_prompt_ok}"
            )
    report = json.loads(output_path.read_text(encoding="utf-8"))
    if report.get("model") != "mock-v5-strong-llm":
        raise AssertionError(f"{split}: wrong model in report")
    if report.get("benchmark_count") != len(rows):
        raise AssertionError(f"{split}: wrong benchmark_count")
    if set(report.get("results", {})) != set(modes):
        raise AssertionError(f"{split}: modes mismatch")
    mode_checks: dict[str, Any] = {}
    for mode in modes:
        result = report["results"][mode]
        checks = {
            "queries": result["queries"] == len(rows),
            "repeats": result["repeats"] == repeats,
            "top_k": result["top_k"] == top_k,
            "r1": abs(result["benchmark_overall"]["r1"] - expected["r1"]) < 1e-6,
            "r5": abs(result["benchmark_overall"]["r5"] - expected["r5"]) < 1e-6,
            "ndcg5": abs(result["benchmark_overall"]["ndcg5"] - expected["ndcg5"]) < 1e-6,
            "in_taxonomy": abs(result["in_taxonomy_rate"] - expected["in_taxonomy_rate"]) < 1e-6,
            "out_of_taxonomy": abs(
                result["out_of_taxonomy_rate"] - expected["out_of_taxonomy_rate"]
            )
            < 1e-6,
            "hallucination": abs(
                result["hallucination_query_rate"] - expected["hallucination_query_rate"]
            )
            < 1e-6,
            "answered": abs(result["answered_query_rate"] - expected["answered_query_rate"]) < 1e-6,
            "consistency": abs(result["consistency_rate"] - 1.0) < 1e-6,
            "cost": abs(result["cost_usd_per_1000_calls"] - expected["cost_usd_per_1000_calls"])
            < 1e-6,
            "latency": result["latency_ms_p50"] is not None and result["latency_ms_p50"] >= 0,
            "sample_outputs": len(result["sample_outputs"]) == min(20, len(rows)),
        }
        failed = [k for k, ok in checks.items() if not ok]
        if failed:
            raise AssertionError(
                f"{split}/{mode}: failed checks {failed}; "
                f"expected={expected}; actual="
                f"{ {k: result[k] for k in expected if k in result} }"
            )
        mode_checks[mode] = {
            "passed": True,
            "r1": result["benchmark_overall"]["r1"],
            "r5": result["benchmark_overall"]["r5"],
            "ndcg5": result["benchmark_overall"]["ndcg5"],
            "in_taxonomy_rate": result["in_taxonomy_rate"],
            "out_of_taxonomy_rate": result["out_of_taxonomy_rate"],
            "hallucination_query_rate": result["hallucination_query_rate"],
            "consistency_rate": result["consistency_rate"],
            "latency_ms_p50": result["latency_ms_p50"],
            "cost_usd_per_1000_calls": result["cost_usd_per_1000_calls"],
        }
    return {
        "split": split,
        "file": SPLIT_FILES[split],
        "queries": len(rows),
        "mock_profile": {
            "oos_every": oos_every,
            "wrong_every": wrong_every,
            "wrong_queries": sum(1 for r in records if r["kind"] == "wrong"),
            "oos_queries": sum(1 for r in records if r["kind"] == "oos"),
        },
        "request_count": request_count,
        "request_check": {
            "expected": expected_requests,
            "auth_ok": auth_ok,
            "model_ok": model_ok,
            "path_ok": path_ok,
            "rag_prompt_ok": rag_prompt_ok,
            "message_lengths": sorted(message_lengths),
        },
        "expected_metrics": expected,
        "mode_results": mode_checks,
        "report": str(output_path),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", default="agreed_only,both_mapped,all")
    parser.add_argument(
        "--out-dir",
        default=str(repo_root() / "artifacts" / "runs" / "v5-mock-baseline"),
    )
    parser.add_argument("--modes", default="zero_shot,few_shot,rag")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--oos-every", type=int, default=10)
    parser.add_argument("--wrong-every", type=int, default=7)
    args = parser.parse_args(argv)
    root = repo_root()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    concepts = load_concepts(profile="v3_ext")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    split_results = []
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if split not in SPLIT_FILES:
            raise ValueError(f"Unknown split {split!r}")
        result = _run_one_split(
            split,
            root=root,
            out_dir=out_dir,
            concepts=concepts,
            modes=modes,
            repeats=args.repeats,
            top_k=args.top_k,
            oos_every=args.oos_every,
            wrong_every=args.wrong_every,
        )
        split_results.append(result)
        print(
            f"[v5-mock-baseline] {split}: {result['queries']} queries, "
            f"{result['request_count']} HTTP requests, all checks passed"
        )
    summary = {
        "suite": "v5-mock-llm-baseline",
        "catalog_profile": "v3_ext",
        "catalog_size": len(concepts),
        "modes": modes,
        "repeats": args.repeats,
        "top_k": args.top_k,
        "mock_profile": {"oos_every": args.oos_every, "wrong_every": args.wrong_every},
        "checks_passed": True,
        "splits": split_results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[v5-mock-baseline] wrote {summary_path}")


if __name__ == "__main__":
    main()
