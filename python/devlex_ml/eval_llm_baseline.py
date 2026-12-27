"""Controlled terminology mapping baseline harness for strong general LLMs.

Supports Zero-shot, Few-shot, and RAG prompting over the DevLex catalog with
recall, in-taxonomy compliance / OOS-hallucination rate, answer consistency,
P50/P95 latency, and cost-per-1000-calls reporting.  The HTTP client uses an
OpenAI-compatible chat-completions endpoint configured via environment
variables (``DEVLEX_LLM_BASE_URL``, ``DEVLEX_LLM_API_KEY``,
``DEVLEX_LLM_MODEL``); tests inject a mock client.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import load_concepts, repo_root
from devlex_ml.eval_encoder import _score_predictions, bootstrap_ci


def build_concept_lookup(concepts: list[dict[str, Any]]) -> dict[str, str]:
    """Map model-facing terms to concept IDs with explicit priority.

    Priority is concept_id > canonical_term > chinese_term > alias/search
    keyword. A single-pass insertion would let an alias on an earlier-loaded
    concept shadow a later concept's canonical term (e.g. ai.gitops alias
    "Git" shadowing fe.git's canonical "Git").
    """
    lookup: dict[str, str] = {}

    def add(key: Any, cid: str) -> None:
        norm = " ".join(str(key).strip().lower().split())
        if norm and norm not in lookup:
            lookup[norm] = cid

    for c in concepts:
        add(c["concept_id"], str(c["concept_id"]))
    for c in concepts:
        add(c.get("canonical_term", ""), str(c["concept_id"]))
    for c in concepts:
        add(c.get("chinese_term", ""), str(c["concept_id"]))
    for c in concepts:
        cid = str(c["concept_id"])
        for key in [*(c.get("aliases") or []), *(c.get("search_keywords") or [])]:
            add(key, cid)
    return lookup


FEW_SHOT_EXAMPLES = [
    {
        "query": "给 AI 喂上下文",
        "answer": '{"concepts": ["Context Engineering"]}',
    },
    {
        "query": "这个页面看着特别挤、没有呼吸感",
        "answer": '{"concepts": ["Whitespace", "Layout Density"]}',
    },
    {
        "query": "我想让页面有苹果官网那种干净通透的感觉",
        "answer": '{"concepts": ["Glassmorphism", "Visual Hierarchy", "Whitespace"]}',
    },
]


def build_messages(
    mode: str,
    query: str,
    *,
    top_k: int = 5,
    rag_context: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    system = (
        "You map vague developer/design language to the controlled DevLex canonical "
        "concept taxonomy. Reply ONLY as JSON: {\"concepts\": [\"Canonical Term\", ...]} "
        f"with at most {top_k} terms. Only use concepts from the catalog; return an empty "
        "list if nothing fits."
    )
    messages = [{"role": "system", "content": system}]
    if mode == "few_shot":
        for ex in FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": ex["query"]})
            messages.append({"role": "assistant", "content": ex["answer"]})
    elif mode == "rag":
        context_lines = []
        for item in rag_context or []:
            context_lines.append(
                f"- {item.get('concept_id')}: {item.get('canonical_term')} "
                f"({item.get('chinese_term', '')}) — {str(item.get('definition', ''))[:160]}"
            )
        context = "\n".join(context_lines) if context_lines else "(no retrieved candidates)"
        messages.append(
            {
                "role": "user",
                "content": f"Retrieved candidate concepts:\n{context}\n\nQuery: {query}",
            }
        )
        return messages
    elif mode not in {"zero_shot", "few_shot"}:
        raise ValueError(f"Unknown baseline mode: {mode!r}")
    messages.append({"role": "user", "content": query})
    return messages


def extract_prediction_strings(text: str) -> list[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    obj = None
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            obj = None
    if isinstance(obj, dict):
        vals = obj.get("concepts") or obj.get("concept_ids") or obj.get("terms") or []
        if isinstance(vals, str):
            vals = [vals]
        return [str(v).strip() for v in vals if str(v).strip()]
    if isinstance(obj, list):
        return [str(v).strip() for v in obj if str(v).strip()]
    # Fallback: one term per line / bullet.
    out = []
    for line in raw.splitlines():
        line = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip().strip('"\'')
        if line:
            out.append(line)
    return out


def map_predictions(
    prediction_strings: list[str],
    lookup: dict[str, str],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    ids: list[str] = []
    unknown: list[str] = []
    seen: set[str] = set()
    for term in prediction_strings:
        norm = " ".join(term.strip().lower().split())
        cid = lookup.get(norm)
        if cid is None:
            unknown.append(term)
            continue
        if cid not in seen:
            seen.add(cid)
            ids.append(cid)
    return {"concept_ids": ids[:top_k], "unknown_terms": unknown}


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    arr = sorted(values)
    idx = min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))
    return round(arr[idx], 3)


def openai_compatible_client(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: int = 60,
    temperature: float = 0.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = str(data["choices"][0]["message"]["content"])
    usage = data.get("usage") or {}
    return {"text": text, "usage": usage}


def evaluate_llm_baseline(
    rows: list[dict[str, Any]],
    *,
    concepts: list[dict[str, Any]],
    client: Callable[[list[dict[str, str]]], str | dict[str, Any]],
    mode: str = "zero_shot",
    top_k: int = 5,
    repeats: int = 1,
    rag_provider: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    price_per_1m_input: float | None = None,
    price_per_1m_output: float | None = None,
) -> dict[str, Any]:
    lookup = build_concept_lookup(concepts)
    scores: list[dict[str, float]] = []
    per_task: dict[str, list[dict[str, float]]] = {}
    latencies: list[float] = []
    predictions_total = 0
    unknown_total = 0
    rows_with_unknown = 0
    rows_with_prediction = 0
    consistent_rows = 0
    costs: list[float] = []
    samples: list[dict[str, Any]] = []
    for row in rows:
        repeat_ids: list[tuple[str, ...]] = []
        first_text = None
        for rep in range(max(1, repeats)):
            msgs = build_messages(
                mode,
                str(row["query"]),
                top_k=top_k,
                rag_context=(rag_provider(row) if rag_provider is not None else None),
            )
            t0 = time.perf_counter()
            resp = client(msgs)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if isinstance(resp, dict):
                text = str(resp.get("text", ""))
                usage = resp.get("usage") or {}
                cost = resp.get("cost_usd")
                if cost is None and usage and price_per_1m_input is not None:
                    in_tok = int(usage.get("prompt_tokens") or 0)
                    out_tok = int(usage.get("completion_tokens") or 0)
                    cost = (
                        in_tok * (price_per_1m_input or 0.0) / 1_000_000.0
                        + out_tok * (price_per_1m_output or price_per_1m_input or 0.0) / 1_000_000.0
                    )
                if cost is not None:
                    costs.append(float(cost))
            else:
                text = str(resp)
            if rep == 0:
                first_text = text
            mapped = map_predictions(extract_prediction_strings(text), lookup, top_k=top_k)
            repeat_ids.append(tuple(mapped["concept_ids"]))
            if rep == 0:
                pred_ids = mapped["concept_ids"]
                unknown = mapped["unknown_terms"]
                predictions_total += len(pred_ids) + len(unknown)
                unknown_total += len(unknown)
                if unknown:
                    rows_with_unknown += 1
                if pred_ids or unknown:
                    rows_with_prediction += 1
                sc = _score_predictions(pred_ids, row.get("expected_ids") or [], k=top_k)
                scores.append(sc)
                per_task.setdefault(str(row.get("task", "unknown")), []).append(sc)
                if len(samples) < 20:
                    samples.append(
                        {
                            "query": row["query"],
                            "expected_ids": row.get("expected_ids") or [],
                            "predicted_ids": pred_ids,
                            "unknown_terms": unknown,
                            "raw_text": first_text,
                        }
                    )
        if len(set(repeat_ids)) == 1:
            consistent_rows += 1

    def avg(items: list[dict[str, float]]) -> dict[str, float]:
        if not items:
            return {}
        keys = items[0].keys()
        return {k: round(sum(x[k] for x in items) / len(items), 4) for k in keys}

    n = max(1, len(rows))
    return {
        "mode": mode,
        "queries": len(rows),
        "repeats": max(1, repeats),
        "top_k": top_k,
        "benchmark_overall": avg(scores),
        "benchmark_ci95": bootstrap_ci(scores),
        "benchmark_by_task": {t: avg(v) for t, v in sorted(per_task.items())},
        "in_taxonomy_rate": round(
            1.0 - (unknown_total / predictions_total) if predictions_total else 0.0, 4
        ),
        "out_of_taxonomy_rate": round(unknown_total / predictions_total, 4) if predictions_total else 0.0,
        "hallucination_query_rate": round(rows_with_unknown / n, 4),
        "answered_query_rate": round(rows_with_prediction / n, 4),
        "consistency_rate": round(consistent_rows / n, 4),
        "latency_ms_p50": _percentile(latencies, 0.50),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "mean_cost_usd_per_call": round(sum(costs) / len(costs), 6) if costs else None,
        "cost_usd_per_1000_calls": round(1000.0 * sum(costs) / len(costs), 4) if costs else None,
        "sample_outputs": samples,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default=str(repo_root() / "data" / "training" / "eval_benchmark.jsonl"))
    parser.add_argument("--concepts-dir", default=None)
    parser.add_argument("--modes", default="zero_shot,few_shot,rag")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--base-url", default=os.environ.get("DEVLEX_LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("DEVLEX_LLM_API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("DEVLEX_LLM_MODEL", ""))
    parser.add_argument("--price-per-1m-input", type=float, default=None)
    parser.add_argument("--price-per-1m-output", type=float, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    if not args.base_url or not args.api_key or not args.model:
        raise SystemExit(
            "Set DEVLEX_LLM_BASE_URL / DEVLEX_LLM_API_KEY / DEVLEX_LLM_MODEL (or pass flags) "
            "for the OpenAI-compatible baseline endpoint."
        )
    concepts = load_concepts(args.concepts_dir)
    rows = [
        json.loads(line)
        for line in Path(args.benchmark).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    client = lambda msgs: openai_compatible_client(
        msgs,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )

    def rag_provider(row: dict[str, Any]) -> list[dict[str, Any]]:
        tokens = set(re.findall(r"[a-z0-9]+", str(row["query"]).lower()))
        scored = []
        for c in concepts:
            text = " ".join(
                [
                    str(c.get("canonical_term", "")),
                    str(c.get("chinese_term", "")),
                    *(c.get("aliases") or []),
                    str(c.get("definition", "")),
                ]
            ).lower()
            overlap = len(tokens & set(re.findall(r"[a-z0-9]+", text)))
            scored.append((overlap, c))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [c for score, c in scored[:10] if score > 0]

    report = {
        "model": args.model,
        "benchmark_count": len(rows),
        "results": {
            mode: evaluate_llm_baseline(
                rows,
                concepts=concepts,
                client=client,
                mode=mode,
                top_k=args.top_k,
                repeats=args.repeats,
                rag_provider=rag_provider if mode == "rag" else None,
                price_per_1m_input=args.price_per_1m_input,
                price_per_1m_output=args.price_per_1m_output,
            )
            for mode in [m.strip() for m in args.modes.split(",") if m.strip()]
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[devlex-llm-baseline] wrote {out}")


if __name__ == "__main__":
    main()
