"""Evaluate base vs PEFT LoRA fine-tuned DevLex encoder on unseen retrieval benchmarks.

Metrics reported:
  - Recall@1, Recall@3, Recall@5, MRR@5, NDCG@5 (overall and per task)
  - 1:N Vague UI multi-concept Recall@5
  - Reverse Terminology Search Recall@5
  - Confusable Hard-Negative separation margin & win rate
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import yaml
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

from devlex_ml.catalog import (
    DEFAULT_EMBEDDING_MODEL,
    detect_model_family,
    format_passage_for_model,
    format_query_for_model,
    load_concepts,
    repo_root,
)
from devlex_ml.multi_concept import ORCPConfig, build_concept_graph, select_multi_concepts
from devlex_ml.train_encoder import _strip_e5_prefix, pool_and_normalize, pooling_for_family


@torch.no_grad()
def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 192,
    pooling: str = "mean",
) -> torch.Tensor:
    model.eval()
    chunks: list[torch.Tensor] = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for i in range(0, len(texts), batch_size):
        tok = tokenizer(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tok = {k: v.to(device) for k, v in tok.items()}
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(**tok)
            emb = pool_and_normalize(out.last_hidden_state, tok["attention_mask"], pooling=pooling)
        chunks.append(emb.float().cpu())
    return torch.cat(chunks, dim=0)


def _score_predictions(
    ranked_ids: list[str],
    expected_ids: list[str],
    k: int = 5,
) -> dict[str, float]:
    expected = set(expected_ids)
    top_k = ranked_ids[:k]
    r1 = 1.0 if ranked_ids and ranked_ids[0] in expected else 0.0
    r3 = 1.0 if any(cid in expected for cid in ranked_ids[:3]) else 0.0
    r5 = 1.0 if any(cid in expected for cid in top_k) else 0.0
    # Multi-concept recall (for 1:N and reverse search)
    multi_r5 = len(expected.intersection(top_k)) / max(1, min(len(expected), k))

    mrr = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in expected:
            mrr = 1.0 / rank
            break

    dcg = sum(1.0 / math.log2(rank + 1) for rank, cid in enumerate(top_k, start=1) if cid in expected)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return {"r1": r1, "r3": r3, "r5": r5, "multi_r5": multi_r5, "mrr5": mrr, "ndcg5": ndcg}


def bootstrap_ci(
    scores: list[dict[str, float]],
    *,
    n_resamples: int = 2000,
    seed: int = 1234,
) -> dict[str, dict[str, float]]:
    """Bootstrap 95% confidence intervals over benchmark queries (deterministic)."""
    if not scores or n_resamples <= 0:
        return {}
    keys = sorted(scores[0].keys())
    values = {k: [float(item[k]) for item in scores] for k in keys}
    n = len(scores)
    rng = random.Random(seed)
    sampled = {k: [] for k in keys}
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        for k in keys:
            sampled[k].append(sum(values[k][i] for i in idx) / n)
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        arr = sorted(sampled[k])
        lo_idx = int(0.025 * (n_resamples - 1))
        hi_idx = int(0.975 * (n_resamples - 1))
        out[k] = {
            "mean": round(sum(values[k]) / n, 4),
            "ci95_low": round(arr[lo_idx], 4),
            "ci95_high": round(arr[hi_idx], 4),
        }
    return out


def truncate_and_normalize(emb: torch.Tensor, dim: int | None) -> torch.Tensor:
    """Optionally slice Matryoshka prefix dimension and re-apply L2 normalization."""
    if dim is None or dim <= 0 or dim >= emb.size(-1):
        return emb
    sliced = emb[..., :dim]
    norms = torch.linalg.norm(sliced, dim=-1, keepdim=True).clamp(min=1e-12)
    return sliced / norms


def compute_geometry_drift(
    base_emb: torch.Tensor,
    ft_emb: torch.Tensor,
    concept_ids: list[str],
    seen_concept_ids: set[str] | None = None,
) -> dict[str, float]:
    """Measure passage manifold drift (1 - cos) between base and fine-tuned encoders."""
    cos = (base_emb * ft_emb).sum(dim=-1).clamp(-1.0, 1.0)
    drift = 1.0 - cos
    out: dict[str, float] = {"overall_mean_drift": round(float(drift.mean().item()), 6)}
    if seen_concept_ids:
        seen_idx = [i for i, cid in enumerate(concept_ids) if cid in seen_concept_ids]
        unseen_idx = [i for i, cid in enumerate(concept_ids) if cid not in seen_concept_ids]
        if seen_idx:
            out["seen_mean_drift"] = round(float(drift[seen_idx].mean().item()), 6)
        if unseen_idx:
            out["unseen_mean_drift"] = round(float(drift[unseen_idx].mean().item()), 6)
    return out


def classify_seen_split(expected_ids: list[str], seen_concept_ids: set[str]) -> str:
    hits = [cid in seen_concept_ids for cid in expected_ids]
    if hits and all(hits):
        return "seen"
    if not any(hits):
        return "unseen"
    return "mixed"


def compute_cardinality_metrics(records: list[tuple[bool, bool]]) -> dict[str, float] | None:
    """Binary precision/recall/F1 for detecting 1:N multi-concept queries."""
    if not records:
        return None
    tp = sum(1 for gold, pred in records if gold and pred)
    fp = sum(1 for gold, pred in records if (not gold) and pred)
    fn = sum(1 for gold, pred in records if gold and (not pred))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = sum(1 for gold, pred in records if gold == pred) / len(records)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "gold_multi_count": sum(1 for gold, _ in records if gold),
        "pred_multi_count": sum(1 for _, pred in records if pred),
    }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    arr = sorted(values)
    idx = min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))
    return round(arr[idx], 3)


def evaluate_model(
    model: torch.nn.Module,
    tokenizer: Any,
    concepts: list[dict[str, Any]],
    benchmark_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    device: torch.device,
    family: str = "e5",
    pooling: str = "mean",
    *,
    seen_concept_ids: set[str] | None = None,
    multi_concept_strategy: str = "topk",
    orcp_config: ORCPConfig | None = None,
    candidate_k: int = 30,
    eval_dim: int | None = None,
    return_passage_emb: bool = False,
    precomputed_passage_emb: torch.Tensor | None = None,
    precomputed_query_emb: torch.Tensor | None = None,
    return_query_emb: bool = False,
) -> dict[str, Any]:
    passages = [format_passage_for_model(c, family=family) for c in concepts]
    concept_ids = [c["concept_id"] for c in concepts]
    id_to_idx = {cid: idx for idx, cid in enumerate(concept_ids)}
    raw_passage_emb = (
        precomputed_passage_emb
        if precomputed_passage_emb is not None
        else encode_texts(model, tokenizer, passages, device, pooling=pooling)
    )
    passage_emb = truncate_and_normalize(raw_passage_emb, eval_dim)

    if seen_concept_ids is None:
        statuses = {c.get("status") for c in concepts}
        if "verified" in statuses and len(statuses) > 1:
            seen_concept_ids = {c["concept_id"] for c in concepts if c.get("status") == "verified"}

    cfg = orcp_config or ORCPConfig(strategy=multi_concept_strategy)
    related_adj, confusable_adj = (
        build_concept_graph(concepts) if (cfg.strategy != "topk" and cfg.use_graph) else ({}, {})
    )

    # 1. Unseen realistic benchmark (1:1, 1:N, disambiguation, reverse, or ai_vague)
    if precomputed_query_emb is not None:
        raw_q_emb = precomputed_query_emb
    else:
        b_queries = [
            format_query_for_model(r["query"], domain=r.get("domain"), mode=r.get("mode", "resolve"), family=family)
            for r in benchmark_rows
        ]
        raw_q_emb = encode_texts(model, tokenizer, b_queries, device, pooling=pooling)
    b_q_emb = truncate_and_normalize(raw_q_emb, eval_dim)
    sim_b = torch.matmul(b_q_emb, passage_emb.T)

    per_task: dict[str, list[dict[str, float]]] = {}
    per_seen: dict[str, list[dict[str, float]]] = {}
    all_scores: list[dict[str, float]] = []
    cardinality_records: list[tuple[bool, bool]] = []
    disamb_margins: list[float] = []
    disamb_wins = 0
    disamb_total = 0
    selection_latencies_ms: list[float] = []
    sample_outputs: list[dict[str, Any]] = []

    for i, row in enumerate(benchmark_rows):
        scores = sim_b[i]
        # Respect domain filter when specified
        dom = row.get("domain")
        if dom:
            mask = torch.tensor([0.0 if c["domain"] == dom else -1e4 for c in concepts])
            scores_ranked = scores + mask
        else:
            scores_ranked = scores
        t0 = time.perf_counter()
        top_idx = torch.argsort(scores_ranked, descending=True).tolist()
        if cfg.strategy == "topk":
            ranked_ids = [concept_ids[j] for j in top_idx[:10]]
            pred_multi = False
            if len(top_idx) >= 2:
                r1_sim = max(float(scores[top_idx[0]]), 1e-6)
                pred_multi = (float(scores[top_idx[1]]) / r1_sim) >= cfg.stop_ratio
        else:
            pool_idx = top_idx[: min(max(candidate_k, 10), len(top_idx))]
            if dom:
                pool_idx = [j for j in pool_idx if concepts[j]["domain"] == dom] or pool_idx
            pool_cids = [concept_ids[j] for j in pool_idx]
            pool_embs = passage_emb[pool_idx]
            pool_priors = [float(scores_ranked[j]) for j in pool_idx]
            sel_mode = "disambiguate" if row.get("task") == "disambiguation" else str(row.get("mode", "resolve"))
            sel = select_multi_concepts(
                b_q_emb[i],
                pool_cids,
                pool_embs,
                pool_priors,
                top_k=min(10, len(pool_cids)),
                related_adj=related_adj,
                confusable_adj=confusable_adj,
                mode=sel_mode,
                config=cfg,
            )
            ranked_ids = [item["concept_id"] for item in sel["selected"]]
            pred_multi = sel["intent_cardinality"] == "1:N"
        selection_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        sc = _score_predictions(ranked_ids, row["expected_ids"], k=5)
        all_scores.append(sc)
        per_task.setdefault(row["task"], []).append(sc)
        if seen_concept_ids is not None:
            split = classify_seen_split(row["expected_ids"], seen_concept_ids)
            per_seen.setdefault(split, []).append(sc)
        cardinality_records.append((len(row["expected_ids"]) >= 2, pred_multi))

        for hn_id in row.get("hard_negative_ids", []):
            pos_id = row["expected_ids"][0]
            margin = float(scores[id_to_idx[pos_id]] - scores[id_to_idx[hn_id]])
            disamb_margins.append(margin)
            disamb_total += 1
            if margin > 0:
                disamb_wins += 1

        if row["task"] in {"one_to_many", "reverse_search", "disambiguation"}:
            sample_outputs.append(
                {
                    "task": row["task"],
                    "query": row["query"],
                    "expected": row["expected_ids"],
                    "top5": [
                        {
                            "id": cid,
                            "term": concepts[id_to_idx[cid]]["canonical_term"],
                            "score": round(float(scores_ranked[id_to_idx[cid]]), 4),
                        }
                        for cid in ranked_ids[:5]
                    ],
                }
            )

    def avg_metrics(items: list[dict[str, float]]) -> dict[str, float]:
        if not items:
            return {}
        keys = items[0].keys()
        return {k: round(sum(x[k] for x in items) / len(items), 4) for k in keys}

    # 2. Validation split hard-negative separation
    val_margins: list[float] = []
    val_wins = 0
    val_r1 = 0
    if val_rows:
        if family == "e5":
            vq = [r["query"] for r in val_rows]
        else:
            vq = [
                format_query_for_model(
                    r.get("raw_query") or _strip_e5_prefix(r["query"]),
                    domain=r["domain"] if r.get("category") == "confusable_contrast" else None,
                    mode=r.get("mode", "resolve"),
                    family=family,
                )
                for r in val_rows
            ]
        vq_emb = truncate_and_normalize(
            encode_texts(model, tokenizer, vq, device, pooling=pooling),
            eval_dim,
        )
        sim_v = torch.matmul(vq_emb, passage_emb.T)
        for i, row in enumerate(val_rows):
            pos_idx = id_to_idx[row["concept_id"]]
            top1 = int(torch.argmax(sim_v[i]).item())
            if top1 == pos_idx:
                val_r1 += 1
            for hn_id in row.get("hard_negative_ids", []):
                if hn_id in id_to_idx:
                    m = float(sim_v[i, pos_idx] - sim_v[i, id_to_idx[hn_id]])
                    val_margins.append(m)
                    if m > 0:
                        val_wins += 1

    has_multi_gold = any(gold for gold, _ in cardinality_records)
    result: dict[str, Any] = {
        "eval_dim": eval_dim or int(passage_emb.size(-1)),
        "multi_concept_strategy": cfg.strategy,
        "orcp_use_graph": bool(cfg.use_graph),
        "selection_latency_ms_p50": _percentile(selection_latencies_ms, 0.50),
        "selection_latency_ms_p95": _percentile(selection_latencies_ms, 0.95),
        "benchmark_overall": avg_metrics(all_scores),
        "benchmark_ci95": bootstrap_ci(all_scores),
        "benchmark_by_task": {t: avg_metrics(v) for t, v in sorted(per_task.items())},
        "benchmark_by_task_ci95": {t: bootstrap_ci(v) for t, v in sorted(per_task.items())},
        "benchmark_by_seen_split": {s: avg_metrics(v) for s, v in sorted(per_seen.items())},
        "benchmark_by_seen_split_ci95": {s: bootstrap_ci(v) for s, v in sorted(per_seen.items())},
        "seen_split_counts": {s: len(v) for s, v in sorted(per_seen.items())},
        "cardinality_metrics": compute_cardinality_metrics(cardinality_records) if has_multi_gold else None,
        "disambiguation_hard_neg_win_rate": round(disamb_wins / disamb_total, 4) if disamb_total else None,
        "disambiguation_avg_margin": round(sum(disamb_margins) / len(disamb_margins), 4) if disamb_margins else None,
        "val_recall_at_1": round(val_r1 / len(val_rows), 4) if val_rows else None,
        "val_hard_neg_win_rate": round(val_wins / len(val_margins), 4) if val_margins else None,
        "val_hard_neg_avg_margin": round(sum(val_margins) / len(val_margins), 4) if val_margins else None,
        "sample_outputs": sample_outputs,
    }
    if return_passage_emb:
        result["_passage_emb"] = raw_passage_emb if eval_dim is None else passage_emb
    if return_query_emb:
        result["_query_emb"] = raw_q_emb if eval_dim is None else b_q_emb
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs LoRA fine-tuned DevLex encoder.")
    parser.add_argument("--config", default=None, help="Optional YAML training config.")
    parser.add_argument("--base-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--adapter", required=True, help="Path to trained LoRA adapter directory.")
    parser.add_argument("--concepts-dir", default=None)
    parser.add_argument("--seen-concepts-dir", default=None, help="Optional catalog dir defining training-seen concepts (e.g. data/concepts).")
    parser.add_argument("--benchmark", default=None)
    parser.add_argument("--val-file", default=None)
    parser.add_argument(
        "--multi-concept-strategy",
        choices=["topk", "mmr", "residual"],
        default="topk",
        help="Multi-concept selection strategy (topk, mmr, or ORCP residual).",
    )
    parser.add_argument("--no-graph", action="store_true", help="Disable taxonomy graph modulation in ORCP.")
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--eval-dim", type=int, default=None, help="Optional Matryoshka embedding prefix dimension.")
    parser.add_argument(
        "--eval-dims",
        default=None,
        help="Optional comma-separated Matryoshka dimensions for single-pass Pareto evaluation (e.g. 128,256,512,1024).",
    )
    parser.add_argument("--output", required=True, help="Output JSON path (also writes sibling .md).")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    base_model_name = args.base_model
    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        base_model_name = str((cfg.get("model") or {}).get("name_or_path", base_model_name))

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = load_concepts(args.concepts_dir)
    seen_ids = (
        {c["concept_id"] for c in load_concepts(args.seen_concepts_dir)}
        if args.seen_concepts_dir
        else None
    )
    bench_path = Path(args.benchmark) if args.benchmark else repo_root() / "data" / "training" / "eval_benchmark.jsonl"
    val_path = Path(args.val_file) if args.val_file else repo_root() / "data" / "training" / "val.jsonl"

    benchmark_rows = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_rows = (
        [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if val_path.is_file()
        else []
    )

    orcp_cfg = ORCPConfig(strategy=args.multi_concept_strategy, use_graph=not args.no_graph)

    family = detect_model_family(base_model_name)
    pooling = pooling_for_family(family)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if family == "qwen3":
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
    load_kwargs: dict[str, Any] = {}
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        load_kwargs["dtype"] = torch.bfloat16
    base_model = AutoModel.from_pretrained(base_model_name, **load_kwargs).to(device)
    base_metrics = evaluate_model(
        base_model,
        tokenizer,
        concepts,
        benchmark_rows,
        val_rows,
        device,
        family=family,
        pooling=pooling,
        seen_concept_ids=seen_ids,
        orcp_config=orcp_cfg,
        candidate_k=args.candidate_k,
        eval_dim=args.eval_dim,
        return_passage_emb=True,
    )
    base_passage_emb = base_metrics.pop("_passage_emb")

    lora_model = PeftModel.from_pretrained(base_model, args.adapter).to(device)
    lora_metrics = evaluate_model(
        lora_model,
        tokenizer,
        concepts,
        benchmark_rows,
        val_rows,
        device,
        family=family,
        pooling=pooling,
        seen_concept_ids=seen_ids,
        orcp_config=orcp_cfg,
        candidate_k=args.candidate_k,
        eval_dim=args.eval_dim,
        return_passage_emb=True,
        return_query_emb=bool(args.eval_dims),
    )
    lora_passage_emb = lora_metrics.pop("_passage_emb")
    lora_query_emb = lora_metrics.pop("_query_emb", None)

    mrl_pareto: dict[str, Any] = {}
    if args.eval_dims and lora_query_emb is not None:
        dims = [int(x.strip()) for x in str(args.eval_dims).split(",") if x.strip()]
        for d in dims:
            if d <= 0 or d > lora_passage_emb.size(-1):
                continue
            d_res = evaluate_model(
                lora_model,
                tokenizer,
                concepts,
                benchmark_rows,
                [],
                device,
                family=family,
                pooling=pooling,
                seen_concept_ids=seen_ids,
                orcp_config=orcp_cfg,
                candidate_k=args.candidate_k,
                eval_dim=d,
                precomputed_passage_emb=lora_passage_emb,
                precomputed_query_emb=lora_query_emb,
            )
            mrl_pareto[str(d)] = {
                "overall": d_res["benchmark_overall"],
                "by_seen_split": d_res["benchmark_by_seen_split"],
            }

    effective_seen = seen_ids
    if effective_seen is None:
        statuses = {c.get("status") for c in concepts}
        if "verified" in statuses and len(statuses) > 1:
            effective_seen = {c["concept_id"] for c in concepts if c.get("status") == "verified"}
    geometry_drift = compute_geometry_drift(
        base_passage_emb,
        lora_passage_emb,
        [c["concept_id"] for c in concepts],
        seen_concept_ids=effective_seen,
    )

    report = {
        "base_model": base_model_name,
        "adapter": str(Path(args.adapter).resolve()),
        "concepts_count": len(concepts),
        "benchmark_count": len(benchmark_rows),
        "val_count": len(val_rows),
        "multi_concept_strategy": orcp_cfg.strategy,
        "eval_dim": lora_metrics["eval_dim"],
        "geometry_drift": geometry_drift,
        "mrl_pareto": mrl_pareto or None,
        "base": base_metrics,
        "finetuned": lora_metrics,
        "delta": {
            "benchmark_r1": round(lora_metrics["benchmark_overall"]["r1"] - base_metrics["benchmark_overall"]["r1"], 4),
            "benchmark_mrr5": round(lora_metrics["benchmark_overall"]["mrr5"] - base_metrics["benchmark_overall"]["mrr5"], 4),
            "benchmark_ndcg5": round(lora_metrics["benchmark_overall"]["ndcg5"] - base_metrics["benchmark_overall"]["ndcg5"], 4),
            "val_r1": round((lora_metrics["val_recall_at_1"] or 0) - (base_metrics["val_recall_at_1"] or 0), 4),
            "val_hard_neg_margin": round(
                (lora_metrics["val_hard_neg_avg_margin"] or 0) - (base_metrics["val_hard_neg_avg_margin"] or 0), 4
            ),
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _fmt_opt(value: Any, signed: bool = False) -> str:
        if value is None:
            return "N/A"
        return f"{value:+.4f}" if signed else f"{value:.4f}"

    val_r1_delta = (
        lora_metrics["val_recall_at_1"] - base_metrics["val_recall_at_1"]
        if lora_metrics["val_recall_at_1"] is not None and base_metrics["val_recall_at_1"] is not None
        else None
    )
    val_win_delta = (
        lora_metrics["val_hard_neg_win_rate"] - base_metrics["val_hard_neg_win_rate"]
        if lora_metrics["val_hard_neg_win_rate"] is not None
        and base_metrics["val_hard_neg_win_rate"] is not None
        else None
    )

    md = [
        "# DevLex Encoder Evaluation Report",
        "",
        f"- Base model: `{base_model_name}`",
        f"- LoRA adapter: `{args.adapter}`",
        f"- Catalog concepts: `{len(concepts)}` | Unseen benchmark: `{len(benchmark_rows)}` | Val split: `{len(val_rows)}`",
        "",
        f"| Metric | Base `{base_model_name}` | DevLex LoRA Fine-Tuned | Delta |",
        "|---|---:|---:|---:|",
        f"| Unseen Benchmark Recall@1 | {base_metrics['benchmark_overall']['r1']:.4f} | {lora_metrics['benchmark_overall']['r1']:.4f} | {report['delta']['benchmark_r1']:+.4f} |",
        f"| Unseen Benchmark Recall@5 | {base_metrics['benchmark_overall']['r5']:.4f} | {lora_metrics['benchmark_overall']['r5']:.4f} | {lora_metrics['benchmark_overall']['r5'] - base_metrics['benchmark_overall']['r5']:+.4f} |",
        f"| Unseen Benchmark MRR@5 | {base_metrics['benchmark_overall']['mrr5']:.4f} | {lora_metrics['benchmark_overall']['mrr5']:.4f} | {report['delta']['benchmark_mrr5']:+.4f} |",
        f"| Unseen Benchmark NDCG@5 | {base_metrics['benchmark_overall']['ndcg5']:.4f} | {lora_metrics['benchmark_overall']['ndcg5']:.4f} | {report['delta']['benchmark_ndcg5']:+.4f} |",
        f"| Val Split Recall@1 | {_fmt_opt(base_metrics['val_recall_at_1'])} | {_fmt_opt(lora_metrics['val_recall_at_1'])} | {_fmt_opt(val_r1_delta, signed=True)} |",
        f"| Val Hard-Neg Win Rate | {_fmt_opt(base_metrics['val_hard_neg_win_rate'])} | {_fmt_opt(lora_metrics['val_hard_neg_win_rate'])} | {_fmt_opt(val_win_delta, signed=True)} |",
        f"| Val Hard-Neg Margin (cos) | {_fmt_opt(base_metrics['val_hard_neg_avg_margin'])} | {_fmt_opt(lora_metrics['val_hard_neg_avg_margin'])} | {report['delta']['val_hard_neg_margin']:+.4f} |",
        "",
        "## Task Breakdown (Fine-Tuned)",
        "",
    ]
    for task, vals in lora_metrics["benchmark_by_task"].items():
        md.append(
            f"- **{task}**: R@1={vals['r1']:.4f}, R@5={vals['r5']:.4f}, multi-R@5={vals['multi_r5']:.4f}, "
            f"MRR@5={vals['mrr5']:.4f}, NDCG@5={vals['ndcg5']:.4f}"
        )
    if lora_metrics.get("benchmark_by_seen_split"):
        md.extend(["", "## Seen vs Unseen Concept Generalization", ""])
        for split, vals in lora_metrics["benchmark_by_seen_split"].items():
            bvals = base_metrics["benchmark_by_seen_split"].get(split, {})
            cnt = lora_metrics["seen_split_counts"].get(split, 0)
            b_r1 = bvals.get("r1", 0.0)
            md.append(
                f"- **{split}** (n={cnt}): Base R@1={b_r1:.4f} -> LoRA R@1={vals['r1']:.4f} "
                f"({vals['r1'] - b_r1:+.4f}), R@5={vals['r5']:.4f}, NDCG@5={vals['ndcg5']:.4f}"
            )
    if mrl_pareto:
        md.extend(
            [
                "",
                "## Matryoshka Dimension Pareto",
                "",
                "| Dim | R@1 | R@5 | MRR@5 | NDCG@5 |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for d_key, d_info in mrl_pareto.items():
            ov = d_info["overall"]
            md.append(
                f"| {d_key} | {ov['r1']:.4f} | {ov['r5']:.4f} | {ov['mrr5']:.4f} | {ov['ndcg5']:.4f} |"
            )
    md.extend(
        [
            "",
            "## Passage Geometry Drift (Base vs Fine-Tuned)",
            "",
            f"- `geometry_drift`: `{json.dumps(geometry_drift)}`",
        ]
    )
    out_path.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
