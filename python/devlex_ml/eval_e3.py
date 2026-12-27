"""E3 zero-training evaluation of multi-concept retrieval strategies.

Encodes the concept catalog and benchmark queries once, then compares
``topk``, ``mmr``, ``residual_no_graph`` (ORCP without taxonomy modulation), and
``residual`` (ORCP with related/confusable graph) on the same dense candidate
pool. Reports per-task metrics, cardinality F1, bootstrap CIs, and selection
latency P50/P95.
"""

from __future__ import annotations

import argparse
import json
import sys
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
from devlex_ml.eval_encoder import encode_texts, evaluate_model, truncate_and_normalize
from devlex_ml.multi_concept import ORCPConfig
from devlex_ml.train_encoder import pooling_for_family

STRATEGY_CONFIGS: dict[str, ORCPConfig] = {
    "topk": ORCPConfig(strategy="topk"),
    "mmr": ORCPConfig(strategy="mmr"),
    "residual_no_graph": ORCPConfig(strategy="residual", use_graph=False),
    "residual": ORCPConfig(strategy="residual", use_graph=True),
}


def build_strategy_configs(
    names: list[str],
    *,
    alpha: float | None = None,
    beta: float | None = None,
    stop_ratio: float | None = None,
    gamma_rel: float | None = None,
    gamma_conf: float | None = None,
    lambda_red: float | None = None,
    mmr_lambda: float | None = None,
) -> dict[str, ORCPConfig]:
    out: dict[str, ORCPConfig] = {}
    for name in names:
        key = name.strip()
        if not key:
            continue
        base = STRATEGY_CONFIGS.get(key)
        if base is None:
            raise ValueError(f"Unknown E3 strategy {key!r}; expected one of {sorted(STRATEGY_CONFIGS)}")
        overrides: dict[str, Any] = {}
        if alpha is not None:
            overrides["alpha"] = alpha
        if beta is not None:
            overrides["beta"] = beta
        if stop_ratio is not None:
            overrides["stop_ratio"] = stop_ratio
        if gamma_rel is not None:
            overrides["gamma_rel"] = gamma_rel
        if gamma_conf is not None:
            overrides["gamma_conf"] = gamma_conf
        if lambda_red is not None:
            overrides["lambda_red"] = lambda_red
        if mmr_lambda is not None:
            overrides["mmr_lambda"] = mmr_lambda
        out[key] = ORCPConfig(
            strategy=base.strategy,
            alpha=overrides.get("alpha", base.alpha),
            beta=overrides.get("beta", base.beta),
            gamma_rel=overrides.get("gamma_rel", base.gamma_rel),
            gamma_conf=overrides.get("gamma_conf", base.gamma_conf),
            lambda_red=overrides.get("lambda_red", base.lambda_red),
            stop_ratio=overrides.get("stop_ratio", base.stop_ratio),
            mmr_lambda=overrides.get("mmr_lambda", base.mmr_lambda),
            use_graph=base.use_graph,
        )
    return out


def build_sweep_configs(
    *,
    stop_ratios: list[float] | None = None,
    alphas: list[float] | None = None,
    betas: list[float] | None = None,
) -> dict[str, ORCPConfig]:
    """Build residual ORCP configs over a small stop_ratio / alpha / beta grid."""
    stops = stop_ratios or [0.58]
    alpha_vals = alphas or [0.55]
    beta_vals = betas or [0.60]
    out: dict[str, ORCPConfig] = {}
    for stop in stops:
        for alpha in alpha_vals:
            for beta in beta_vals:
                name = f"residual_stop{stop:g}_alpha{alpha:g}_beta{beta:g}"
                out[name] = ORCPConfig(
                    strategy="residual",
                    stop_ratio=float(stop),
                    alpha=float(alpha),
                    beta=float(beta),
                    use_graph=True,
                )
    return out


def load_encoder_and_tokenizer(
    base_model_name: str,
    adapter: str,
    device: torch.device,
) -> tuple[Any, Any, str, str]:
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
    model = PeftModel.from_pretrained(base_model, adapter).to(device)
    model.eval()
    return model, tokenizer, family, pooling


def evaluate_e3(
    *,
    base_model_name: str,
    adapter: str,
    concepts: list[dict[str, Any]],
    benchmark_rows: list[dict[str, Any]],
    device: torch.device,
    strategy_names: list[str],
    candidate_k: int = 30,
    eval_dim: int | None = None,
    label: str | None = None,
    strategy_overrides: dict[str, Any] | None = None,
    extra_strategy_configs: dict[str, ORCPConfig] | None = None,
) -> dict[str, Any]:
    model, tokenizer, family, pooling = load_encoder_and_tokenizer(base_model_name, adapter, device)
    passages = [format_passage_for_model(c, family=family) for c in concepts]
    query_texts = [
        format_query_for_model(
            r["query"],
            domain=r.get("domain"),
            mode=r.get("mode", "resolve"),
            family=family,
        )
        for r in benchmark_rows
    ]
    passage_emb = encode_texts(model, tokenizer, passages, device, pooling=pooling)
    query_emb = encode_texts(model, tokenizer, query_texts, device, pooling=pooling)
    passage_emb = truncate_and_normalize(passage_emb, eval_dim)
    query_emb = truncate_and_normalize(query_emb, eval_dim)

    strategy_cfgs = build_strategy_configs(
        strategy_names,
        **(strategy_overrides or {}),
    )
    if extra_strategy_configs:
        strategy_cfgs.update(extra_strategy_configs)
    results: dict[str, Any] = {}
    for name, cfg in strategy_cfgs.items():
        res = evaluate_model(
            model,
            tokenizer,
            concepts,
            benchmark_rows,
            [],
            device,
            family=family,
            pooling=pooling,
            orcp_config=cfg,
            candidate_k=candidate_k,
            eval_dim=eval_dim,
            precomputed_passage_emb=passage_emb,
            precomputed_query_emb=query_emb,
        )
        res.pop("sample_outputs", None)
        results[name] = res
    return {
        "label": label or Path(str(adapter)).parent.name,
        "base_model": base_model_name,
        "adapter": str(Path(str(adapter)).resolve()),
        "concepts_count": len(concepts),
        "benchmark_count": len(benchmark_rows),
        "eval_dim": results[strategy_names[0]]["eval_dim"] if strategy_names else eval_dim,
        "candidate_k": candidate_k,
        "strategies": results,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        f"# E3 Multi-Concept Retrieval Evaluation: {report.get('label')}",
        "",
        f"- Base model: `{report.get('base_model')}`",
        f"- Adapter: `{report.get('adapter')}`",
        f"- Catalog concepts: {report.get('concepts_count')} | Benchmark queries: {report.get('benchmark_count')}",
        f"- Candidate pool K: {report.get('candidate_k')}",
        "",
        "## Overall",
        "",
        "| Strategy | R@1 | R@5 | multi-R@5 | NDCG@5 | Cardinality F1 | P50 ms | P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, res in report.get("strategies", {}).items():
        ov = res.get("benchmark_overall", {})
        card = (res.get("cardinality_metrics") or {}).get("f1")
        lines.append(
            f"| {name} | {ov.get('r1', 0):.4f} | {ov.get('r5', 0):.4f} | "
            f"{ov.get('multi_r5', 0):.4f} | {ov.get('ndcg5', 0):.4f} | "
            f"{card if card is not None else 'N/A'} | "
            f"{res.get('selection_latency_ms_p50', 0):.3f} | {res.get('selection_latency_ms_p95', 0):.3f} |"
        )
    lines += ["", "## By Task", ""]
    for task in ("one_to_one", "one_to_many", "disambiguation", "reverse_search"):
        lines += [
            f"### {task}",
            "",
            "| Strategy | R@1 | R@5 | multi-R@5 | MRR@5 | NDCG@5 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, res in report.get("strategies", {}).items():
            vals = (res.get("benchmark_by_task") or {}).get(task)
            if not vals:
                continue
            lines.append(
                f"| {name} | {vals.get('r1', 0):.4f} | {vals.get('r5', 0):.4f} | "
                f"{vals.get('multi_r5', 0):.4f} | {vals.get('mrr5', 0):.4f} | {vals.get('ndcg5', 0):.4f} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E3 zero-training ORCP/MMR/Top-K evaluation.")
    parser.add_argument("--config", default=None, help="Optional YAML modeling config.")
    parser.add_argument("--base-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--concepts-dir", default=str(repo_root() / "data" / "concepts_v3"))
    parser.add_argument("--benchmark", default=str(repo_root() / "data" / "training" / "eval_benchmark.jsonl"))
    parser.add_argument("--strategies", default="topk,mmr,residual_no_graph,residual")
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--eval-dim", type=int, default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--stop-ratio", type=float, default=None)
    parser.add_argument("--gamma-rel", type=float, default=None)
    parser.add_argument("--gamma-conf", type=float, default=None)
    parser.add_argument("--lambda-red", type=float, default=None)
    parser.add_argument("--mmr-lambda", type=float, default=None)
    parser.add_argument("--sweep-stop-ratios", default=None, help="Comma list, e.g. 0.15,0.25,0.4,0.58.")
    parser.add_argument("--sweep-alphas", default=None, help="Comma list, e.g. 0.55,0.8.")
    parser.add_argument("--sweep-betas", default=None, help="Comma list, e.g. 0.4,0.6.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    base_model_name = args.base_model
    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        base_model_name = str((cfg.get("model") or {}).get("name_or_path", base_model_name))
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = load_concepts(args.concepts_dir)
    benchmark_rows = [
        json.loads(line)
        for line in Path(args.benchmark).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    overrides = {
        "alpha": args.alpha,
        "beta": args.beta,
        "stop_ratio": args.stop_ratio,
        "gamma_rel": args.gamma_rel,
        "gamma_conf": args.gamma_conf,
        "lambda_red": args.lambda_red,
        "mmr_lambda": args.mmr_lambda,
    }
    report = evaluate_e3(
        base_model_name=base_model_name,
        adapter=args.adapter,
        concepts=concepts,
        benchmark_rows=benchmark_rows,
        device=device,
        strategy_names=[x for x in args.strategies.split(",") if x.strip()],
        candidate_k=args.candidate_k,
        eval_dim=args.eval_dim,
        label=args.label,
        strategy_overrides={k: v for k, v in overrides.items() if v is not None},
        extra_strategy_configs=(
            build_sweep_configs(
                stop_ratios=[float(x) for x in args.sweep_stop_ratios.split(",") if x.strip()],
                alphas=[float(x) for x in args.sweep_alphas.split(",") if x.strip()] if args.sweep_alphas else None,
                betas=[float(x) for x in args.sweep_betas.split(",") if x.strip()] if args.sweep_betas else None,
            )
            if args.sweep_stop_ratios
            else None
        ),
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, out_path.with_suffix(".md"))
    print(f"[devlex-eval-e3] wrote {out_path} ({len(report['strategies'])} strategies)")


if __name__ == "__main__":
    main()
