"""Offline Teacher Score Cache Generator for DevLex Module 1C (MRL-ListKD).

Combines a high-capacity dense teacher encoder (e.g., Nemotron-3-Embed-8B + v3/v4 LoRA)
with an optional cross-encoder reranker (e.g., Qwen3-Reranker-0.6B) to produce a
compact JSONL cache of top-M candidate soft rankings for each training query.

The resulting cache is consumed by `train_encoder.py` during Matryoshka Listwise
Distillation (MRL-ListKD) to transfer both 8B cross-register breadth and cross-encoder
disambiguation into a lightweight 0.6B student encoder.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

from devlex_ml.catalog import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    DOMAINS,
    detect_model_family,
    format_passage_for_model,
    format_query_for_model,
    load_concepts,
    repo_root,
    resolve_adapter_source,
)
from devlex_ml.eval_encoder import encode_texts
from devlex_ml.reranker import load_reranker
from devlex_ml.train_encoder import _strip_e5_prefix, pooling_for_family


def _concept_rerank_text(c: dict[str, Any]) -> str:
    domain_label = c.get("domain_label") or DOMAINS.get(c["domain"], {}).get("label", c["domain"])
    aliases = ", ".join(c.get("aliases", []))
    slang = ", ".join(c.get("slang", []))
    keywords = ", ".join(c.get("search_keywords", []))
    parts = [
        f"{c['canonical_term']} ({c['chinese_term']})",
        f"Domain: {domain_label} | Type: {c['concept_type']}",
        f"Definition: {c['definition']}",
    ]
    if aliases:
        parts.append(f"Aliases: {aliases}")
    if slang:
        parts.append(f"Slang: {slang}")
    if c.get("disambiguation"):
        parts.append(f"Disambiguation: {c['disambiguation']}")
    if keywords:
        parts.append(f"Keywords: {keywords}")
    return " | ".join(parts)


def _zscore(values: list[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(var)
    if std <= 1e-6:
        return [0.0 for _ in values]
    return [(v - mean) / std for v in values]


def fuse_teacher_scores(
    dense_scores: list[float],
    rerank_scores: list[float] | None = None,
    *,
    dense_weight: float = 0.4,
) -> list[float]:
    """Z-score standardize and linearly fuse dense teacher + reranker scores.

    When ``rerank_scores`` is ``None``, returns standardized dense scores so
    downstream ListKL / Margin-MSE temperatures remain scale-consistent.
    """
    if not dense_scores:
        return []
    z_dense = _zscore(dense_scores)
    if rerank_scores is None:
        return [round(x, 6) for x in z_dense]
    if len(rerank_scores) != len(dense_scores):
        raise ValueError(
            f"rerank_scores length ({len(rerank_scores)}) != dense_scores length ({len(dense_scores)})"
        )
    z_rerank = _zscore(rerank_scores)
    w = min(1.0, max(0.0, float(dense_weight)))
    return [round(w * d + (1.0 - w) * r, 6) for d, r in zip(z_dense, z_rerank)]


def build_teacher_cache_rows(
    train_rows: list[dict[str, Any]],
    concepts: list[dict[str, Any]],
    query_embs: torch.Tensor,
    passage_embs: torch.Tensor,
    *,
    top_m: int = 24,
    reranker: Any | None = None,
    dense_weight: float = 0.4,
    reranker_batch_size: int = 16,
    index_offset: int = 0,
) -> list[dict[str, Any]]:
    """Select top-M candidates per query and score them with dense + optional reranker."""
    if len(train_rows) != query_embs.size(0):
        raise ValueError(
            f"train_rows length ({len(train_rows)}) != query_embs rows ({query_embs.size(0)})"
        )
    if len(concepts) != passage_embs.size(0):
        raise ValueError(
            f"concepts length ({len(concepts)}) != passage_embs rows ({passage_embs.size(0)})"
        )

    concept_ids = [str(c["concept_id"]) for c in concepts]
    id_to_idx = {cid: idx for idx, cid in enumerate(concept_ids)}
    rerank_passages = (
        [_concept_rerank_text(c) for c in concepts] if reranker is not None else None
    )

    sim_matrix = torch.matmul(query_embs.float(), passage_embs.float().T)
    # Always keep gold + every explicit hard negative, even if they exceed top_m.
    max_hn = max((len(r.get("hard_negative_ids") or []) for r in train_rows), default=0)
    eff_m = max(2, min(max(int(top_m), max_hn + 1), len(concepts)))

    cache_rows: list[dict[str, Any]] = []
    for i, row in enumerate(train_rows):
        gold_cid = str(row["concept_id"])
        raw_q = str(row.get("raw_query") or _strip_e5_prefix(str(row["query"])))
        scores = sim_matrix[i]

        # Build candidate set: gold positive first, then explicit hard negatives, then top dense hits
        cand_indices: list[int] = []
        seen_idx: set[int] = set()
        if gold_cid in id_to_idx:
            g_idx = id_to_idx[gold_cid]
            cand_indices.append(g_idx)
            seen_idx.add(g_idx)
        for hn_cid in row.get("hard_negative_ids") or []:
            hn_key = str(hn_cid)
            if hn_key in id_to_idx and id_to_idx[hn_key] not in seen_idx and len(cand_indices) < eff_m:
                idx = id_to_idx[hn_key]
                cand_indices.append(idx)
                seen_idx.add(idx)

        need = eff_m - len(cand_indices)
        if need > 0:
            k_fetch = min(len(concepts), eff_m + len(seen_idx))
            top_dense = torch.topk(scores, k=k_fetch).indices.tolist()
            for idx in top_dense:
                if idx not in seen_idx:
                    cand_indices.append(idx)
                    seen_idx.add(idx)
                    if len(cand_indices) >= eff_m:
                        break

        cand_cids = [concept_ids[idx] for idx in cand_indices]
        dense_sc = [round(float(scores[idx].item()), 6) for idx in cand_indices]

        rerank_sc: list[float] | None = None
        if reranker is not None and rerank_passages is not None:
            passages_i = [rerank_passages[idx] for idx in cand_indices]
            try:
                raw_rr = reranker.score(raw_q, passages_i, batch_size=reranker_batch_size)
            except TypeError:
                raw_rr = reranker.score(raw_q, passages_i)
            rerank_sc = [round(float(x), 6) for x in raw_rr]

        fused = fuse_teacher_scores(dense_sc, rerank_sc, dense_weight=dense_weight)
        out_row: dict[str, Any] = {
            "query_idx": index_offset + i,
            "raw_query": raw_q,
            "concept_id": gold_cid,
            "candidate_ids": cand_cids,
            "teacher_scores": fused,
            "dense_scores": dense_sc,
        }
        if rerank_sc is not None:
            out_row["rerank_scores"] = rerank_sc
        cache_rows.append(out_row)

    return cache_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate offline teacher soft-ranking cache for DevLex MRL-ListKD."
    )
    parser.add_argument(
        "--train-file",
        default=str(repo_root() / "data" / "training_v3" / "train.jsonl"),
        help="Training JSONL file whose queries will be scored.",
    )
    parser.add_argument(
        "--concepts-dir",
        default=str(repo_root() / "data" / "concepts"),
        help="Concept catalog directory to retrieve teacher candidates from.",
    )
    parser.add_argument("--teacher-base-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--teacher-adapter", default=None, help="Optional teacher LoRA adapter path or HF repo.")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--no-reranker", action="store_true", help="Use dense teacher scores only.")
    parser.add_argument("--top-m", type=int, default=24, help="Number of candidates cached per query.")
    parser.add_argument("--dense-weight", type=float, default=0.4, help="Fusion weight on dense teacher score.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for dense encoding.")
    parser.add_argument("--reranker-batch-size", type=int, default=16, help="Batch size for cross-encoder reranker.")
    parser.add_argument("--max-length", type=int, default=192, help="Max sequence length for dense teacher.")
    parser.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for multi-GPU caching.")
    parser.add_argument("--shard-count", type=int, default=1, help="Total number of shards.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", required=True, help="Output JSONL teacher score cache path.")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    concepts = load_concepts(args.concepts_dir)
    all_rows = [
        json.loads(line)
        for line in Path(args.train_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.shard_count < 1 or not (0 <= args.shard_idx < args.shard_count):
        raise ValueError(f"Invalid shard {args.shard_idx}/{args.shard_count}")
    shard_size = math.ceil(len(all_rows) / args.shard_count)
    start = args.shard_idx * shard_size
    end = min(len(all_rows), start + shard_size)
    rows = all_rows[start:end]

    family = detect_model_family(args.teacher_base_model)
    pooling = pooling_for_family(family)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_base_model)
    if family == "qwen3":
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
    load_kwargs: dict[str, Any] = {}
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        load_kwargs["dtype"] = torch.bfloat16

    print(
        f"[devlex-distill] loading teacher {args.teacher_base_model} "
        f"(adapter={args.teacher_adapter}) on {device} | shard {args.shard_idx + 1}/{args.shard_count} ({len(rows)} rows)"
    )
    teacher = AutoModel.from_pretrained(args.teacher_base_model, **load_kwargs).to(device)
    adapter_src = resolve_adapter_source(args.teacher_adapter)
    if adapter_src:
        teacher = PeftModel.from_pretrained(teacher, adapter_src).to(device)
    teacher.eval()

    passages = [format_passage_for_model(c, family=family) for c in concepts]
    passage_embs = encode_texts(
        teacher,
        tokenizer,
        passages,
        device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        pooling=pooling,
    )
    queries = [
        format_query_for_model(
            str(r.get("raw_query") or _strip_e5_prefix(str(r["query"]))),
            domain=r["domain"] if r.get("category") == "confusable_contrast" else None,
            mode=str(r.get("mode", "resolve")),
            family=family,
        )
        for r in rows
    ]
    query_embs = encode_texts(
        teacher,
        tokenizer,
        queries,
        device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        pooling=pooling,
    )
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    reranker = None if args.no_reranker else load_reranker(args.reranker_model, device=device)
    cache_rows = build_teacher_cache_rows(
        rows,
        concepts,
        query_embs,
        passage_embs,
        top_m=args.top_m,
        reranker=reranker,
        dense_weight=args.dense_weight,
        reranker_batch_size=args.reranker_batch_size,
        index_offset=start,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in cache_rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[devlex-distill] wrote {len(cache_rows)} teacher score rows to {out_path}")


if __name__ == "__main__":
    main()
