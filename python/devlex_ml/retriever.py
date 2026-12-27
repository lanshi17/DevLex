"""DevLex Hybrid Retriever: Dense (LoRA multilingual-e5-small) + SQLite FTS5 (BM25 + RRF).

Supports:
  - 1:1 jargon -> canonical term
  - 1:N vague UI/design symptom -> multiple related canonical concepts
  - N:1 multiple community slang expressions -> same canonical concept
  - Domain filtering & confusable-term disambiguation
  - Reverse Terminology Search -> concepts + Dribbble/Behance/Awwwards/GitHub keywords
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

from devlex_ml.catalog import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    DOMAINS,
    detect_model_family,
    format_query_for_model,
    repo_root,
)
from devlex_ml.eval_encoder import encode_texts
from devlex_ml.index_sqlite import cjk_tokenize, unpack_f32, unpack_int8
from devlex_ml.multi_concept import ORCPConfig, build_concept_graph, select_multi_concepts
from devlex_ml.reranker import load_reranker
from devlex_ml.train_encoder import pooling_for_family


class DevLexRetriever:
    def __init__(
        self,
        db_path: str | Path,
        *,
        base_model: str | None = None,
        adapter_dir: str | Path | None = None,
        device: str | None = None,
        enable_dense: bool = True,
        reranker: Any | None = None,
        reranker_model: str | None = None,
        candidate_k: int = 30,
        multi_concept_strategy: str = "topk",
        orcp_config: ORCPConfig | None = None,
        dense_dim: int | None = None,
        onnx_model_dir: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.is_file():
            raise FileNotFoundError(f"SQLite index not found: {self.db_path}")

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.meta = {row["key"]: row["value"] for row in self.conn.execute("SELECT key, value FROM index_meta")}

        self.concepts: dict[str, dict[str, Any]] = {}
        for row in self.conn.execute("SELECT * FROM concepts"):
            self.concepts[row["concept_id"]] = {
                "concept_id": row["concept_id"],
                "canonical_term": row["canonical_term"],
                "chinese_term": row["chinese_term"],
                "domain": row["domain"],
                "domain_label": row["domain_label"],
                "priority": row["priority"],
                "concept_type": row["concept_type"],
                "register": row["register"],
                "aliases": json.loads(row["aliases_json"]),
                "slang": json.loads(row["slang_json"]),
                "slang_records": json.loads(row["slang_records_json"]),
                "definition": row["definition"],
                "related_terms": json.loads(row["related_terms_json"]),
                "confusable_terms": json.loads(row["confusable_terms_json"]),
                "disambiguation": row["disambiguation"],
                "search_keywords": json.loads(row["search_keywords_json"]),
                "source": json.loads(row["source_json"]),
                "status": row["status"],
            }

        self.emb_ids: list[str] = []
        vecs: list[list[float]] = []
        self.dense_dim = dense_dim
        mrl_loaded = False
        if dense_dim is not None:
            try:
                mrl_rows = self.conn.execute(
                    "SELECT concept_id, dtype, scale, vector FROM concept_embeddings_mrl WHERE dim = ?",
                    (int(dense_dim),),
                ).fetchall()
            except sqlite3.OperationalError:
                mrl_rows = []
            if mrl_rows:
                for row in mrl_rows:
                    self.emb_ids.append(row["concept_id"])
                    if row["dtype"] == "int8":
                        vecs.append(unpack_int8(row["vector"], row["scale"] or 1.0))
                    else:
                        vecs.append(unpack_f32(row["vector"]))
                mrl_loaded = True
        if not mrl_loaded:
            for row in self.conn.execute("SELECT concept_id, vector FROM concept_embeddings"):
                self.emb_ids.append(row["concept_id"])
                vecs.append(unpack_f32(row["vector"]))
            self.dense_dim = None
        self.emb_id_to_idx = {cid: idx for idx, cid in enumerate(self.emb_ids)}
        self.emb_matrix = torch.tensor(vecs, dtype=torch.float32) if vecs else None
        self.related_adj, self.confusable_adj = build_concept_graph(self.concepts)
        if orcp_config is not None:
            self.orcp_config = orcp_config
        else:
            self.orcp_config = ORCPConfig(strategy=multi_concept_strategy)

        self.tokenizer = None
        self.model = None
        self.onnx_encoder = None
        self.family = "e5"
        self.pooling = "mean"
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if enable_dense and self.emb_matrix is not None:
            bm = base_model or self.meta.get("base_model") or DEFAULT_EMBEDDING_MODEL
            ad = str(adapter_dir) if adapter_dir else (self.meta.get("adapter_dir") or None)
            self.family = detect_model_family(bm)
            self.pooling = pooling_for_family(self.family)
            onnx_dir = onnx_model_dir or self.meta.get("onnx_model_dir") or None
            if onnx_dir:
                from devlex_ml.onnx_encoder import OnnxEncoder

                self.onnx_encoder = OnnxEncoder(onnx_dir)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(bm)
                if self.family == "qwen3":
                    self.tokenizer.padding_side = "left"
                    if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
                        self.tokenizer.pad_token = self.tokenizer.eos_token
                load_kwargs: dict[str, Any] = {}
                if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
                    load_kwargs["dtype"] = torch.bfloat16
                model = AutoModel.from_pretrained(bm, **load_kwargs).to(self.device)
                if ad:
                    model = PeftModel.from_pretrained(model, ad).to(self.device)
                self.model = model.eval()
        self.candidate_k = max(1, int(candidate_k))
        if reranker is not None and reranker_model is not None:
            raise ValueError("Pass either reranker or reranker_model, not both")
        self.reranker = (
            reranker
            if reranker is not None
            else (load_reranker(reranker_model, device=self.device) if reranker_model else None)
        )
        self.reranker_name = (
            self.reranker.model_name
            if self.reranker is not None and hasattr(self.reranker, "model_name")
            else (self.reranker.__class__.__name__ if self.reranker is not None else None)
        )

    def close(self) -> None:
        self.conn.close()

    def _fts_search(self, query: str, domain: str | None, limit: int = 25) -> list[tuple[str, float]]:
        tokens = cjk_tokenize(query).split()
        # Keep unique tokens up to 24 for a clean FTS5 OR query
        uniq: list[str] = []
        seen: set[str] = set()
        for t in tokens:
            if t not in seen:
                seen.add(t)
                uniq.append(t)
            if len(uniq) >= 24:
                break
        if not uniq:
            return []
        fts_expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in uniq if t.replace('"', ""))
        if not fts_expr:
            return []
        sql = (
            "SELECT concept_id, bm25(concepts_fts, 10.0, 8.0, 6.0, 7.0, 2.0, 5.0) AS score "
            "FROM concepts_fts WHERE concepts_fts MATCH ?"
        )
        params: list[Any] = [fts_expr]
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " ORDER BY score ASC LIMIT ?"
        params.append(limit)
        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(r["concept_id"], float(-r["score"])) for r in rows]

    def _encode_query(self, query: str, domain: str | None, mode: str) -> torch.Tensor | None:
        if self.onnx_encoder is not None and self.emb_matrix is not None:
            q_text = format_query_for_model(query, domain=domain, mode=mode, family=self.family)
            return self.onnx_encoder.encode_texts([q_text], output_dim=self.dense_dim)[0]
        if self.model is None or self.tokenizer is None or self.emb_matrix is None:
            return None
        q_text = format_query_for_model(query, domain=domain, mode=mode, family=self.family)
        return encode_texts(self.model, self.tokenizer, [q_text], self.device, pooling=self.pooling)[0]

    def _dense_search(
        self,
        query: str,
        domain: str | None,
        mode: str,
        limit: int = 25,
        q_emb: torch.Tensor | None = None,
    ) -> list[tuple[str, float]]:
        if self.emb_matrix is None:
            return []
        if q_emb is None:
            q_emb = self._encode_query(query, domain, mode)
        if q_emb is None:
            return []
        sims = torch.matmul(self.emb_matrix, q_emb).tolist()
        scored = [
            (cid, float(s))
            for cid, s in zip(self.emb_ids, sims)
            if (domain is None or self.concepts[cid]["domain"] == domain)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    @staticmethod
    def _concept_rerank_text(c: dict[str, Any]) -> str:
        aliases = ", ".join(c.get("aliases", []))
        slang = ", ".join(c.get("slang", []))
        keywords = ", ".join(c.get("search_keywords", []))
        parts = [
            f"{c['canonical_term']} ({c['chinese_term']})",
            f"Domain: {c['domain_label']} | Type: {c['concept_type']}",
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

    def resolve(
        self,
        query: str,
        *,
        domain: str | None = None,
        mode: str = "resolve",
        top_k: int = 5,
        multi_concept_strategy: str | None = None,
    ) -> dict[str, Any]:
        if domain and domain not in DOMAINS:
            raise ValueError(f"Unknown domain {domain!r}; expected one of {sorted(DOMAINS)}")
        top_k = max(1, min(int(top_k), 15))
        search_limit = max(top_k, self.candidate_k)
        q_norm = query.strip().lower()

        q_emb = self._encode_query(query, domain, mode)
        dense_hits = self._dense_search(query, domain, mode, limit=search_limit, q_emb=q_emb)
        fts_hits = self._fts_search(query, domain, limit=search_limit)

        dense_rank = {cid: idx + 1 for idx, (cid, _) in enumerate(dense_hits)}
        dense_sim = {cid: sc for cid, sc in dense_hits}
        fts_rank = {cid: idx + 1 for idx, (cid, _) in enumerate(fts_hits)}
        fts_score = {cid: sc for cid, sc in fts_hits}

        candidate_ids = set(dense_rank) | set(fts_rank)
        # Exact canonical / alias / slang match boost
        exact_hits: set[str] = set()
        for cid, c in self.concepts.items():
            if domain and c["domain"] != domain:
                continue
            forms = [c["canonical_term"], c["chinese_term"], *c["aliases"], *c["slang"]]
            if any(f.strip().lower() == q_norm for f in forms):
                exact_hits.add(cid)
                candidate_ids.add(cid)

        # Hybrid Reciprocal Rank Fusion (Dense weighted slightly higher for semantic/fuzzy queries)
        rrf_k = 40.0
        fused: list[tuple[str, float]] = []
        for cid in candidate_ids:
            score = 0.0
            if cid in dense_rank:
                score += 1.4 / (rrf_k + dense_rank[cid]) + 0.03 * max(0.0, dense_sim[cid])
            if cid in fts_rank:
                score += 1.0 / (rrf_k + fts_rank[cid])
            if cid in exact_hits:
                score += 0.12
            fused.append((cid, score))

        fused.sort(key=lambda x: x[1], reverse=True)
        rerank_scores: dict[str, float] = {}
        if self.reranker is not None and fused:
            pool = fused[:search_limit]
            passages = [self._concept_rerank_text(self.concepts[cid]) for cid, _ in pool]
            raw_scores = self.reranker.score(query, passages)
            if len(raw_scores) != len(pool):
                raise ValueError(
                    f"Reranker returned {len(raw_scores)} scores for {len(pool)} candidates"
                )
            rerank_scores = {cid: float(sc) for (cid, _), sc in zip(pool, raw_scores)}
            fused_rank = {cid: idx for idx, (cid, _) in enumerate(fused)}
            pool.sort(key=lambda item: (rerank_scores[item[0]], -fused_rank[item[0]]), reverse=True)
            fused = pool + fused[len(pool) :]

        pool_items = fused[:search_limit]
        pool_cids = [cid for cid, _ in pool_items]
        pool_priors = [
            float(rerank_scores[cid]) if cid in rerank_scores else float(sc)
            for cid, sc in pool_items
        ]

        cfg = (
            ORCPConfig(
                strategy=multi_concept_strategy,
                alpha=self.orcp_config.alpha,
                beta=self.orcp_config.beta,
                gamma_rel=self.orcp_config.gamma_rel,
                gamma_conf=self.orcp_config.gamma_conf,
                lambda_red=self.orcp_config.lambda_red,
                stop_ratio=self.orcp_config.stop_ratio,
                mmr_lambda=self.orcp_config.mmr_lambda,
                use_graph=self.orcp_config.use_graph,
            )
            if multi_concept_strategy is not None
            else self.orcp_config
        )
        pool_embs = None
        if (
            q_emb is not None
            and self.emb_matrix is not None
            and pool_cids
            and all(cid in self.emb_id_to_idx for cid in pool_cids)
        ):
            idx_list = [self.emb_id_to_idx[cid] for cid in pool_cids]
            pool_embs = self.emb_matrix[idx_list]

        selection = select_multi_concepts(
            q_emb,
            pool_cids,
            pool_embs,
            pool_priors,
            top_k=top_k,
            related_adj=self.related_adj,
            confusable_adj=self.confusable_adj,
            mode=mode,
            config=cfg,
        )

        results: list[dict[str, Any]] = []
        reverse_keywords: list[str] = []
        seen_kw: set[str] = set()

        for sel in selection["selected"]:
            cid = sel["concept_id"]
            score = sel["score"]
            c = self.concepts[cid]
            for kw in c["search_keywords"]:
                if kw.lower() not in seen_kw:
                    seen_kw.add(kw.lower())
                    reverse_keywords.append(kw)
            results.append(
                {
                    "concept_id": cid,
                    "canonical_term": c["canonical_term"],
                    "chinese_term": c["chinese_term"],
                    "domain": c["domain"],
                    "domain_label": c["domain_label"],
                    "concept_type": c["concept_type"],
                    "register": c["register"],
                    "score": round(score, 5),
                    "signals": {
                        "dense_cosine": round(dense_sim[cid], 4) if cid in dense_sim else None,
                        "fts_bm25": round(fts_score[cid], 4) if cid in fts_score else None,
                        "exact_match": cid in exact_hits,
                        "rerank_score": round(rerank_scores[cid], 4) if cid in rerank_scores else None,
                        "residual_sim": round(sel["residual_sim"], 4) if sel["residual_sim"] is not None else None,
                        "graph_adjustment": round(sel["graph_adjustment"], 4),
                    },
                    "definition": c["definition"],
                    "aliases": c["aliases"],
                    "slang": c["slang"],
                    "related_terms": c["related_terms"],
                    "confusable_terms": c["confusable_terms"],
                    "disambiguation": c["disambiguation"],
                    "search_keywords": c["search_keywords"],
                }
            )

        disambiguation_warnings = [
            {
                "concept_id": w["concept_id"],
                "canonical_term": self.concepts[w["concept_id"]]["canonical_term"],
                "chinese_term": self.concepts[w["concept_id"]]["chinese_term"],
                "confused_with": w["confused_with"],
                "disambiguation": self.concepts[w["concept_id"]].get("disambiguation", ""),
            }
            for w in selection["suppressed_confusables"]
            if w["concept_id"] in self.concepts
        ]

        payload: dict[str, Any] = {
            "query": query,
            "mode": mode,
            "domain_filter": domain,
            "retriever": (
                "hybrid_dense_fts5"
                if (self.model is not None or self.onnx_encoder is not None)
                else "fts5_only"
            ),
            "reranker": self.reranker_name,
            "multi_concept_strategy": selection["strategy"],
            "intent_cardinality": selection["intent_cardinality"],
            "primary_count": selection["primary_count"],
            "disambiguation_warnings": disambiguation_warnings,
            "catalog_concepts": int(self.meta.get("concepts_count", len(self.concepts))),
            "results": results,
        }
        if mode == "reverse":
            payload["suggested_search_keywords"] = {
                "general_english": reverse_keywords[:10],
                "platforms": ["Dribbble", "Behance", "Awwwards", "GitHub"],
            }
        return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Query DevLex hybrid retriever.")
    parser.add_argument("query", help="Jargon, colloquial description, or reverse search goal.")
    parser.add_argument("--db", default=str(repo_root() / "artifacts" / "devlex.sqlite"))
    parser.add_argument("--domain", default=None)
    parser.add_argument("--mode", choices=["resolve", "reverse"], default="resolve")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--fts-only", action="store_true")
    parser.add_argument(
        "--reranker-model",
        default=DEFAULT_RERANKER_MODEL,
        help="Reranker model/path (default: Qwen3-Reranker-0.6B).",
    )
    parser.add_argument("--no-reranker", action="store_true", help="Disable reranking.")
    parser.add_argument("--candidate-k", type=int, default=30, help="Candidates retrieved before reranking.")
    parser.add_argument("--dense-dim", type=int, default=None, help="Use a stored MRL prefix dimension.")
    parser.add_argument("--onnx-model-dir", default=None, help="Use an exported ONNX encoder directory.")
    parser.add_argument(
        "--multi-concept-strategy",
        choices=["topk", "mmr", "residual"],
        default="topk",
        help="Multi-concept selection strategy (topk, mmr, or ORCP residual).",
    )
    args = parser.parse_args()
    ret = DevLexRetriever(
        args.db,
        enable_dense=not args.fts_only,
        reranker_model=None if args.no_reranker else args.reranker_model,
        candidate_k=args.candidate_k,
        multi_concept_strategy=args.multi_concept_strategy,
        dense_dim=args.dense_dim,
        onnx_model_dir=args.onnx_model_dir,
    )
    try:
        out = ret.resolve(args.query, domain=args.domain, mode=args.mode, top_k=args.top_k)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    finally:
        ret.close()


if __name__ == "__main__":
    main()
