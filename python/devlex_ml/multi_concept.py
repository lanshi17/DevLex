"""Multi-concept retrieval for DevLex (Module 1B: ORCP + Taxonomy Graph Modulation).

Implements three comparable candidate-selection strategies over a retrieved pool:
  - ``topk``:     standard prior-score ordering (baseline)
  - ``mmr``:      Maximal Marginal Relevance diversity baseline
  - ``residual``: Orthogonal Residual Concept Pursuit (ORCP) with optional
                  taxonomy graph modulation (``related_terms`` boost and
                  ``confusable_terms`` suppression) plus adaptive 1:1 vs 1:N
                  cardinality detection.

Key design guarantees:
  - Top-1 preservation: step t=1 always selects the top prior candidate so 1:1
    and disambiguation Recall@1 never regress.
  - Zero training / sub-millisecond overhead on top of dense or hybrid pools.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class ORCPConfig:
    strategy: str = "residual"  # "topk" | "mmr" | "residual"
    alpha: float = 0.55  # positive orthogonal projection decay
    beta: float = 0.60  # weight on normalized prior score for t >= 2
    gamma_rel: float = 0.04  # complementary boost for related_terms
    gamma_conf: float = 0.08  # suppression for confusable_terms
    lambda_red: float = 0.06  # cosine redundancy penalty against selected set
    stop_ratio: float = 0.58  # residual_sim / r1 threshold for 1:N primary cutoff
    mmr_lambda: float = 0.70  # trade-off weight for MMR baseline
    use_graph: bool = True  # ablation toggle for taxonomy graph modulation

    def __post_init__(self) -> None:
        if self.strategy not in {"topk", "mmr", "residual"}:
            raise ValueError(f"Unknown multi-concept strategy: {self.strategy!r}")


def _norm_term(text: str) -> str:
    return " ".join(text.strip().lower().split())


def build_concept_graph(
    concepts: dict[str, dict[str, Any]] | list[dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Resolve string ``related_terms`` and ``confusable_terms`` into concept_id adjacency sets."""
    items = list(concepts.values()) if isinstance(concepts, dict) else list(concepts)

    # Index by normalized term -> list of (concept_id, domain)
    term_index: dict[str, list[tuple[str, str]]] = {}
    id_set: set[str] = set()
    for c in items:
        cid = str(c["concept_id"])
        dom = str(c.get("domain", ""))
        id_set.add(cid)
        keys = [
            cid,
            str(c.get("canonical_term", "")),
            str(c.get("chinese_term", "")),
            *[str(a) for a in (c.get("aliases") or [])],
        ]
        for k in keys:
            nk = _norm_term(k)
            if nk:
                term_index.setdefault(nk, []).append((cid, dom))

    def _resolve_refs(refs: list[str], src_id: str, src_dom: str) -> set[str]:
        out: set[str] = set()
        for raw in refs:
            ref = str(raw).strip()
            if not ref:
                continue
            if ref in id_set and ref != src_id:
                out.add(ref)
                continue
            matches = term_index.get(_norm_term(ref), [])
            if not matches:
                continue
            same_dom = [cid for cid, dom in matches if dom == src_dom and cid != src_id]
            if same_dom:
                out.update(same_dom)
            else:
                out.update(cid for cid, _ in matches if cid != src_id)
        return out

    related_adj: dict[str, set[str]] = {cid: set() for cid in id_set}
    confusable_adj: dict[str, set[str]] = {cid: set() for cid in id_set}

    for c in items:
        cid = str(c["concept_id"])
        dom = str(c.get("domain", ""))
        rel_targets = _resolve_refs(list(c.get("related_terms") or []), cid, dom)
        conf_targets = _resolve_refs(list(c.get("confusable_terms") or []), cid, dom)
        for t in rel_targets:
            related_adj[cid].add(t)
            related_adj[t].add(cid)
        for t in conf_targets:
            confusable_adj[cid].add(t)
            confusable_adj[t].add(cid)

    return related_adj, confusable_adj


def _normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo = min(scores)
    hi = max(scores)
    span = hi - lo
    if span <= 1e-12:
        return [1.0 for _ in scores]
    return [(s - lo) / span for s in scores]


def _l2_normalize_1d(vec: torch.Tensor) -> torch.Tensor:
    norm = float(torch.linalg.norm(vec).item())
    if norm <= 1e-12:
        return vec.clone()
    return vec / norm


def _l2_normalize_2d(mat: torch.Tensor) -> torch.Tensor:
    norms = torch.linalg.norm(mat, dim=-1, keepdim=True).clamp(min=1e-12)
    return mat / norms


def select_multi_concepts(
    query_emb: torch.Tensor | None,
    candidate_ids: list[str],
    candidate_embs: torch.Tensor | None,
    prior_scores: list[float],
    *,
    top_k: int = 5,
    related_adj: dict[str, set[str]] | None = None,
    confusable_adj: dict[str, set[str]] | None = None,
    mode: str = "resolve",
    config: ORCPConfig | None = None,
) -> dict[str, Any]:
    """Select ``top_k`` concepts using Top-K, MMR, or Orthogonal Residual Concept Pursuit.

    If ``query_emb`` or ``candidate_embs`` is ``None`` (e.g., FTS5-only mode),
    gracefully falls back to ``topk`` ordering while still surfacing confusable warnings.
    """
    cfg = config or ORCPConfig()
    m = len(candidate_ids)
    if m == 0 or top_k <= 0:
        return {
            "strategy": cfg.strategy,
            "selected": [],
            "intent_cardinality": "1:1",
            "primary_count": 0,
            "suppressed_confusables": [],
        }

    k = min(int(top_k), m)
    if len(prior_scores) != m:
        raise ValueError(f"prior_scores length ({len(prior_scores)}) != candidate_ids length ({m})")

    prior_norm = _normalize_scores(prior_scores)
    has_vectors = (
        query_emb is not None
        and candidate_embs is not None
        and candidate_embs.ndim == 2
        and candidate_embs.size(0) == m
    )
    eff_strategy = cfg.strategy if has_vectors else "topk"

    rel_map = related_adj or {}
    conf_map = confusable_adj or {}

    if has_vectors:
        q0 = _l2_normalize_1d(query_emb.detach().float().cpu())
        c_mat = _l2_normalize_2d(candidate_embs.detach().float().cpu())
        base_sims = torch.matmul(c_mat, q0).tolist()
        pair_sim = torch.matmul(c_mat, c_mat.T)
    else:
        q0 = None
        c_mat = None
        base_sims = [0.0] * m
        pair_sim = None

    # Sort indices descending by prior_scores (stable tie-break by input position)
    prior_order = sorted(range(m), key=lambda idx: (prior_scores[idx], -idx), reverse=True)

    selected_indices: list[int] = []
    selected_rows: list[dict[str, Any]] = []
    remaining = set(range(m))

    if eff_strategy == "topk":
        for rank, idx in enumerate(prior_order[:k], start=1):
            selected_indices.append(idx)
            selected_rows.append(
                {
                    "concept_id": candidate_ids[idx],
                    "rank": rank,
                    "score": float(prior_scores[idx]),
                    "base_sim": float(base_sims[idx]) if has_vectors else None,
                    "residual_sim": float(base_sims[idx]) if has_vectors else None,
                    "graph_adjustment": 0.0,
                    "redundancy_penalty": 0.0,
                    "residual_ratio": 1.0 if rank == 1 else (
                        float(base_sims[idx]) / max(float(base_sims[prior_order[0]]), 1e-6)
                        if has_vectors
                        else 0.0
                    ),
                }
            )
        primary_count = 1
        if has_vectors and k >= 2:
            r1 = max(float(base_sims[prior_order[0]]), 1e-6)
            for row in selected_rows[1:]:
                if (row["base_sim"] or 0.0) / r1 >= cfg.stop_ratio:
                    primary_count += 1
                else:
                    break
    elif eff_strategy == "mmr":
        assert pair_sim is not None
        first = prior_order[0]
        selected_indices.append(first)
        remaining.remove(first)
        r1 = max(float(base_sims[first]), 1e-6)
        selected_rows.append(
            {
                "concept_id": candidate_ids[first],
                "rank": 1,
                "score": float(prior_scores[first]),
                "base_sim": float(base_sims[first]),
                "residual_sim": float(base_sims[first]),
                "graph_adjustment": 0.0,
                "redundancy_penalty": 0.0,
                "residual_ratio": 1.0,
            }
        )
        for rank in range(2, k + 1):
            best_idx = -1
            best_score = -1e18
            best_red = 0.0
            for idx in remaining:
                max_sim = max(float(pair_sim[idx, s].item()) for s in selected_indices)
                red_pen = (1.0 - cfg.mmr_lambda) * max(0.0, max_sim)
                sc = cfg.mmr_lambda * prior_norm[idx] - red_pen
                if sc > best_score or (sc == best_score and prior_scores[idx] > prior_scores[best_idx]):
                    best_score = sc
                    best_idx = idx
                    best_red = red_pen
            selected_indices.append(best_idx)
            remaining.remove(best_idx)
            selected_rows.append(
                {
                    "concept_id": candidate_ids[best_idx],
                    "rank": rank,
                    "score": float(best_score),
                    "base_sim": float(base_sims[best_idx]),
                    "residual_sim": float(base_sims[best_idx]),
                    "graph_adjustment": 0.0,
                    "redundancy_penalty": float(best_red),
                    "residual_ratio": float(base_sims[best_idx]) / r1,
                }
            )
        primary_count = 1
        for row in selected_rows[1:]:
            if row["residual_ratio"] >= cfg.stop_ratio:
                primary_count += 1
            else:
                break
    else:
        # ORCP: Orthogonal Residual Concept Pursuit + Taxonomy Graph Modulation
        assert q0 is not None and c_mat is not None and pair_sim is not None
        first = prior_order[0]
        selected_indices.append(first)
        remaining.remove(first)
        r1 = max(float(base_sims[first]), 1e-6)
        selected_rows.append(
            {
                "concept_id": candidate_ids[first],
                "rank": 1,
                "score": float(prior_scores[first]),
                "base_sim": float(base_sims[first]),
                "residual_sim": float(base_sims[first]),
                "graph_adjustment": 0.0,
                "redundancy_penalty": 0.0,
                "residual_ratio": 1.0,
            }
        )

        q_res = q0.clone()
        primary_count = 1
        still_primary = True

        for rank in range(2, k + 1):
            # Matching-Pursuit residual update (kept unnormalized so remaining
            # energy directly distinguishes 1:1 collapse from 1:N residual facets)
            prev_vec = c_mat[selected_indices[-1]]
            proj = max(0.0, float(torch.dot(q_res, prev_vec).item()))
            q_res = q_res - cfg.alpha * proj * prev_vec

            res_sims = torch.matmul(c_mat, q_res).tolist()

            selected_cids = [candidate_ids[s] for s in selected_indices]
            rel_neighbors: set[str] = set()
            conf_neighbors: set[str] = set()
            if cfg.use_graph:
                for scid in selected_cids:
                    rel_neighbors.update(rel_map.get(scid, set()))
                    conf_neighbors.update(conf_map.get(scid, set()))

            best_idx = -1
            best_total = -1e18
            best_graph_adj = 0.0
            best_red = 0.0

            for idx in remaining:
                cid = candidate_ids[idx]
                res_s = float(res_sims[idx])
                graph_adj = 0.0
                if cfg.use_graph:
                    if cid in rel_neighbors:
                        graph_adj += cfg.gamma_rel
                    if cid in conf_neighbors and mode != "disambiguate":
                        graph_adj -= cfg.gamma_conf
                max_sim = max(float(pair_sim[idx, s].item()) for s in selected_indices)
                red_pen = cfg.lambda_red * max(0.0, max_sim)
                total = cfg.beta * prior_norm[idx] + (1.0 - cfg.beta) * res_s + graph_adj - red_pen
                if total > best_total or (total == best_total and prior_scores[idx] > prior_scores[best_idx]):
                    best_total = total
                    best_idx = idx
                    best_graph_adj = graph_adj
                    best_red = red_pen

            selected_indices.append(best_idx)
            remaining.remove(best_idx)
            chosen_res = float(res_sims[best_idx])
            ratio = chosen_res / r1
            if still_primary:
                if ratio >= cfg.stop_ratio:
                    primary_count += 1
                else:
                    still_primary = False

            selected_rows.append(
                {
                    "concept_id": candidate_ids[best_idx],
                    "rank": rank,
                    "score": float(best_total),
                    "base_sim": float(base_sims[best_idx]),
                    "residual_sim": chosen_res,
                    "graph_adjustment": float(best_graph_adj),
                    "redundancy_penalty": float(best_red),
                    "residual_ratio": float(ratio),
                }
            )

    # Collect confusable-term disambiguation warnings relative to primary concepts
    primary_cids = [row["concept_id"] for row in selected_rows[: max(1, primary_count)]]
    primary_set = set(primary_cids)
    top_prior_cids = [candidate_ids[idx] for idx in prior_order[: min(10, m)]]
    suppressed_confusables: list[dict[str, str]] = []
    seen_warn: set[str] = set()
    for cid in top_prior_cids:
        if cid in primary_set or cid in seen_warn:
            continue
        for pcid in primary_cids:
            if cid in conf_map.get(pcid, set()):
                suppressed_confusables.append({"concept_id": cid, "confused_with": pcid})
                seen_warn.add(cid)
                break

    intent_cardinality = "1:N" if primary_count >= 2 else "1:1"
    return {
        "strategy": eff_strategy,
        "selected": selected_rows,
        "intent_cardinality": intent_cardinality,
        "primary_count": primary_count,
        "suppressed_confusables": suppressed_confusables,
    }
