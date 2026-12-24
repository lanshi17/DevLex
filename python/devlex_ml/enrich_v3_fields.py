"""Enrich v3 candidate concepts with aliases, semantic relations, confusables,
disambiguation, and search keywords; optionally merge Qwen4 slang output.

Input: data/concepts_v3_candidates/catalog/*.json (translated Chinese terms already)
Output: data/concepts_v3_candidates/catalog_enriched/*.json + manifest
"""
from __future__ import annotations

import argparse, json, math, re, unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

STOP = {"the", "and", "for", "with", "from", "that", "this", "into", "your", "using", "used", "are", "was", "can", "not", "but", "its", "their", "which", "when", "where", "what", "how", "you", "will", "have", "has", "one", "all", "also", "than", "then", "they", "them", "these", "those", "over", "under", "between", "through", "about", "such", "more", "most", "some", "any", "each", "other", "only", "very", "just", "being", "been"}


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if len(t) >= 2 and t not in STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def short_def(text: str, limit: int = 170) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for sep in [". ", "。", "; ", ", "]:
        pos = cut.rfind(sep)
        if pos > limit * 0.55:
            return cut[: pos + 1].strip()
    return cut.rstrip() + "..."


def build_text(c: dict[str, Any]) -> str:
    d = re.sub(r"\s+", " ", str(c.get("definition") or "")).strip()
    return f"{c.get('canonical_term','')} | {c.get('chinese_term','')} | {d[:300]}"


def embed_all(concepts: list[dict[str, Any]], model_name: str) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    texts = ["passage: " + build_text(c) for c in concepts]
    embs = []
    bs = 32
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = tok(texts[i:i+bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
            out = model(**batch)
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            embs.append(pooled.cpu().numpy())
            if i % 320 == 0:
                print(f"[embed] {min(i+bs, len(texts))}/{len(texts)}", flush=True)
    arr = np.vstack(embs).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog-dir", default="data/concepts_v3_candidates/catalog")
    ap.add_argument("--out-dir", default="data/concepts_v3_candidates/catalog_enriched")
    ap.add_argument("--slang-file", default=None)
    ap.add_argument("--embedding-model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--no-embeddings", action="store_true")
    args = ap.parse_args()
    in_dir = Path(args.catalog_dir); out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.json"))
    by_domain = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in files}
    all_concepts = [c for rows in by_domain.values() for c in rows]
    print("concepts", len(all_concepts), flush=True)

    slang_map: dict[str, list[str]] = {}
    if args.slang_file and Path(args.slang_file).is_file():
        for line in Path(args.slang_file).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                slang_map[r["key"]] = [str(x).strip() for x in r.get("slang", []) if str(x).strip()]
            except Exception:
                pass
    print("slang entries available", len(slang_map), flush=True)

    if args.no_embeddings:
        emb = None
    else:
        emb = embed_all(all_concepts, args.embedding_model)
    idx_by_id = {c["concept_id"]: i for i, c in enumerate(all_concepts)}
    domain_indices = {d: [i for i, c in enumerate(all_concepts) if c["domain"] == d] for d in by_domain}
    tok_sets = {i: tokens(c.get("canonical_term", "")) for i, c in enumerate(all_concepts)}

    stats = Counter()
    for domain, rows in by_domain.items():
        ids_in_dom = domain_indices[domain]
        for c in rows:
            if c.get("status") != "web_extracted_candidate":
                continue
            i = idx_by_id[c["concept_id"]]
            term = c.get("canonical_term", "")
            zh = c.get("chinese_term", "")
            # candidate pool same domain excluding self
            pool = [j for j in ids_in_dom if j != i]
            # semantic ranking
            if emb is not None:
                sims = emb[pool] @ emb[i]
                sem_order = [pool[k] for k in np.argsort(-sims)]
            else:
                sem_order = sorted(pool, key=lambda j: jaccard(tok_sets[i], tok_sets[j]), reverse=True)
            # lexical ranking
            lex_scores = [(j, jaccard(tok_sets[i], tok_sets[j])) for j in pool]
            lex_scores.sort(key=lambda x: x[1], reverse=True)
            conf_candidates = [j for j, sc in lex_scores if sc >= 0.25][:2]
            if len(conf_candidates) < 1:
                conf_candidates = [j for j in sem_order if j not in conf_candidates][:1]
            conf_ids = conf_candidates[:2]
            conf_set = set(conf_ids)
            rel_ids = []
            for j in sem_order:
                if j in conf_set or j in rel_ids:
                    continue
                rel_ids.append(j)
                if len(rel_ids) >= 3:
                    break
            # fill confusable up to 2 from semantic neighbors
            if len(conf_ids) < 2:
                for j in sem_order:
                    if j not in conf_ids:
                        conf_ids.append(j)
                    if len(conf_ids) >= 2:
                        break
            rel_names = [all_concepts[j]["canonical_term"] for j in rel_ids]
            conf_names = [all_concepts[j]["canonical_term"] for j in conf_ids]
            c["related_terms"] = rel_names
            c["confusable_terms"] = conf_names
            # aliases
            aliases = [str(a).strip() for a in (c.get("aliases") or []) if str(a).strip()]
            for a in [zh]:
                if a and a.lower() != term.lower() and a not in aliases:
                    aliases.append(a)
            # optional acronym from parenthetical in term
            m = re.search(r"\(([A-Z][A-Z0-9/+.-]{1,12})\)", term)
            if m and m.group(1) not in aliases:
                aliases.append(m.group(1))
            c["aliases"] = aliases
            # slang merge
            key = f"{domain}|{c['concept_id']}"
            sl = slang_map.get(key, [])
            if sl:
                c["slang"] = sl
                c["slang_records"] = [{"expr": x, "register": "community_slang", "source": "Qwen4-35B-A3B (v3 candidate enrichment)", "recorded_at": "2026-12"} for x in sl]
            # disambiguation
            if conf_ids:
                cj = all_concepts[conf_ids[0]]
                c["disambiguation"] = (
                    f"'{term}' ({zh}) means {short_def(c.get('definition',''), 160)}. "
                    f"Do not confuse it with '{cj.get('canonical_term','')}' ({cj.get('chinese_term','')}), which means {short_def(cj.get('definition',''), 120)}."
                )
            else:
                c["disambiguation"] = f"'{term}' ({zh}) means {short_def(c.get('definition',''), 160)}."
            # search keywords
            kws = []
            for w in re.findall(r"[A-Za-z0-9+#.-]{2,}", term + " " + " ".join(aliases)):
                wl = w.lower().strip(".,;:()")
                if wl and wl not in STOP and wl not in kws:
                    kws.append(wl)
            if zh and zh not in kws:
                kws.append(zh)
            c["search_keywords"] = kws[:6]
            c["enrichment_status"] = "enriched_web_candidate"
            c["enrichment_model"] = "Qwen4-35B-A3B slang + e5 semantic relations + rules"
            stats["enriched_candidates"] += 1
            for field in ["chinese_term", "aliases", "slang", "related_terms", "confusable_terms", "disambiguation", "search_keywords"]:
                if c.get(field):
                    stats[f"nonempty_{field}"] += 1
    for domain, rows in by_domain.items():
        (out_dir / f"{domain}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "total": sum(len(v) for v in by_domain.values()),
        "verified_existing": sum(1 for c in all_concepts if c.get("status") != "web_extracted_candidate"),
        "eligible_candidates": 2700,
        "stats": dict(stats),
        "missing_slang_input_keys": 2700 - len(slang_map),
    }
    (out_dir.parent / "enrichment_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
