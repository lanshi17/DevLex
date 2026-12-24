"""Filter newly generated v3 evaluation queries against training data and term leakage."""
from __future__ import annotations
import argparse, json, re, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from devlex_ml.catalog import load_concepts

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"[\s\u3000]+", "", s)
    return re.sub(r"[，。！？、,.!?;；:：()（）\[\]【】\"“”'‘’`~·\-_/\\]", "", s)

def ngrams(s: str, n: int = 4):
    s = norm(s)
    return {s[i:i+n] for i in range(max(0, len(s) - n + 1))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="target/raw_eval_v3.jsonl")
    ap.add_argument("--catalog-dir", default="data/concepts_v3")
    ap.add_argument("--output-dir", default="data/eval_v3")
    ap.add_argument("--per-concept", type=int, default=5)
    args = ap.parse_args()
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    concepts = load_concepts(args.catalog_dir)
    by_id = {c["concept_id"]: c for c in concepts}
    key_to_concept = {f"{c['domain']}|{c['concept_id']}": c for c in concepts}
    raw_rows = [json.loads(l) for l in Path(args.raw).read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_pairs = []
    for row in raw_rows:
        c = key_to_concept.get(row.get("key"))
        if not c: continue
        for q in row.get("queries", []):
            raw_pairs.append((c, str(q).strip()))
    # reference queries from all training data
    existing = set(); ex_ng = []
    for rel in ["data/training_v3/train.jsonl", "data/training_v3/val.jsonl",
                "data/training/train.jsonl", "data/training/val.jsonl",
                "data/training/eval_benchmark.jsonl",
                "data/external/ai_vague_queries_300.jsonl"]:
        p = Path(rel)
        if not p.is_file(): continue
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip(): continue
            try: q = str(json.loads(l).get("query", "")).strip()
            except Exception: continue
            if q:
                existing.add(norm(q)); ex_ng.append(ngrams(q))
    existing.discard("")
    from collections import defaultdict
    ex_inv = defaultdict(list)
    for idx, eg in enumerate(ex_ng):
        for g in eg: ex_inv[g].append(idx)
    print("raw concepts", len(raw_rows), "raw queries", len(raw_pairs), "training refs", len(existing), flush=True)
    reasons = Counter(); seen = set(); seen_ng = []; seen_inv = defaultdict(list)
    def near_dup(qg, inv):
        if not qg: return False
        need = 0.75 * len(qg)
        counts = Counter()
        for g in qg:
            for idx in inv.get(g, ()): counts[idx] += 1
        return any(c >= need for c in counts.values())
    out_rows = []; per_concept = defaultdict(list)
    for c, q in raw_pairs:
        q = re.sub(r"\s+", " ", q).strip().strip('"“”')
        if len(q) < 6 or len(q) > 70 or not re.search(r"[\u4e00-\u9fff]", q):
            reasons["length_or_lang"] += 1; continue
        qn = norm(q)
        if qn in existing:
            reasons["train_exact_dup"] += 1; continue
        own = [c.get("canonical_term",""), c.get("chinese_term","")] + list(c.get("aliases",[])) + list(c.get("slang",[]))
        own_norm = [norm(x) for x in own if x and len(norm(x)) >= 2]
        if any(t in qn for t in own_norm):
            reasons["own_term_leak"] += 1; continue
        qg = ngrams(q)
        if qg and near_dup(qg, ex_inv):
            reasons["train_near_dup"] += 1; continue
        if qn in seen:
            reasons["dup_within"] += 1; continue
        if qg and near_dup(qg, seen_inv):
            reasons["near_dup_within"] += 1; continue
        if len(per_concept[c["concept_id"]]) >= args.per_concept:
            reasons["extra_over_cap"] += 1; continue
        seen.add(qn); seen_ng.append(qg); qidx = len(seen_ng) - 1
        for g in qg: seen_inv[g].append(qidx)
        per_concept[c["concept_id"]].append(q)
        out_rows.append({
            "query": q,
            "expected_ids": [c["concept_id"]],
            "task": "ai_vague",
            "domain": c["domain"],
            "concept_id": c["concept_id"],
            "source": "ai_simulated:Qwen4-35B-A3B:v3_eval",
        })
    # Determine missing concepts / quota
    missing = [c for c in concepts if len(per_concept.get(c["concept_id"], [])) < args.per_concept]
    out_path = out_dir / "ai_vague_queries_15000.jsonl"
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    stats = {
        "catalog_concepts": len(concepts),
        "raw_rows": len(raw_rows), "raw_queries": len(raw_pairs),
        "valid_queries": len(out_rows),
        "concepts_at_quota": len(concepts) - len(missing),
        "concepts_below_quota": len(missing),
        "missing_queries": args.per_concept * len(concepts) - len(out_rows),
        "reject_counts": dict(reasons),
        "per_domain": dict(sorted(Counter(r["domain"] for r in out_rows).items())),
        "missing_concept_sample": [{"concept_id": c["concept_id"], "domain": c["domain"], "term": c["canonical_term"], "count": len(per_concept.get(c["concept_id"], []))} for c in missing[:50]],
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
