"""Expand the DevLex concept catalog using the offline Qwen4-35B runtime.

Generates candidate concepts in the existing six-domain schema (with provenance
marked as AI-expanded candidates), deduplicated against the seed catalog and across
batches. The output is JSONL candidates for review and merging into
``data/concepts_v3/``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import DOMAINS, load_concepts

DOMAIN_PREFIX = {
    "ai_agent": "ai",
    "software_engineering": "se",
    "frontend_architecture": "fe",
    "visual_design": "visual",
    "ui_ux": "ux",
    "community_slang": "slang",
}
DOMAIN_GUIDANCE = {
    "ai_agent": "AI/LLM agents, evaluation, retrieval/RAG, orchestration, inference, safety, tool use, protocols, prompt/context engineering, data pipelines",
    "software_engineering": "software architecture, design patterns, DDD, distributed systems, reliability, observability, testing, security, APIs, DevOps, data systems, performance",
    "frontend_architecture": "browser/runtime, rendering, CSS architecture, layout systems, components, state/data flow, routing, build tooling, performance, web standards, accessibility, design systems",
    "visual_design": "aesthetic/visual design book concepts: Gestalt principles, composition, hierarchy, color theory, typography, grid systems, spacing, visual rhythm, branding, iconography, motion, visual styles, illustration, 3D/materiality",
    "ui_ux": "usability, interaction design, information architecture, navigation, forms, feedback, affordances, cognitive load, UX laws, design systems, accessibility, onboarding, empty/error states, content design",
    "community_slang": "developer/designer community slang, memes, abbreviations, team jargon, Chinese/English colloquialisms, code-review jokes",
}
SYSTEM = (
    "You are a terminology architect expanding DevLex (developer jargon/design terminology retrieval). "
    "Output ONLY a valid JSON array; no markdown fences or commentary."
)


def build_prompt(domain: str, n: int, existing_terms: list[str]) -> str:
    dom_label = DOMAINS[domain]["label"]
    avoid = ", ".join(existing_terms[-60:])
    return f"""Expand the DevLex `{domain}` ({dom_label}) concept catalog with {n} NEW, distinct canonical concepts.
Inspiration: authoritative software-engineering/system-architecture books and, for frontend/visual/UI-UX/aesthetics domains, typography/color/grid/composition/interaction/design-system books.
Focus topics: {DOMAIN_GUIDANCE[domain]}.
Existing terms to avoid duplicating: {avoid}

Return ONLY a JSON array of {n} objects, each with EXACTLY these keys:
- canonical_term: concise English canonical term
- chinese_term: natural Simplified Chinese term
- concept_type: short category such as architecture_pattern, design_principle, visual_style, ux_pattern, browser_api, slang
- definition: one original concise English sentence
- aliases: array of 2-3 English/Chinese aliases
- slang: array of 2-3 natural colloquial Chinese user expressions (vague/symptom-level, not the official term)
- related_terms: array of 2-3 related canonical concept names
- confusable_terms: array of 1-2 easily confused concept names
- disambiguation: one sentence distinguishing confusable concepts
- search_keywords: array of 2-3 search keywords
Do not copy book prose; write original definitions. Avoid generic filler, duplicates, and offensive content."""


def parse_array(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
    except Exception:
        pass
    m = re.search(r"\[[\s\S]*\]", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
        except Exception:
            pass
    # Sometimes a single object per line
    out = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                pass
    return out


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace("&", " and ").replace("+", " plus ")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:60] or "concept"


def as_list(value: Any, limit: int = 4) -> list[str]:
    if isinstance(value, list):
        vals = [str(v).strip() for v in value if str(v).strip()]
    elif isinstance(value, str) and value.strip():
        vals = [value.strip()]
    else:
        vals = []
    seen: set[str] = set()
    out = []
    for v in vals:
        key = v.lower()
        if key not in seen:
            seen.add(key); out.append(v)
    return out[:limit]


def normalize(raw: dict[str, Any], domain: str, used_ids: set[str]) -> dict[str, Any] | None:
    term = str(raw.get("canonical_term") or raw.get("term") or "").strip()
    zh = str(raw.get("chinese_term") or raw.get("zh") or "").strip()
    definition = str(raw.get("definition") or raw.get("def") or "").strip()
    if not term or not zh or len(definition) < 12:
        return None
    cid = f"{DOMAIN_PREFIX[domain]}.{slugify(term)}"
    base = cid; i = 2
    while cid in used_ids:
        cid = f"{base}_{i}"; i += 1
    used_ids.add(cid)
    # derive mandatory priority/register and optional records consistently
    priority = DOMAINS[domain]["priority"]
    return {
        "concept_id": cid,
        "canonical_term": term,
        "chinese_term": zh,
        "domain": domain,
        "priority": priority,
        "concept_type": str(raw.get("concept_type") or "general_concept").strip(),
        "register": "formal_standard",
        "aliases": as_list(raw.get("aliases")),
        "slang": as_list(raw.get("slang")),
        "slang_records": [
            {"expr": s, "register": "industry_common", "source": "AI-expanded Qwen4-35B-A3B", "recorded_at": "2026-12"}
            for s in as_list(raw.get("slang"))[:3]
        ],
        "definition": definition,
        "related_terms": as_list(raw.get("related_terms")),
        "confusable_terms": as_list(raw.get("confusable_terms")),
        "disambiguation": str(raw.get("disambiguation") or "").strip(),
        "search_keywords": as_list(raw.get("search_keywords")),
        "source": "AI-expanded candidates inspired by software/architecture/design books (Qwen4-35B-A3B, 2026-12)",
        "status": "ai_generated_candidate",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds-dir", default=None)
    parser.add_argument("--model", default="/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/llm/Qwen4-35B-A3B")
    parser.add_argument("--qwen4-runtime", default="/gpfs/hpc/home/lijc/yangzs/.qwen4-runtime.h7eBT1fF")
    parser.add_argument("--domains", required=True, help="Comma-separated domains")
    parser.add_argument("--target-new", type=int, default=450, help="New concepts per domain")
    parser.add_argument("--batch-concepts", type=int, default=5)
    parser.add_argument("--batch-prompts", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=1800)
    parser.add_argument("--num-gpus", type=int, default=2)
    parser.add_argument("--max-memory-gib", type=int, default=73)
    parser.add_argument("--existing-candidates", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    seeds = load_concepts(args.seeds_dir, profile="verified")
    used_terms = {c["canonical_term"].strip().lower() for c in seeds} | {c["chinese_term"].strip().lower() for c in seeds}
    used_ids = {c["concept_id"] for c in seeds}
    existing_by_domain: dict[str, list[str]] = {d: [c["canonical_term"] for c in seeds if c["domain"] == d] for d in DOMAINS}
    rows_by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in args.domains.split(",")}
    if args.existing_candidates and Path(args.existing_candidates).is_file():
        for line in Path(args.existing_candidates).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            used_terms.add(c["canonical_term"].strip().lower()); used_terms.add(c["chinese_term"].strip().lower())
            used_ids.add(c["concept_id"])
            rows_by_domain.setdefault(c["domain"], []).append(c)
            existing_by_domain.setdefault(c["domain"], []).append(c["canonical_term"])

    # import runtime and model lazily (Qwen4 needs its own transformers)
    runtime_root = Path(args.qwen4_runtime).resolve()
    runtime_dir = runtime_root / "runtime"
    sys.path.insert(0, str(runtime_root)); sys.path.insert(0, str(runtime_dir))
    import torch
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration
    from tokenizer.tokenization_qwen4 import Qwen4Tokenizer
    torch.manual_seed(args.seed)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    tok = Qwen4Tokenizer.from_pretrained(str(runtime_root / "tokenizer"), local_files_only=True)
    max_memory = {i: f"{args.max_memory_gib}GiB" for i in range(args.num_gpus)}; max_memory["cpu"] = "150GiB"
    print("[expand] loading model...", flush=True)
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model, config=config, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        use_kernels=False, device_map="sequential", max_memory=max_memory,
        attn_implementation="eager", experts_implementation="eager", output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete model load: {info}")
    model.eval()
    dev = model.get_input_embeddings().weight.device
    pad_id = int(getattr(tok, "pad_token_id", None) or tok.eos_token_id)

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    for domain in domains:
        if domain not in DOMAINS:
            raise ValueError(f"unknown domain {domain}")
        target = args.target_new
        output_rows = rows_by_domain[domain]
        while len(output_rows) < target:
            need = min(args.batch_concepts * args.batch_prompts, target - len(output_rows))
            per_prompt = max(1, min(args.batch_concepts, (need + args.batch_prompts - 1) // args.batch_prompts))
            prompts = []
            for _ in range(args.batch_prompts):
                if len(prompts) * per_prompt >= need:
                    break
                msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(domain, per_prompt, existing_by_domain[domain])}]
                enc = tok.apply_chat_template(msgs, tools=[], add_generation_prompt=True, tokenize=True, return_dict=True, reasoning_effort="off", preserve_thinking=False)
                ids = enc["input_ids"].tolist() if hasattr(enc["input_ids"], "tolist") else enc["input_ids"]
                if isinstance(ids, list) and ids and isinstance(ids[0], list):
                    ids = ids[0]
                prompts.append(ids)
            maxlen = max(len(p) for p in prompts)
            inp = torch.tensor([[pad_id] * (maxlen - len(p)) + p for p in prompts], dtype=torch.long, device=dev)
            mask = torch.tensor([[0] * (maxlen - len(p)) + [1] * len(p) for p in prompts], dtype=torch.long, device=dev)
            with torch.inference_mode():
                out = model.generate(input_ids=inp, attention_mask=mask, max_new_tokens=args.max_new_tokens,
                                     do_sample=True, temperature=0.75, top_p=0.85, top_k=20, repetition_penalty=1.0,
                                     pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
            added = 0
            for seq in out[:, maxlen:]:
                decoded = tok.decode(seq, skip_special_tokens=True)
                for raw in parse_array(decoded):
                    conv = normalize(raw, domain, used_ids)
                    if not conv:
                        continue
                    key = conv["canonical_term"].strip().lower()
                    zh = conv["chinese_term"].strip().lower()
                    if key in used_terms or zh in used_terms:
                        continue
                    used_terms.add(key); used_terms.add(zh)
                    existing_by_domain[domain].append(conv["canonical_term"])
                    output_rows.append(conv); added += 1
                    print(f"[expand] {domain} +{len(output_rows)}/{target} {conv['concept_id']} | {conv['canonical_term']} | {conv['chinese_term']}", flush=True)
                    if len(output_rows) >= target:
                        break
                if len(output_rows) >= target:
                    break
            if added == 0:
                print(f"[expand] WARNING no valid concepts parsed for {domain}; retrying", flush=True)
        print(f"[expand] DONE {domain}: {len(output_rows)}/{target}", flush=True)

    out_path = Path(args.output); out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for d in domains:
            for row in rows_by_domain[d]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"domains": domains, "rows": sum(len(rows_by_domain[d]) for d in domains), "output": str(out_path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
