"""Generate AI-simulated vague/non-personal user queries from DevLex concepts.

The generator asks a causal LM (default: Qwen3-4B) to write several colloquial,
incomplete or symptom-level expressions for each concept without using the
official term. Output rows are candidates for a hard evaluation set; callers
should run ``filter_ai_queries`` afterwards to enforce leakage/duplication rules.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import DOMAINS, load_concepts

SYSTEM = (
    "You simulate real non-expert users of a developer terminology assistant. "
    "You write natural, vague, colloquial descriptions of needs or symptoms, "
    "not dictionary definitions, and you never use the official term."
)


def build_user_prompt(concept: dict[str, Any], n: int) -> str:
    dom = DOMAINS.get(concept["domain"], {}).get("label", concept["domain"])
    forbidden = [concept["canonical_term"], concept["chinese_term"]]
    return f"""Concept (do not reveal this label to the simulated user):
- Canonical English term: {concept['canonical_term']}
- Chinese term: {concept['chinese_term']}
- Domain: {dom}
- Definition: {concept['definition']}

Write {n} DIFFERENT queries that a real user might type when they have this need or encounter this symptom, but do NOT know or use the official terminology.
Requirements:
- Natural Simplified Chinese (may mix common English words only where a non-expert would).
- Vague, colloquial, roundabout, incomplete, or symptom-focused; vary persona (developer, PM, designer, founder, QA, ops) and emotion.
- Each query 8-45 Chinese characters; no numbering and no explanations.
- NEVER include these exact terms: {json.dumps(forbidden, ensure_ascii=False)}; also avoid technical textbook phrasing and canonical aliases.
- Return ONLY a valid JSON array of {n} strings."""


def parse_queries(text: str) -> list[str]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [str(x).strip() for x in obj if isinstance(x, str) and x.strip()]
    except Exception:
        pass
    m = re.search(r"\[[\s\S]*\]", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, list):
                return [str(x).strip() for x in obj if isinstance(x, str) and x.strip()]
        except Exception:
            pass
    # Fallback for near-JSON outputs using full-width Chinese quotes
    quoted = re.findall(r'["“]([^"”\n]{4,100})["”]', text)
    if len(quoted) >= 2:
        return [x.strip() for x in quoted if x.strip()]
    return [line.strip(" -\t\"'") for line in text.splitlines() if line.strip(" -\t\"'")]


def generate(
    concepts: list[dict[str, Any]],
    *,
    model_name: str,
    per_concept: int = 5,
    batch_size: int = 8,
    max_new_tokens: int = 320,
    temperature: float = 0.9,
    top_p: float = 0.95,
    seed: int = 2026,
    device: str = "cuda",
    qwen4_runtime: str | None = None,
    num_gpus: int = 2,
    max_memory_gib: int = 73,
    source_label: str | None = None,
) -> list[dict[str, Any]]:
    cfg_path = Path(model_name) / "config.json"
    is_qwen4 = False
    if cfg_path.is_file():
        try:
            is_qwen4 = json.loads(cfg_path.read_text(encoding="utf-8")).get("model_type") in {"qwen4_moe", "qwen4_exp"}
        except Exception:
            pass
    runtime_root = None
    runtime_dir = None
    if is_qwen4 and qwen4_runtime:
        # Runtime root contains runtime/ (transformers 5.27) and tokenizer/.
        runtime_root = Path(qwen4_runtime).resolve()
        runtime_dir = runtime_root / "runtime" if (runtime_root / "runtime").is_dir() else runtime_root
        sys.path.insert(0, str(runtime_root))
        sys.path.insert(0, str(runtime_dir))
    import torch
    import transformers

    torch.manual_seed(seed)
    rows: list[dict[str, Any]] = []
    if is_qwen4:
        from transformers import AutoConfig, Qwen4MoeForConditionalGeneration
        try:
            from tokenizer.tokenization_qwen4 import Qwen4Tokenizer
        except Exception:
            from transformers import AutoTokenizer as Qwen4Tokenizer
        tok_dir = str(runtime_root / "tokenizer") if runtime_root and (runtime_root / "tokenizer").is_dir() else model_name
        try:
            tokenizer = Qwen4Tokenizer.from_pretrained(tok_dir, local_files_only=True)
        except Exception:
            tokenizer = Qwen4Tokenizer.from_pretrained(model_name, trust_remote_code=True)
        max_memory = {i: f"{max_memory_gib}GiB" for i in range(num_gpus)}
        max_memory["cpu"] = "150GiB"
        config = AutoConfig.from_pretrained(model_name, local_files_only=True)
        model, load_info = Qwen4MoeForConditionalGeneration.from_pretrained(
            model_name, config=config, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            use_kernels=False, device_map="sequential", max_memory=max_memory,
            attn_implementation="eager", experts_implementation="eager", output_loading_info=True,
        )
        if load_info.get("missing_keys") or load_info.get("mismatched_keys"):
            raise RuntimeError(f"Incomplete Qwen4 load: {load_info}")
        model.eval()
        encode_device = model.get_input_embeddings().weight.device
        label = source_label or "ai_simulated:Qwen4-35B-A3B"
        count = 0
        for start in range(0, len(concepts), batch_size):
            batch = concepts[start : start + batch_size]
            seqs: list[list[int]] = []
            for c in batch:
                messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_user_prompt(c, per_concept)}]
                enc = tokenizer.apply_chat_template(messages, tools=[], add_generation_prompt=True, tokenize=True, return_dict=True, reasoning_effort="off", preserve_thinking=False)
                input_ids = enc["input_ids"]
                if hasattr(input_ids, "tolist"):
                    input_ids = input_ids.tolist()
                if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
                    input_ids = input_ids[0]
                seqs.append([int(x) for x in input_ids])
            maxlen = max(len(x) for x in seqs)
            pad_id = int(getattr(tokenizer, "pad_token_id", None) or tokenizer.eos_token_id)
            inp = torch.tensor([[pad_id] * (maxlen - len(x)) + x for x in seqs], dtype=torch.long, device=encode_device)
            mask = torch.tensor([[0] * (maxlen - len(x)) + [1] * len(x) for x in seqs], dtype=torch.long, device=encode_device)
            with torch.inference_mode():
                out = model.generate(
                    input_ids=inp, attention_mask=mask, max_new_tokens=max_new_tokens,
                    do_sample=True, temperature=temperature, top_p=top_p, top_k=20,
                    repetition_penalty=1.0, pad_token_id=pad_id, eos_token_id=tokenizer.eos_token_id,
                )
            gen = out[:, maxlen:]
            for c, seq in zip(batch, gen):
                decoded = tokenizer.decode(seq, skip_special_tokens=True)
                queries = parse_queries(decoded)[:per_concept]
                for q in queries:
                    rows.append({"query": q, "expected_ids": [c["concept_id"]], "task": "ai_vague", "domain": c["domain"], "concept_id": c["concept_id"], "source": label})
            count += len(batch)
            print(f"[gen-qwen4] processed {count}/{len(concepts)} concepts, rows={len(rows)}", flush=True)
        return rows
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
    model.eval()
    for start in range(0, len(concepts), batch_size):
        batch = concepts[start : start + batch_size]
        prompts = []
        for c in batch:
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_user_prompt(c, per_concept)}]
            try:
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(text)
        enc = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p, repetition_penalty=1.05, pad_token_id=tokenizer.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1] :]
        for c, seq in zip(batch, gen):
            decoded = tokenizer.decode(seq, skip_special_tokens=True)
            queries = parse_queries(decoded)[:per_concept]
            for q in queries:
                rows.append({"query": q, "expected_ids": [c["concept_id"]], "task": "ai_vague", "domain": c["domain"], "concept_id": c["concept_id"], "source": source_label or "ai_simulated:Qwen3-4B"})
        print(f"[gen] processed {min(start + batch_size, len(concepts))}/{len(concepts)} concepts, rows={len(rows)}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concepts-dir", default=None)
    parser.add_argument("--model", default="/gpfs/hpc/home/lijc/yangzs/gpu15_data/models/llm/Qwen3-4B")
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-concept", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="Only process first N concepts (pilot/debug).")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--qwen4-runtime", default=None, help="Path containing Qwen4 runtime/ and tokenizer/ dirs")
    parser.add_argument("--num-gpus", type=int, default=2)
    parser.add_argument("--max-memory-gib", type=int, default=73)
    parser.add_argument("--source-label", default=None)
    args = parser.parse_args()
    concepts = load_concepts(args.concepts_dir)
    if args.limit:
        concepts = concepts[: args.limit]
    concepts = concepts[args.shard_index :: args.shard_count]
    rows = generate(
        concepts,
        model_name=args.model,
        per_concept=args.per_concept,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        qwen4_runtime=args.qwen4_runtime,
        num_gpus=args.num_gpus,
        max_memory_gib=args.max_memory_gib,
        source_label=args.source_label,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"concepts": len(concepts), "rows": len(rows), "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
