"""Build the DevLex SQLite terminology database with FTS5 + Dense LoRA embeddings."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import struct
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import (
    DEFAULT_ADAPTER_REPO,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MODEL_TIER,
    DOMAINS,
    MODEL_TIERS,
    detect_model_family,
    format_passage_for_model,
    load_concepts,
    repo_root,
    resolve_adapter_source,
    resolve_concepts_dir,
    source_list,
)
from devlex_ml.eval_encoder import encode_texts, truncate_and_normalize
from devlex_ml.onnx_encoder import OnnxEncoder
from devlex_ml.train_encoder import pooling_for_family


def cjk_tokenize(text: str) -> str:
    """Produce FTS5-friendly text preserving ASCII words and CJK unigrams + bigrams."""
    parts: list[str] = []
    # ASCII / alphanumeric words (keep +, -, #, / tokens like Cmd+K, CSS-in-JS, UI/UX)
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_+#./-]*", text):
        parts.append(tok.lower())
        if "-" in tok or "/" in tok:
            for sub in re.split(r"[-/]", tok):
                if sub:
                    parts.append(sub.lower())
    # CJK contiguous runs -> bigrams + unigrams for reliable SQLite FTS5 matching
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        parts.append(run)
        if len(run) >= 2:
            for i in range(len(run) - 1):
                parts.append(run[i : i + 2])
        for ch in run:
            parts.append(ch)
    return " ".join(parts)


def pack_f32(vec: list[float] | torch.Tensor) -> bytes:
    if isinstance(vec, torch.Tensor):
        vals = vec.detach().cpu().float().tolist()
    else:
        vals = [float(x) for x in vec]
    return struct.pack(f"<{len(vals)}f", *vals)


def unpack_f32(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))


def pack_int8(vec: list[float] | torch.Tensor) -> tuple[float, bytes]:
    vals = vec.detach().cpu().float().tolist() if isinstance(vec, torch.Tensor) else [float(x) for x in vec]
    max_abs = max((abs(v) for v in vals), default=0.0)
    scale = max(max_abs / 127.0, 1e-12)
    q = [max(-127, min(127, int(round(v / scale)))) for v in vals]
    return scale, struct.pack(f"<{len(q)}b", *q)


def unpack_int8(blob: bytes, scale: float) -> list[float]:
    return [float(x) * float(scale) for x in struct.unpack(f"<{len(blob)}b", blob)]


def build_sqlite_index(
    db_path: str | Path,
    concepts_dir: str | Path | None = None,
    base_model: str | None = DEFAULT_EMBEDDING_MODEL,
    adapter_dir: str | Path | None = None,
    device: str | None = None,
    onnx_model_dir: str | Path | None = None,
    mrl_dims: list[int] | None = None,
    embedding_dtype: str = "float32",
) -> dict[str, Any]:
    concepts = load_concepts(concepts_dir)
    resolved_concepts_dir = str(resolve_concepts_dir(concepts_dir))
    adapter_source = resolve_adapter_source(adapter_dir)
    verified_count = sum(1 for c in concepts if c.get("status") == "verified")
    out = Path(db_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    conn = sqlite3.connect(str(out))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(
        """
        CREATE TABLE index_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE concepts (
            concept_id TEXT PRIMARY KEY,
            canonical_term TEXT NOT NULL,
            chinese_term TEXT NOT NULL,
            domain TEXT NOT NULL,
            domain_label TEXT NOT NULL,
            priority TEXT NOT NULL,
            concept_type TEXT NOT NULL,
            register TEXT NOT NULL,
            aliases_json TEXT NOT NULL,
            slang_json TEXT NOT NULL,
            slang_records_json TEXT NOT NULL,
            definition TEXT NOT NULL,
            related_terms_json TEXT NOT NULL,
            confusable_terms_json TEXT NOT NULL,
            disambiguation TEXT NOT NULL,
            search_keywords_json TEXT NOT NULL,
            source_json TEXT NOT NULL,
            status TEXT NOT NULL,
            e5_passage TEXT NOT NULL
        );

        CREATE VIRTUAL TABLE concepts_fts USING fts5(
            concept_id UNINDEXED,
            domain UNINDEXED,
            canonical_tokens,
            chinese_tokens,
            alias_tokens,
            slang_tokens,
            definition_tokens,
            keyword_tokens,
            tokenize = 'unicode61'
        );

        CREATE TABLE concept_embeddings (
            concept_id TEXT PRIMARY KEY,
            dim INTEGER NOT NULL,
            vector BLOB NOT NULL,
            FOREIGN KEY (concept_id) REFERENCES concepts(concept_id)
        );

        CREATE TABLE concept_embeddings_mrl (
            concept_id TEXT NOT NULL,
            dim INTEGER NOT NULL,
            dtype TEXT NOT NULL,
            scale REAL,
            vector BLOB NOT NULL,
            PRIMARY KEY (concept_id, dim)
        );
        """
    )

    family = detect_model_family(base_model) if base_model else "e5"
    pooling = pooling_for_family(family)
    passages: list[str] = []
    for c in concepts:
        passage = format_passage_for_model(c, family=family)
        passages.append(passage)
        dom = c["domain"]
        dom_label = DOMAINS[dom]["label"]
        conn.execute(
            """
            INSERT INTO concepts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                c["concept_id"],
                c["canonical_term"],
                c["chinese_term"],
                dom,
                dom_label,
                c.get("priority", DOMAINS[dom]["priority"]),
                c["concept_type"],
                c.get("register", "formal_standard"),
                json.dumps(c.get("aliases", []), ensure_ascii=False),
                json.dumps(c.get("slang", []), ensure_ascii=False),
                json.dumps(c.get("slang_records", []), ensure_ascii=False),
                c["definition"],
                json.dumps(c.get("related_terms", []), ensure_ascii=False),
                json.dumps(c.get("confusable_terms", []), ensure_ascii=False),
                c.get("disambiguation", ""),
                json.dumps(c.get("search_keywords", []), ensure_ascii=False),
                json.dumps(source_list(c.get("source", [])), ensure_ascii=False),
                c["status"],
                passage,
            ),
        )
        conn.execute(
            """
            INSERT INTO concepts_fts VALUES (?,?,?,?,?,?,?,?)
            """,
            (
                c["concept_id"],
                dom,
                cjk_tokenize(c["canonical_term"]),
                cjk_tokenize(c["chinese_term"]),
                cjk_tokenize(" ".join(c.get("aliases", []))),
                cjk_tokenize(" ".join(c.get("slang", []))),
                cjk_tokenize(c["definition"] + " " + c.get("disambiguation", "")),
                cjk_tokenize(" ".join(c.get("search_keywords", []))),
            ),
        )

    dim = 0
    embs: torch.Tensor | None = None
    model_family = family
    onnx_base_model = ""
    if onnx_model_dir:
        onnx_encoder = OnnxEncoder(onnx_model_dir)
        onnx_base_model = str(onnx_encoder.manifest.get("base_model") or "")
        embs = onnx_encoder.encode_texts(passages, batch_size=32)
        dim = int(embs.size(1))
    elif base_model:
        dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if family == "qwen3":
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
        load_kwargs: dict[str, Any] = {}
        if dev.type == "cuda" and torch.cuda.is_bf16_supported():
            load_kwargs["dtype"] = torch.bfloat16
        model = AutoModel.from_pretrained(base_model, **load_kwargs).to(dev)
        if adapter_source:
            model = PeftModel.from_pretrained(model, adapter_source).to(dev)
        embs = encode_texts(model, tokenizer, passages, dev, pooling=pooling)
        dim = int(embs.size(1))
    if embs is not None:
        for c, vec in zip(concepts, embs):
            conn.execute(
                "INSERT INTO concept_embeddings VALUES (?,?,?)",
                (c["concept_id"], dim, pack_f32(vec)),
            )
        if embedding_dtype not in {"float32", "int8"}:
            raise ValueError(f"Unsupported embedding_dtype: {embedding_dtype!r}")
        for dim_mrl in mrl_dims or []:
            d = int(dim_mrl)
            if d <= 0 or d > dim:
                continue
            sliced = truncate_and_normalize(embs, d)
            for c, vec in zip(concepts, sliced):
                if embedding_dtype == "int8":
                    scale, blob = pack_int8(vec)
                else:
                    scale, blob = 1.0, pack_f32(vec)
                conn.execute(
                    "INSERT INTO concept_embeddings_mrl VALUES (?,?,?,?,?)",
                    (c["concept_id"], d, embedding_dtype, scale, blob),
                )

    meta = {
        "schema_version": "1",
        "concepts_count": str(len(concepts)),
        "verified_count": str(verified_count),
        "candidate_count": str(len(concepts) - verified_count),
        "concepts_dir": resolved_concepts_dir,
        "embedding_dim": str(dim),
        "mrl_dims": ",".join(str(int(d)) for d in (mrl_dims or [])),
        "mrl_embedding_dtype": embedding_dtype if (mrl_dims or []) else "",
        "onnx_model_dir": str(Path(onnx_model_dir).resolve()) if onnx_model_dir else "",
        "base_model": base_model or onnx_base_model,
        "adapter_dir": adapter_source or "",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for k, v in meta.items():
        conn.execute("INSERT INTO index_meta VALUES (?,?)", (k, v))

    conn.commit()
    conn.close()
    return {"db_path": str(out.resolve()), "concepts_count": len(concepts), "embedding_dim": dim}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DevLex SQLite FTS5 + Dense vector index.")
    parser.add_argument("--db", default=str(repo_root() / "artifacts" / "devlex.sqlite"))
    parser.add_argument("--concepts-dir", default=None, help="Concept catalog dir (default: v3 3,000-concept catalog).")
    parser.add_argument("--tier", choices=sorted(MODEL_TIERS), default=DEFAULT_MODEL_TIER)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--adapter", default=None, help=f"Local adapter dir or HF repo id (default: {DEFAULT_ADAPTER_REPO}).")
    parser.add_argument("--no-adapter", action="store_true", help="Build dense embeddings from the base model without LoRA.")
    parser.add_argument("--no-dense", action="store_true", help="Build FTS5 index only without embeddings.")
    parser.add_argument("--onnx-model-dir", default=None, help="Build dense vectors with an exported ONNX model directory.")
    parser.add_argument("--mrl-dims", default=None, help="Comma-separated Matryoshka dims for concept_embeddings_mrl.")
    parser.add_argument("--embedding-dtype", choices=["float32", "int8"], default="float32")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    tier = MODEL_TIERS[args.tier]
    base_model = args.base_model or (None if args.onnx_model_dir else tier["embedding"])
    if args.no_adapter or args.onnx_model_dir:
        adapter = None
    else:
        adapter = args.adapter or tier["adapter"]
    summary = build_sqlite_index(
        db_path=args.db,
        concepts_dir=args.concepts_dir,
        base_model=None if args.no_dense else base_model,
        adapter_dir=adapter if not args.no_dense else None,
        device=args.device,
        onnx_model_dir=args.onnx_model_dir,
        mrl_dims=[int(x) for x in args.mrl_dims.split(",") if x.strip()] if args.mrl_dims else None,
        embedding_dtype=args.embedding_dtype,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
