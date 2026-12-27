"""Lightweight ONNX Runtime encoder for exported Matryoshka DevLex embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer


class OnnxEncoder:
    def __init__(
        self,
        model_dir: str | Path,
        *,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        max_length: int | None = None,
        provider: str = "CPUExecutionProvider",
        prefer_int8: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        manifest_path = self.model_dir / "onnx_manifest.json"
        self.manifest: dict[str, Any] = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        )
        self.max_length = int(max_length or self.manifest.get("max_length") or 192)
        if model_path is not None:
            self.model_path = Path(model_path)
        elif prefer_int8 and (self.manifest.get("int8") or {}).get("path"):
            candidate = Path(self.manifest["int8"]["path"])
            if not candidate.is_file():
                candidate = self.model_dir / candidate.name
            self.model_path = candidate
        elif (self.manifest.get("fp32") or {}).get("path"):
            candidate = Path(self.manifest["fp32"]["path"])
            if not candidate.is_file():
                candidate = self.model_dir / candidate.name
            self.model_path = candidate
        else:
            self.model_path = self.model_dir / "model_int8.onnx"
            if not self.model_path.is_file():
                self.model_path = self.model_dir / "model_fp32.onnx"
        tok_dir = tokenizer_path or self.manifest.get("tokenizer_dir")
        if tok_dir and Path(tok_dir).is_dir():
            tok_dir = Path(tok_dir)
        elif (self.model_dir / "tokenizer").is_dir():
            tok_dir = self.model_dir / "tokenizer"
        else:
            tok_dir = tokenizer_path or self.model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        pooling = str(self.manifest.get("pooling") or "last_token")
        if pooling == "last_token":
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        self.session = ort.InferenceSession(str(self.model_path), providers=[provider])

    def encode_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        output_dim: int | None = None,
    ) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        for start in range(0, len(texts), max(1, int(batch_size))):
            raw = self.tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            feeds = {
                "input_ids": raw["input_ids"].astype("int64"),
                "attention_mask": raw["attention_mask"].astype("int64"),
            }
            out = self.session.run(["embeddings"], feeds)[0].astype("float32")
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.clip(norms, 1e-12, None)
            if output_dim is not None and 0 < output_dim < out.shape[1]:
                out = out[:, :output_dim]
                out = out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)
            chunks.append(torch.from_numpy(out.copy()))
        if not chunks:
            return torch.empty((0, 0), dtype=torch.float32)
        return torch.cat(chunks, dim=0)
