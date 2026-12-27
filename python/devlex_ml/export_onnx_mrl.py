"""Export the MRL-ListKD encoder to ONNX and dynamically quantize it to INT8.

The exported ONNX graph outputs the full normalized Matryoshka embedding
(default 1024 dims).  Any supported prefix dimension (e.g. 128/256/512/1024)
is obtained by slicing the first ``d`` values and L2 re-normalizing, which is
mathematically equivalent to running the MRL prefix in PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

from devlex_ml.catalog import detect_model_family, repo_root
from devlex_ml.train_encoder import pooling_for_family


class DevLexOnnxEncoder(nn.Module):
    """Pooling + L2 normalization wrapper with an ONNX-traceable forward pass."""

    def __init__(self, backbone: nn.Module, pooling: str, output_dim: int | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        self.output_dim = output_dim

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        if self.pooling == "last_token":
            seq_len = input_ids.shape[1]
            sums = attention_mask.sum(dim=1)
            right_idx = (sums - 1).clamp(min=0, max=seq_len - 1).long()
            left_idx = torch.full_like(right_idx, seq_len - 1)
            # If the final token is a real token, the sequence is right-padded;
            # otherwise it is left-padded and the final position is the last token.
            idx = torch.where(attention_mask[:, -1] > 0, left_idx, right_idx)
            batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
            pooled = hidden[batch_idx, idx]
        elif self.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            mask = attention_mask.unsqueeze(-1).type_as(hidden)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = (hidden * mask).sum(dim=1) / counts
        pooled = F.normalize(pooled, p=2, dim=-1)
        if self.output_dim is not None and self.output_dim < pooled.size(-1):
            pooled = F.normalize(pooled[..., : self.output_dim], p=2, dim=-1)
        return pooled


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_backbone(base_model: str, adapter: str | None, device: torch.device) -> tuple[Any, str]:
    family = detect_model_family(base_model)
    pooling = pooling_for_family(family)
    load_kwargs: dict[str, Any] = {"dtype": torch.float32}
    if family == "qwen3":
        load_kwargs["attn_implementation"] = "eager"
    backbone = AutoModel.from_pretrained(base_model, **load_kwargs)
    if hasattr(backbone, "config") and hasattr(backbone.config, "use_cache"):
        backbone.config.use_cache = False
    if adapter:
        backbone = PeftModel.from_pretrained(backbone, adapter)
        backbone = backbone.merge_and_unload()
    backbone.eval()
    backbone.to(device)
    return backbone, pooling


class _Qwen3TraceableMask:
    """Temporarily replace transformers' vmap-based Qwen3 causal mask for tracing."""

    def __init__(self) -> None:
        self._mod: Any | None = None
        self._orig_causal: Any | None = None
        self._orig_sliding: Any | None = None
        self._has_sliding_attr = False

    def __enter__(self) -> "_Qwen3TraceableMask":
        import transformers.models.qwen3.modeling_qwen3 as qwen3_mod

        def _causal_mask(
            config: Any,
            input_embeds: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            cache_position: torch.Tensor | None = None,
            past_key_values: Any = None,
            position_ids: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            bsz, seq_len, _ = input_embeds.shape
            dtype = input_embeds.dtype
            device = input_embeds.device
            positions = torch.arange(seq_len, device=device)
            causal = positions[:, None] >= positions[None, :]
            allowed = causal[None, None, :, :]
            if attention_mask is not None:
                allowed = allowed & (attention_mask[:, None, None, :] > 0)
            allowed = allowed.expand(bsz, 1, seq_len, seq_len)
            mask = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
            return mask.masked_fill(~allowed, torch.finfo(dtype).min)

        self._mod = qwen3_mod
        self._orig_causal = getattr(qwen3_mod, "create_causal_mask", None)
        self._has_sliding_attr = hasattr(qwen3_mod, "create_sliding_window_causal_mask")
        self._orig_sliding = getattr(qwen3_mod, "create_sliding_window_causal_mask", None)
        qwen3_mod.create_causal_mask = _causal_mask
        if self._has_sliding_attr:
            qwen3_mod.create_sliding_window_causal_mask = _causal_mask
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._mod is not None:
            if self._orig_causal is not None:
                self._mod.create_causal_mask = self._orig_causal
            if self._has_sliding_attr and self._orig_sliding is not None:
                self._mod.create_sliding_window_causal_mask = self._orig_sliding


def export_onnx_encoder(
    *,
    base_model: str,
    adapter: str | None,
    tokenizer_path: str | None,
    output_dir: str | Path,
    prefix_dims: list[int] | None = None,
    opset: int = 17,
    verify_texts: list[str] | None = None,
    device: str | torch.device = "cpu",
    max_length: int = 192,
    quantization: str = "int8",
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    backbone, pooling = _load_backbone(base_model, adapter, dev)
    tokenizer_src = tokenizer_path or base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    if detect_model_family(base_model) == "qwen3":
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(out_dir / "tokenizer")

    hidden_dim = int(getattr(backbone.config, "hidden_size", 0) or 0)
    if hidden_dim <= 0:
        with torch.no_grad():
            dummy_probe = tokenizer(["probe"], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            dummy_probe = {k: v.to(dev) for k, v in dummy_probe.items()}
            hidden_dim = int(backbone(**dummy_probe).last_hidden_state.size(-1))
    wrapper = DevLexOnnxEncoder(backbone, pooling, output_dim=None).to(dev).eval()

    samples = verify_texts or ["给 AI 喂上下文", "这个页面看起来很土，不够高级", "context engineering"]
    tok = tokenizer(samples, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    tok = {k: v.to(dev) for k, v in tok.items()}
    dummy_ids = tok["input_ids"].cpu()
    dummy_mask = tok["attention_mask"].cpu()
    wrapper_cpu = wrapper.cpu().eval()
    fp32_path = out_dir / "model_fp32.onnx"
    export_ctx = _Qwen3TraceableMask() if detect_model_family(base_model) == "qwen3" else None
    if export_ctx is not None:
        export_ctx.__enter__()
    try:
        torch.onnx.export(
            wrapper_cpu,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["embeddings"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "embeddings": {0: "batch_size"},
            },
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    finally:
        if export_ctx is not None:
            export_ctx.__exit__()
    with torch.no_grad():
        ref = wrapper_cpu(dummy_ids, dummy_mask).float().cpu().numpy()

    quant_path = out_dir / "model_int8.onnx"
    quantized = False
    if quantization == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic  # local optional dependency

        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(quant_path),
            weight_type=QuantType.QInt8,
        )
        quantized = True

    import numpy as np
    import onnxruntime as ort

    def _run_onnx(path: Path) -> tuple[Any, dict[str, float]]:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feeds = {
            "input_ids": dummy_ids.numpy().astype("int64"),
            "attention_mask": dummy_mask.numpy().astype("int64"),
        }
        outs = session.run(["embeddings"], feeds)[0]
        lat: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            session.run(["embeddings"], feeds)
            lat.append((time.perf_counter() - t0) * 1000.0)
        arr, arr_ref = outs.astype("float32"), ref.astype("float32")
        dots = (arr * arr_ref).sum(axis=1)
        norms = np.linalg.norm(arr, axis=1) * np.linalg.norm(arr_ref, axis=1)
        cos = dots / np.clip(norms, 1e-12, None)
        return outs, {
            "min_cosine": round(float(cos.min()), 6),
            "mean_cosine": round(float(cos.mean()), 6),
            "latency_ms_p50": round(float(statistics.median(lat)), 3),
            "latency_ms_p95": round(float(sorted(lat)[int(round(0.95 * (len(lat) - 1)))]), 3),
        }

    fp32_metrics = _run_onnx(fp32_path)
    int8_metrics = _run_onnx(quant_path) if quantized else None
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "base_model": base_model,
        "adapter": adapter,
        "pooling": pooling,
        "max_length": max_length,
        "hidden_size": hidden_dim,
        "prefix_dims": sorted(prefix_dims or [128, 256, 512, 1024]),
        "output_dim": hidden_dim,
        "opset": opset,
        "quantization": quantization if quantized else "none",
        "tokenizer_dir": str((out_dir / "tokenizer").resolve()),
        "fp32": {
            "path": str(fp32_path.resolve()),
            "size_bytes": fp32_path.stat().st_size,
            "sha256": _sha256(fp32_path),
            "verification": fp32_metrics[1],
        },
        "int8": None,
    }
    if quantized:
        manifest["int8"] = {
            "path": str(quant_path.resolve()),
            "size_bytes": quant_path.stat().st_size,
            "sha256": _sha256(quant_path),
            "verification": int8_metrics[1],
        }
    (out_dir / "onnx_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--base-model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dims", default="128,256,512,1024")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--quantization", choices=["int8", "none"], default="int8")
    args = parser.parse_args(argv)
    base_model = args.base_model
    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        base_model = str((cfg.get("model") or {}).get("name_or_path", base_model))
    dims = [int(x.strip()) for x in args.dims.split(",") if x.strip()]
    manifest = export_onnx_encoder(
        base_model=base_model,
        adapter=args.adapter,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        prefix_dims=dims,
        opset=args.opset,
        device=args.device,
        max_length=args.max_length,
        quantization=args.quantization,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
