"""Validate and merge a DevLex LoRA adapter into a standalone encoder model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import DEFAULT_EMBEDDING_MODEL


def export_merged(base_model: str, adapter_dir: str | Path, output_dir: str | Path) -> Path:
    adapter = Path(adapter_dir)
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json not found in {adapter}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModel.from_pretrained(base_model)
    merged = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    merged.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge DevLex LoRA adapter into base encoder.")
    parser.add_argument("--base-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = export_merged(args.base_model, args.adapter, args.output)
    print(f"[devlex-export] merged standalone encoder written to {out}")


if __name__ == "__main__":
    main()
