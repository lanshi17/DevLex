# AGENTS.md

DevLex (**Developer Language & Terminology Retrieval**) is a developer jargon translator
and professional terminology mapping engine (`Jargon / Natural Language -> Canonical Concept
Retrieval` + `Reverse Terminology Search`). It pairs a zero-dependency Rust CLI/library
(`devlex`) with a Python PEFT/LoRA fine-tuning, SQLite FTS5 + Dense hybrid retrieval, and
MCP (`resolve_term`) stack.

## Layout

- `src/` — zero-dependency Rust crate (`devlex` bin + lib, edition 2024, `rust-version = "1.85"`):
  - `src/lib.rs` — library root exposing `version()`, `json`, `catalog`, `retriever`, `cli`.
  - `src/json.rs` — zero-dependency JSON parser and escaper.
  - `src/catalog.rs` — 6-domain concept schema, slang register/provenance types, validator.
  - `src/retriever.rs` — CJK-bigram + ASCII BM25-like lexical/alias/slang & reverse retriever.
  - `src/cli.rs` — `run(args, out, err)` dispatcher (`version`, `validate`, `list`, `resolve`, `reverse`, `help`).
  - `src/main.rs` — thin entry point forwarding to `devlex::cli::run`.
- `data/concepts/` — 6 verified domain concept catalogs (`ai_agent`, `software_engineering`,
  `frontend_architecture`, `visual_design`, `ui_ux`, `community_slang`, 300 total).
- `data/concepts_v3/` — default v3 catalog (3,000 concepts = 300 verified + 2,700
  web-extracted candidates; 500/domain; every entry enriched and schema-valid).
- `data/concepts_v3_ext/` — v3_ext extension catalog (3,028 concepts; adds 28
  high-frequency human-annotated concepts and 43 aliases for DevLex-Real remapping).
- `data/eval_v3/` — 3,000-concept / 15,000-query Qwen4-35B AI vague benchmark.
- `data/eval_v4/` — DevLex-Real silver seed (343 real Stack Overflow titles) and
  500-query dual-annotation template with Cohen's κ merge tooling.
- `data/eval_v5/` — frozen DevLex-Real-v5 splits (`agreed_only` 138,
  `both_mapped` 217, `all` 326), adjudication queue (188), catalog-gap queue
  (174), and local Label Studio adjudication JSON/config/project metadata.
- `data/training/` — generated contrastive triplets (`train.jsonl`, `val.jsonl`,
  `eval_benchmark.jsonl`, `dataset_stats.json`) with 35/25/20/10/10 ratios and hard negatives.
- `python/devlex_ml/` — PEFT LoRA fine-tuning/evaluation and production hybrid retrieval
  (`build_dataset.py`, `train_encoder.py`, `eval_encoder.py`, `export_adapter.py`,
  `distill_teacher_scores.py`, `multi_concept.py`, `clean_v3_catalog.py`,
  `eval_e3.py`, `build_devlex_real.py`, `eval_llm_baseline.py`,
  `agent_ab_eval.py`, `export_onnx_mrl.py`, `onnx_encoder.py`,
  `upload_devlex_real_to_labelstudio.py`, `import_devlex_real_annotations.py`,
  `build_v3_ext_catalog.py`, `prepare_v5_benchmark.py`,
  `build_adjudication_labelstudio.py`,
  `run_v5_mock_baseline.py`,
  `catalog.py` profiles/tiers, `index_sqlite.py`, `retriever.py`),
  SQLite FTS5 + Dense indexer/retriever (`index_sqlite.py`, `retriever.py`), and JSON-RPC
  stdio MCP server (`mcp_server.py` exposing `resolve_term`).
- `cluster/` — `peft-cluster-finetuning` Slurm config (`config.yaml`), resource plan
  (`resource_plan.json`), syntax-verified Slurm batch scripts (`job.sbatch`,
  `devlex_v4_experiment_template.sbatch`), and v3/v4 experiment configs for `furong`.
- `docs/v4-research-plan.md` — v4 GP-CRA / ORCP / MRL-ListKD research and
  experiment plan.
- `docs/v4-evaluation-implementation-path.md` — sourced implementation path for
  strong-LLM API baselines, real coding-agent task generation, and blind evaluation.
- `docs/v5-research-plan.md` — v5 plan: frozen DevLex-Real-v5 splits, strong-LLM
  API baseline, Coding Agent blind A/B, controlled v5 ablations, and end-to-end
  ONNX packaging.
- `tests/test_devlex_ml.py` — Python unit/integration test suite.
- `tests/mock_openai_server.py` — local OpenAI-compatible mock server for
  strong-LLM baseline protocol tests.
- `artifacts/` (gitignored) — trained LoRA checkpoints, adapters, eval reports, `devlex.sqlite`.
- `Cargo.toml` / `Cargo.lock` — Rust package metadata and committed lockfile.

## Build and test

Run from the repo root with writable `TMPDIR`:

```bash
export TMPDIR="$PWD/target/tmp" && mkdir -p "$TMPDIR"
cargo build                                  # compile bin + lib
cargo test                                   # unit tests + doctests
cargo clippy --all-targets -- -D warnings    # lint
cargo fmt --check                            # formatting
./target/debug/devlex                        # smoke test -> prints "devlex 0.1.0"
./target/debug/devlex validate               # validate default 3,000-concept v3 catalog
./target/debug/devlex validate --data-dir data/concepts  # verified 300-concept catalog
PYTHONPATH=python .venv/bin/python -m unittest discover -s tests -v
```

The Rust **gate** is all four of build/test/clippy/fmt green. Quote the command and its
result when reporting work; a change is done when the gate passes, not when it compiles.

## Conventions

- Land Rust behaviour as `pub` items under `src/` with `#[cfg(test)] mod tests` beside them;
  keep `src/main.rs` free of business logic.
- Prefer `std` in Rust. When a crate is genuinely needed, add it with a one-line note on what
  it buys.
- Keep `artifacts/`, `.venv/`, weights, and SQLite build outputs gitignored.
- Follow `peft-cluster-finetuning` rules for Slurm runs: never submit/cancel without explicit
  user confirmation, never assume cluster partition/account/QoS/GPU memory, and validate
  checkpoints with `validate_checkpoint.py`.

## Known pitfalls

- **`TMPDIR` is read-only here.** `/mnt/data/tmp/lanshi` is mounted read-only, so `cargo test`
  doctests and `git commit` fail unless `export TMPDIR="$PWD/target/tmp" && mkdir -p "$TMPDIR"`.
- **`HF_ENDPOINT` redirect**: `hf-mirror.com` may return HTTP 308 to `huggingface.co`; set
  `HF_ENDPOINT=https://huggingface.co` (with local proxy `127.0.0.1:7890`) when fetching
  models from Hugging Face Hub.
- **Plain `ssh` fails here**: `/etc/ssh/ssh_config.d` is owned by `nobody:nogroup`; use
  `ssh -F ~/.ssh/config ...` and `GIT_SSH_COMMAND="ssh -F ~/.ssh/config" git push`.
- `cargo test` runs bin, lib, and doctest stages separately; run plain `cargo test`.
- Bin and lib share the name `devlex`: `devlex::version()` resolves from `main.rs` cleanly.
- The repo is initialized with `origin` = `git@github.com:lanshi17/DevLex.git` (`master`).
