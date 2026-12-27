# DevLex

**Developer Language & Terminology Retrieval** — a developer jargon translator and professional terminology mapping engine (`Jargon / Natural Language → Canonical Concept Retrieval` + `Reverse Terminology Search`).

DevLex bridges the gap between how engineers, AI practitioners, PMs, and designers talk informally (*"给 AI 喂上下文"*, *"屎山代码"*, *"页面没有呼吸感"*, *"这个页面看起来很土，不够高级"*) and the canonical engineering / UI-UX terminology needed to search, communicate, and prompt coding agents accurately.

## Architecture (v3)

- **6-Domain Concept Catalog**: default runtime catalog is the **v3 3,000-concept catalog** ([data/concepts_v3/](data/concepts_v3/)) with 500 concepts/domain: 300 verified concepts + 2,700 web-extracted candidates carrying source/license provenance and `status=web_extracted_candidate` (pending human review). The verified-only 300-concept catalog remains at [data/concepts/](data/concepts/) and is selectable with `--data-dir data/concepts` (Rust CLI) or `profile="verified"` (`load_concepts`). All entries include `chinese_term`, `concept_type`, `register`, `slang`, `slang_records`, `related_terms`, `confusable_terms`, `disambiguation`, and `search_keywords`.
- **Terminology encoder**: Default tier is **`nvidia/Nemotron-3-Embed-8B-BF16` + v3 PEFT LoRA adapter** (`lanshi/devlex-v3-nemotron-3-embed-8b-lora`), paired with `Qwen/Qwen3-Reranker-0.6B`. `Qwen/Qwen3-Embedding-4B` + v1 LoRA is the balanced tier, `Qwen/Qwen3-Embedding-0.6B` + v1 LoRA is the budget tier, and `intfloat/multilingual-e5-small` remains supported as the legacy lightweight adapter. Contrastive InfoNCE fine-tuning uses in-batch negatives and explicit `confusable_terms` hard negatives (`35%` Chinese colloquial / `25%` dev slang / `20%` design descriptions / `10%` English aliases & abbreviations / `10%` confusable contrast pairs).
- **Slurm Cluster PEFT Packaging** ([cluster/](cluster/)): Configured with the `peft-cluster-finetuning` workflow (`cluster/config.yaml`, `cluster/resource_plan.json`, `cluster/job.sbatch`) for `furong` GPU nodes; checkpoints match `validate_checkpoint.py`.
- **SQLite FTS5 + Dense Hybrid Retriever with Reranker** ([python/devlex_ml/retriever.py](python/devlex_ml/retriever.py)): Retrieves top-30 candidates from dense cosine similarity plus SQLite FTS5 BM25 (CJK bigram tokenization) via Reciprocal Rank Fusion, then reranks to top-5 with `Qwen/Qwen3-Reranker-0.6B` (yes/no causal-LM reranker; `--no-reranker` falls back to pure hybrid ranking).
- **MCP Server (`resolve_term`)** ([python/devlex_ml/mcp_server.py](python/devlex_ml/mcp_server.py)): Zero-extra-dependency JSON-RPC 2.0 stdio MCP server supporting both `mode="resolve"` (1:1, 1:N, N:1, domain disambiguation) and `mode="reverse"` (Reverse Terminology Search with Dribbble / Behance / Awwwards / GitHub keywords).
- **Zero-Dependency Rust CLI & Core Library** ([src/](src/)): Fast compiled `devlex` binary for catalog validation and offline lexical/alias/slang + reverse terminology lookup.

### Model tiers

| Tier | Embedding | Recommended adapter | Reranker (inference-only) | Cluster config |
|---|---|---|---|---|
| `budget` | `Qwen/Qwen3-Embedding-0.6B` | `lanshi/devlex-qwen3-emb-0.6b-lora` (v1) | `Qwen/Qwen3-Reranker-0.6B` | `cluster/qwen3_embedding_0.6b.yaml` |
| `balanced` | `Qwen/Qwen3-Embedding-4B` | `lanshi/devlex-qwen3-emb-4b-lora` (v1) | `Qwen/Qwen3-Reranker-0.6B` | `cluster/qwen3_embedding_4b_gpu3.yaml` |
| `quality` (default) | `nvidia/Nemotron-3-Embed-8B-BF16` | `lanshi/devlex-v3-nemotron-3-embed-8b-lora` (v3) | `Qwen/Qwen3-Reranker-0.6B` | `cluster/nemotron_3_embed_8b_v3_gpu3.yaml` |

The tier registry lives in `devlex_ml.catalog.MODEL_TIERS`. `DEFAULT_MODEL_TIER` is
`quality`, so `DEFAULT_EMBEDDING_MODEL=nvidia/Nemotron-3-Embed-8B-BF16`,
`DEFAULT_ADAPTER_REPO=lanshi/devlex-v3-nemotron-3-embed-8b-lora`, and
`DEFAULT_RERANKER_MODEL=Qwen/Qwen3-Reranker-0.6B`. The v3 adapter is trained on the
v3 300-concept recipe plus 1,500 Qwen4-35B AI vague queries and evaluated on the
3,000-concept / 15,000-query v3 benchmark. Legacy v1/v2 adapters remain published
for comparison. The `quality`
embedding uses `model_type=ministral3` and requires `transformers>=5.5.0`
(the furong cluster venv uses 5.22.2; the local workspace venv is 4.57.3).

### Dataset scale (v2)

| File | Rows | Coverage |
|---|---:|---|
| `data/training/train.jsonl` | 9892 unique queries (9600 synthetic + 292 Stack Overflow) | 300 concepts / 6 domains |
| `data/training/val.jsonl` | 4612 unique queries (4561 synthetic + 51 Stack Overflow) | 300 concepts / 6 domains |
| `data/training/eval_benchmark.jsonl` | 720 stratified queries | 300 concepts / 6 domains |

The 720-row benchmark is stratified as `one_to_one` 360, `disambiguation` 120,
`one_to_many` 120, and `reverse_search` 120. It retains the 60 original curated
rows (`source=curated`) and adds 660 held-out-template rows (`source=heldout_template`)
generated from catalog fields; generated benchmark queries are excluded from
train/val by exact raw-query matching. There is still no real query-log corpus in
this repository, so these generated rows are synthetic coverage, not observed
production traffic. Evaluation reports include per-task metrics and deterministic
95% bootstrap confidence intervals (`benchmark_ci95`, `benchmark_by_task_ci95`).

### External data acquisition (v2)

`python/devlex_ml/collect_external_data.py` collects open external terminology and
query datasets into `data/external/` with per-row source URLs and licenses:

| Source | File | Rows | License |
|---|---|---:|---|
| Wikidata entities | `wikidata_concepts.jsonl` | 84 | CC0-1.0 |
| Wikipedia intro extracts | `wikipedia_concepts.jsonl` | 130 | CC BY-SA 4.0 |
| Wiktionary entries | `wiktionary_entries.jsonl` | 20 | CC BY-SA 4.0 |
| MDN Web Docs Glossary | `mdn_glossary.jsonl` | 24 | CC-BY-SA-2.5 |
| GitHub MIT glossaries | `github_glossaries.jsonl` | 298 | MIT |
| Stack Overflow question titles | `stackoverflow_queries.jsonl` | 2459 | CC BY-SA (per item) |
| Stack Overflow silver-labeled queries | `stackoverflow_labeled.jsonl` | 343 | CC BY-SA (per item) |
| Stack Overflow candidate shortlists | `stackoverflow_candidates.jsonl` | 361 | CC BY-SA (per item) |
| Alias/translation candidates | `alias_candidates.jsonl` | 203 | mixed, see rows |

`data/external/manifest.json` records source counts, licenses, and acquisition
metadata. These rows are collected candidates and are **not** auto-merged into the
curated catalog or benchmark; Stack Overflow rows are genuine public question
titles but only weakly domain-tagged, and alias candidates require review before
merging into `data/concepts/`. Re-run with:

```bash
PYTHONPATH=python .venv/bin/python -m devlex_ml.collect_external_data
PYTHONPATH=python .venv/bin/python -m devlex_ml.label_stackoverflow
```

`label_stackoverflow.py` applies deterministic lexical silver labeling (canonical
terms, aliases, search keywords, domain gating, acronym case matching) and emits
high-confidence single-label rows for training plus shortlists for manual review.
The training builder consumes labeled rows explicitly:

```bash
PYTHONPATH=python .venv/bin/python -m devlex_ml.build_dataset \
  --total-train 9600 \
  --external-queries data/external/stackoverflow_labeled.jsonl
```

### Cluster results (v1: furong GPU3, 3200 train / 680 val, 60-query benchmark)

| Tier | Job(s) | Base benchmark R@1 | LoRA benchmark R@1 | LoRA MRR@5 | LoRA NDCG@5 | Val R@1 | Verified |
|---|---|---:|---:|---:|---:|---:|---|
| `budget` Harrier-OSS-v1-0.6B | 409846 | 0.9667 | 0.9833 | 0.9917 | 0.9648 | 0.8368 -> 0.9912 | yes |
| `balanced` Qwen3-Embedding-4B | 409738 + 409843 | 0.9333 | 0.9833 | 0.9917 | 0.9724 | 0.8706 -> 0.9956 | yes |
| `quality` Nemotron-3-Embed-8B-BF16 | 410213 | 0.9833 | 1.0000 | 1.0000 | 0.9756 | 0.9426 -> 0.9971 | yes |

### v2 expanded results (9,892 train / 4,612 val / 720 benchmark, 300 concepts)

| Tier | Model | Job | Base R@1 | LoRA R@1 | LoRA R@5 | MRR@5 | NDCG@5 | Val R@1 | Verified |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| budget | Harrier-OSS-v1-0.6B | 413126 | 0.8653 | 0.9875 | 1.0000 | 0.9932 | 0.8537 | 0.9900 | yes |
| budget (Qwen3 small) | Qwen3-Embedding-0.6B | 415108 | 0.8486 | 0.9889 | 1.0000 | 0.9937 | 0.8493 | 0.9887 | yes |
| balanced | Qwen3-Embedding-4B | 413127 | 0.9097 | 0.9917 | 1.0000 | 0.9955 | 0.8707 | 0.9900 | yes |
| quality | Nemotron-3-Embed-8B-BF16 | 413128 | 0.9222 | 0.9764 | 1.0000 | 0.9882 | 0.8572 | 0.9792 | yes |

On the expanded 720-query v2 benchmark, the two 0.6B small models are
effectively tied at the top for small-model R@1: Qwen3-Embedding-0.6B leads
on R@1/MRR@5/hard-negative margin (0.9889 / 0.9937 / 0.6194), while
Harrier-OSS-v1-0.6B leads slightly on NDCG@5 and val R@1 (0.8537 / 0.9900).

The full nine-adapter comparison (including v1 adapters cross-evaluated on
the common v2 720-query benchmark, plus structured JSON/CSV and raw metrics)
is published at
[lanshi/devlex-eval-results](https://huggingface.co/datasets/lanshi/devlex-eval-results),
with a full [technical report](https://huggingface.co/datasets/lanshi/devlex-eval-results/blob/main/TECHNICAL_REPORT.md)
and [local copy](docs/technical-report.md), and is linked from the Hugging Face collection.

### AI vague-query stress test (final model selection)

To avoid the ceiling effects of the small closed v2 benchmark, 1,500 vague,
non-professional user queries were generated from the 300 concepts with
`Qwen4-35B-A3B` (5 queries per concept; no canonical-term leakage or near
duplicates). All nine adapters were evaluated on that same 1,500-query set:

| Model | Base R@1 | LoRA R@1 | LoRA NDCG@5 |
|---|---:|---:|---:|
| **Nemotron-3-Embed-8B (v1)** | 0.7267 | **0.7673** | **0.8854** |
| Qwen3-Embedding-4B (v1) | 0.6453 | 0.7340 | 0.8657 |
| Nemotron-3-Embed-8B (v2) | 0.7267 | 0.7200 | 0.8552 |
| Qwen3-Embedding-4B (v2) | 0.6453 | 0.7033 | 0.8452 |
| Qwen3-Embedding-0.6B (v1) | 0.4867 | 0.6113 | 0.7761 |
| Qwen3-Embedding-0.6B (v2) | 0.4867 | 0.5933 | 0.7614 |
| Harrier-OSS-v1-0.6B (v2) | 0.4753 | 0.5773 | 0.7374 |
| Harrier-OSS-v1-0.6B (v1) | 0.4753 | 0.5700 | 0.7485 |
| multilingual-e5-small (v1) | 0.2333 | 0.3860 | 0.5785 |

The realistic vague-query set breaks the v2 saturation (R@1 range 0.386–0.767)
and reverses several v2 rankings: Nemotron-8B v1 and Qwen3-4B v1 lead, while
v2 adapters overfit the template benchmark (notably Nemotron-8B v2 falls below
its base model). The default stack is therefore **Nemotron-3-Embed-8B-BF16
+ v1 LoRA adapter + Qwen3-Reranker-0.6B**, with Qwen3-4B v1 + 0.6B reranker
as the balanced fallback and Qwen3-0.6B v1 as the budget fallback. Evaluation
files are in `artifacts/eval/ai_vague_300/`; the stress-test queries are in
`data/external/ai_vague_queries_300.jsonl`.

### v3 data / training / evaluation setup

- **v3 training dataset:** `data/training_v3/` is built from the 300-concept
  catalog (`data/concepts/`, 50/domain) plus all 1,500 Qwen4-35B AI vague
  queries (`data/external/ai_vague_queries_300.jsonl`) appended to train:
  **11,392 train / 4,612 val**, hard-negative coverage 1.0. Rebuild with:
  `PYTHONPATH=python .venv/bin/python -m devlex_ml.build_dataset --concepts-dir data/concepts --output-dir data/training_v3 --total-train 9600 --external-queries data/external/stackoverflow_labeled.jsonl --extra-train-queries data/external/ai_vague_queries_300.jsonl --no-eval-benchmark`
- **v3 training config:** `cluster/nemotron_3_embed_8b_v3_gpu3.yaml`
  (same v1 LoRA recipe on the v3 training split; default main model).
- **v3 enriched candidate catalog (3,000 entries = 500/domain):**
  `data/concepts_v3/` contains six domain files built from
  `python/devlex_ml/extract_web_concepts.py` +
  `python/devlex_ml/build_v3_candidate_catalog.py` +
  `python/devlex_ml/enrich_v3_translations.py` +
  `python/devlex_ml/enrich_v3_fields.py` +
  `python/devlex_ml/merge_v3_slang.py` from 20 public/open glossary and
  terminology sources (MDN, Wikipedia AI/CS glossaries, iSAQB, CNCF,
  glossary-of-design, software-craft-glossary, UX/UI/slang sources) plus the
  verified 300 catalog. All 3000 entries pass `load_concepts` schema validation;
  300 are verified existing entries and 2,700 are marked
  `status=web_extracted_candidate` with source URL and license.
  - `chinese_term`: 3000/3000 nonempty (2,525 translated, 475 source/existing)
  - `aliases`, `slang`, `related_terms`, `confusable_terms`,
    `disambiguation`, `search_keywords`: 3000/3000 nonempty
  - `slang`: 2,340 candidates generated with Qwen4-35B; the 360 visual-design
    fallback entries were replaced by the deterministic v4 visual slang set
    (`python/devlex_ml/clean_v3_catalog.py`)
  - v4 cleaning removed 220 Persian/non-CJK-Latin aliases, 261 invalid/duplicate
    aliases, 95 duplicate/sentence-like keywords, applied curated translation
    fixes (`Widow / Orphan → 孤行/寡行`, `Scale → 比例/尺度`), and kept only
    same-domain, lexically plausible symmetric relations; report:
    `data/concepts_v3_cleaning_report.json`
  - Relations remain enrichment signals pending human review; aliases,
    keywords, and disambiguation are programmatic enrichments
  - Still requires human review before removing the `web_extracted_candidate`
    distinction; exact catalog size is 3,000 (>= 3,000 requirement, not less).
- **v3 evaluation set:** `data/eval_v3/ai_vague_queries_15000.jsonl` —
  **3,000 concepts / 15,000 Qwen4-35B AI vague queries** (exactly 5 per
  concept, 2,500 per domain). Generated via vLLM (jobs 418923 + top-up
  418953; raw 16,073 queries); filtered against all training data and own
  terms (0 own-term leaks, 0 exact duplicates, 0 training overlap); 3 queries
  were clean manual top-ups for two generic 2-character terms. Stats:
  `data/eval_v3/dataset_stats.json`. The expanded catalog remains a
  candidate set pending human review and must not be confused with the
  verified 300-concept catalog.
- **v3 trained model:** `lanshi/devlex-v3-nemotron-3-embed-8b-lora`
  (published public; Job 418992, 2,136 steps, 5h09m training, 171MB adapter).
  On the 3,000-concept / 15,000 AI vague benchmark: base → LoRA R@1
  0.6331 → **0.7238**, R@5 0.8811 → **0.9311**, NDCG@5 0.7697 → **0.8392**;
  val R@1 0.7901 → **0.9235**. Results are also under
  `lanshi/devlex-eval-results/v3/` and the adapter is in the Hugging Face
  collection (11 entries total).
- **v4 research implementation and completed experiments:**
  - `python/devlex_ml/train_encoder.py`: false hard-negative masking +
    query-owned hard-negative margins (CAM), GP-CRA geometry preservation
    (base anchor + relative topology KL), `passage_mode=frozen_base` query-only
    LoRA ablation, and Matryoshka `ListKL + Margin-MSE` distillation.
  - `python/devlex_ml/distill_teacher_scores.py`: offline 8B + Qwen3-Reranker
    Top-M teacher soft-ranking cache builder (always includes gold + all hard
    negatives; supports sharding).
  - `python/devlex_ml/multi_concept.py`: ORCP orthogonal residual selection
    with taxonomy graph modulation, MMR baseline, adaptive `1:1` / `1:N`
    cardinality, and disambiguation warnings; wired into
    `retriever.py` / `mcp_server.py` (`strategy=topk|mmr|residual`,
    `intent_cardinality`, `primary_count`, `disambiguation_warnings`,
    `residual_sim`, `graph_adjustment`).
  - `python/devlex_ml/eval_encoder.py` / `eval_retriever.py`: Seen-300 vs
    Unseen-2,700 split metrics with bootstrap CI, geometry drift diagnostics,
    `--eval-dims 128,256,512,1024` MRL Pareto evaluation, `topk/mmr/residual`
    comparison, and P50/P95 latency.
  - `cluster/*_v4_*.yaml` + `cluster/devlex_v4_experiment_template.sbatch`:
    E1 (CAM), E2a (`frozen_base`), E2b (GP-CRA), E4 (MRL-ListKD) configs for
    `furong`, all awaiting explicit confirmation before `sbatch`.
  - `python/devlex_ml/clean_v3_catalog.py`: reproducible v3 catalog cleaner;
    `python/devlex_ml/multi_concept.py` has no trained-model dependency, so
    ORCP can be exercised locally on existing vectors with
    `--multi-concept-strategy residual`.
  - `python/devlex_ml/eval_e3.py`: single-pass E3 comparison of
    `topk / mmr / residual_no_graph / residual` with per-task metrics,
    cardinality F1, selection latency, and ORCP parameter sweeps.
  - `python/devlex_ml/build_devlex_real.py`: builds the `data/eval_v4/`
    DevLex-Real silver seed + 500-query dual-annotation template, computes
    Cohen's κ, and merges adjudicated annotations.
  - `python/devlex_ml/export_onnx_mrl.py` + `onnx_encoder.py`:
    exports Qwen3-Embedding-0.6B MRL-ListKD to ONNX FP32/INT8 with
    verification manifest; `index_sqlite.py` / `retriever.py` support
    ONNX-encoded quantized MRL embeddings (`concept_embeddings_mrl`) and
    `--dense-dim` / `--onnx-model-dir` local retrieval.
  - `python/devlex_ml/eval_llm_baseline.py` + `agent_ab_eval.py`:
    strong-LLM Zero-shot/Few-shot/RAG baseline harness (recall, OOS /
    hallucination rate, consistency, latency, cost) and blinded Coding-Agent
    A/B aggregation (win rates, paired bootstrap deltas, turn reduction).
  - `python/devlex_ml/upload_devlex_real_to_labelstudio.py`: uploads the
    500-query DevLex-Real dual-annotation template to Label Studio; project 132
    uploaded on `lab-frp:8080` (`data/eval_v4/labelstudio_upload_manifest.json`).
  - `python/devlex_ml/import_devlex_real_annotations.py`: imports the completed
    project-132 dual annotations, resolves annotator IDs to the DevLex catalog,
    computes Cohen's κ / agreement, and writes `devlex_real_eval.jsonl` (326
    in-taxonomy rows), `devlex_real_agreed.jsonl` (138 agreed rows),
    `devlex_real_disagreements.jsonl`, and
    `data/eval_v4/devlex_real_annotation_report.json`.
  - `python/devlex_ml/build_v3_ext_catalog.py`: builds `data/concepts_v3_ext/`
    (3,028 concepts = v3 3,000 + 28 high-frequency human-proposed concepts and
    43 aliases) without modifying the reproducible v3 baseline.
- `docs/v4-evaluation-implementation-path.md`: sourced roadmap for strong-LLM
  API baselines (Inspect AI / Promptfoo / lm-eval), real coding-agent tasks
  (SWE-bench Verified/Multimodal, SWE-smith, Terminal-Bench, Design2Code), and
  human/LLM blind evaluation (Label Studio, Arena-Hard-Auto, Bradley-Terry).
- `docs/v5-research-plan.md`: v5 plan grounded in v4 evidence — frozen
  DevLex-Real-v5 splits, strong-LLM API baseline, real Coding Agent blind A/B,
  controlled Qwen0.6B v5 ablations, and 3,028-concept end-to-end ONNX packaging.
- `python/devlex_ml/prepare_v5_benchmark.py` + `data/eval_v5/`: frozen v5
  benchmark splits (138 agreed-only core / 217 both-mapped / 326 all),
  adjudication queue (188 rows) and catalog-gap queue (174 rows).
- `python/devlex_ml/build_adjudication_labelstudio.py`: local-only generator for
  `data/eval_v5/labelstudio_adjudication_tasks.json` (188 tasks),
  `labelstudio_adjudication_config.xml`, and
  `labelstudio_adjudication_project.json` (not uploaded).
- `tests/mock_openai_server.py`: local OpenAI-compatible mock server used by
  `test_strong_llm_baseline_with_mock_openai_server` to test the full
  `eval_llm_baseline.py` CLI over HTTP (zero-shot/few-shot/RAG, repeats,
  cost/latency, auth, schema, and prompt checks).
- `python/devlex_ml/run_v5_mock_baseline.py`: runs the mock strong-LLM baseline
  end-to-end on all three DevLex-Real-v5 splits (`agreed_only` 138,
  `both_mapped` 217, `all` 326) with deterministic wrong/OOS injection and
  writes checks + reports to `artifacts/runs/v5-mock-baseline/`.

### v4 experiment results summary (2026-12-27)

完整实验报告见 [docs/v4-experiment-report.md](docs/v4-experiment-report.md)（含执行矩阵、全部表格、协议、局限与复现命令）。

**15,000 AI vague 查询集（3,000 概念）主结果**

| Model / 实验 | Base R@1 | FT R@1 | FT R@5 | FT NDCG@5 | Drift |
|---|---:|---:|---:|---:|---:|
| Nem8B E0 v3 adapter | 0.6331 | **0.7238** | **0.9311** | **0.8392** | — |
| Nem8B E1 CAM | 0.6317 | 0.7122 | 0.9251 | 0.8306 | 0.4348 |
| Nem8B E2a frozen_base | 0.6317 | 0.5845 | 0.8481 | 0.7287 | 0.3915 |
| Nem8B E2b GP-CRA | 0.6317 | 0.6204 | 0.8781 | 0.7615 | **0.2236** |
| Qwen0.6B CAM | 0.3324 | 0.5339 | 0.8060 | 0.6815 | 0.4183 |
| Qwen0.6B CAM+ListKD (no MRL) | 0.3324 | **0.5843** | 0.8421 | 0.7259 | 0.2671 |
| Qwen0.6B E4 GP-CRA+MRL-ListKD | 0.3321 | 0.5350 | 0.8156 | 0.6875 | 0.0697 |
| Qwen0.6B CAM+MRL (no KD) | 0.3324 | 0.5459 | 0.8169 | 0.6930 | 0.3946 |
| Qwen0.6B GP-CRA+ListKD (no MRL) | 0.3324 | 0.5463 | 0.8206 | 0.6957 | 0.0653 |

Qwen MRL-ListKD 15k 维度扫描：128d `0.4482` / 256d `0.4839` / 512d `0.5255` / 1024d `0.5350`。GP-CRA 在 Nem8B/Qwen 上显著降低 geometry drift，但 15k 集上以 R@1 为代价。

**E3 ORCP / MMR**

- 7 个模型上 top-1 零损伤（R@1 完全一致）；ORCP 在 E0 Nem8B `multi-R@5 0.7819 → 0.7832` / NDCG@5 `0.8042 → 0.8053`，E2b Nem8B `0.7656 → 0.7688`，E4 `0.7950 → 0.7956`，收益有限。
- 默认 `stop_ratio=0.58` 基数 F1 `0.13–0.14`；Qwen sweep `stop_ratio=0.35` 提升至 `0.5016`；延迟 topk p50 `~0.20ms` vs ORCP/MMR `~4.1–4.4ms`。

**DevLex-Real 人类双标与真实查询评测（326 in-taxonomy 查询 × 3,028 `v3_ext` 概念）**

- 500 题 × 2 标注 = 1,000 条；v3_ext 新增 28 条高频概念 + 43 条别名（3,000 → 3,028），映射覆盖率 `27.49% → 45.14%`；in-taxonomy 查询 `233 → 326`，agreed `103 → 138`。
- 映射后全体双标 κ_exact `0.5218` / per-concept κ `0.6524` / Jaccard `0.6813`；双方均有映射（n=217）κ_exact `0.6297` / Jaccard `0.7680`。原始归一化标签 κ_exact `0.2534`。
- DevLex-Real 评测：Nem8B E0 v3 R@1 `0.6779` 最高；Qwen0.6B 上 GP-CRA R@1 `0.6595` 最高（base `0.6166`），E4 MRL-ListKD 1024d `0.6350`、256d `0.6288`；真实查询 Seen/Unseen R@1 约 `0.70–0.82` / `0.37–0.51`。完整 11 个适配器表见实验报告。

**端侧 ONNX INT8 / MRL**

- `model_int8.onnx` ~571 MiB 自包含；INT8 vs FP32 cosine mean `0.8197` / min `0.7767`；CPU p50 `25.99ms` vs `58.29ms`；SQLite `artifacts/devlex_onnx_qwen06_mrl.sqlite` ~36 MB；300 概念 dense R@1 `0.9806`。

**仍待执行**：真实强 LLM API baseline（需 API endpoint/key）、Coding Agent 真实任务 A/B 与盲评（任务集/沙箱）、DevLex-Real 尾部 174 条 out-of-taxonomy 与 79 条冲突仲裁。

The v1 results below were measured before the v2 catalog/dataset expansion
and should not be treated as scores on the 720-query benchmark. Hybrid retrieval can be evaluated end-to-end on the same benchmark (dense +
FTS5 BM25 + RRF, optionally `--reranker-model`):

```bash
PYTHONPATH=python .venv/bin/python -m devlex_ml.eval_retriever \
  --db artifacts/devlex-harrier.sqlite
```

Hybrid retrieval on the 60-query benchmark (top-5):

| Tier | Configuration | R@1 | R@5 | multi-R@5 | NDCG@5 |
|---|---|---:|---:|---:|---:|
| budget Harrier-OSS-v1-0.6B | Dense + FTS5 BM25 + RRF | 1.0000 | 1.0000 | 0.9633 | 0.9728 |
| budget Harrier-OSS-v1-0.6B | + Qwen3-Reranker-0.6B (top-20) | 1.0000 | 1.0000 | 0.9733 | 0.9794 |
| balanced Qwen3-Embedding-4B | Dense + FTS5 BM25 + RRF | 0.9833 | 1.0000 | 0.9700 | 0.9755 |
| balanced Qwen3-Embedding-4B | + Qwen3-Reranker-0.6B (top-30) | 1.0000 | 1.0000 | 0.9733 | 0.9794 |
| quality Nemotron-3-Embed-8B-BF16 | Dense + FTS5 BM25 + RRF | 1.0000 | 1.0000 | 0.9700 | 0.9787 |
| quality Nemotron-3-Embed-8B-BF16 | + Qwen3-Reranker-8B (top-30) | 1.0000 | 1.0000 | 0.9667 | 0.9761 |

## Quick Start

### 1. Rust CLI (`devlex`)

```bash
export TMPDIR="$PWD/target/tmp" && mkdir -p "$TMPDIR"
cargo build
./target/debug/devlex validate                         # default: 3,000-concept v3 catalog
./target/debug/devlex validate --data-dir data/concepts # verified 300-concept catalog
./target/debug/devlex resolve "给 AI 喂上下文"
./target/debug/devlex reverse "我想让页面有那种苹果官网一样的高级、干净、通透的感觉"
```

### 2. Contrastive Dataset & PEFT LoRA Fine-Tuning

```bash
PYTHONPATH=python .venv/bin/python -m devlex_ml.build_dataset \
  --total-train 9600 \
  --external-queries data/external/stackoverflow_labeled.jsonl
PYTHONPATH=python .venv/bin/python -m devlex_ml.train_encoder \
  --config cluster/config.yaml \
  --output-root artifacts/runs/devlex-e5-small-lora
PYTHONPATH=python .venv/bin/python -m devlex_ml.eval_encoder \
  --config cluster/config.yaml \
  --adapter artifacts/runs/devlex-e5-small-lora/adapter \
  --output artifacts/runs/devlex-e5-small-lora/evaluation/metrics.json
```

### 3. SQLite FTS5 + Dense Hybrid Index & Query

```bash
PYTHONPATH=python .venv/bin/python -m devlex_ml.index_sqlite \
  --db artifacts/devlex.sqlite \
  --concepts-dir data/concepts_v3 \
  --tier quality \
  --adapter artifacts/runs/devlex-v3-nemotron-3-embed-8b-lora/adapter

PYTHONPATH=python .venv/bin/python -m devlex_ml.retriever "这个页面看起来很土，不够高级" --domain visual_design
PYTHONPATH=python .venv/bin/python -m devlex_ml.retriever "我想让页面有那种苹果官网一样的高级、干净、通透的感觉" --mode reverse
```

`index_sqlite.py` defaults to the v3 3,000-concept catalog and the quality tier
(`nvidia/Nemotron-3-Embed-8B-BF16` + `lanshi/devlex-v3-nemotron-3-embed-8b-lora`);
`--tier`, `--base-model`, `--adapter`, `--no-adapter`, and `--no-dense` allow
offline / lightweight overrides. For a fast local FTS5-only smoke index without
loading the 8B encoder:

```bash
PYTHONPATH=python .venv/bin/python -m devlex_ml.index_sqlite \
  --db artifacts/devlex.sqlite --no-dense
PYTHONPATH=python .venv/bin/python -m devlex_ml.retriever \
  --db artifacts/devlex.sqlite --fts-only --no-reranker "毛玻璃效果"
```

Default reranking uses `Qwen/Qwen3-Reranker-0.6B` over the top-30 dense+BM25
candidates before returning top-5 (`--no-reranker` disables it):

```bash
PYTHONPATH=python .venv/bin/python -m devlex_ml.retriever \
  "毛玻璃效果" --reranker-model Qwen/Qwen3-Reranker-0.6B --candidate-k 30 --top-k 5
```

### 4. MCP Server (`resolve_term`)

Register in Claude Code / Codex / Cursor MCP config:

```json
{
  "mcpServers": {
    "devlex": {
      "command": "/path/to/DevLex/.venv/bin/python",
      "args": ["-m", "devlex_ml.mcp_server", "--db", "/path/to/DevLex/artifacts/devlex.sqlite"],
      "env": { "PYTHONPATH": "/path/to/DevLex/python" }
    }
  }
}
```

## License

GPL-3.0-only. Upstream MIT-licensed terminology references (`microsoft/Microsoft-AI-Decision-Framework`, `do-community/developer-glossary`) are attributed in concept `source` fields.
