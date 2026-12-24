# DevLex v3 Plan / Status (2026-12-23)

## Completed

1. **v3 training dataset** — `data/training_v3/`
   - Source catalog: verified 300 concepts (`data/concepts/`, 50/domain)
   - Added all **1,500 Qwen4-35B AI vague queries**
     (`data/external/ai_vague_queries_300.jsonl`, 5/concept, 300/300 concepts,
     own-term/duplicate/near-duplicate filtered) to train.
   - Counts: **11,392 train / 4,612 val**; hard-negative coverage 1.0.
   - Builder: `python/devlex_ml/build_dataset.py --extra-train-queries ... --no-eval-benchmark`
   - Dataset stats: `data/training_v3/dataset_stats.json`

2. **v3 training config** — `cluster/nemotron_3_embed_8b_v3_gpu3.yaml`
   - Default main model: `nvidia/Nemotron-3-Embed-8B-BF16`
   - Recommended adapter lineage: v1 recipe (`devlex-v3-nemotron-3-embed-8b-lora`)
   - 6 epochs, batch 16 / grad-accum 2, LoRA r=16 alpha=32, A800 80GB.

3. **Concept expansion generator** — `python/devlex_ml/expand_concepts.py`
   - Uses offline Qwen4-35B runtime (`transformers 5.27`, official Qwen4
     tokenizer, 2× A800, `device_map=sequential`).
   - Produces six-domain-schema candidates with `status=ai_generated_candidate`
     and book-inspired provenance.

4. **Inputs discovered on disk**
   - `/mnt/data/Documents/Knowledge-base/架构师/03、【带搜索】系统架构设计师第二版.pdf` (721 pages)
   - `/mnt/data/Documents/Graduate/06_Career/软件设计师.pdf` (1 page)
   - No separate aesthetics/typography/frontend-design book PDFs found in the
     searched workspace/Documents paths.

## Still required for v3

1. **3,000-concept catalog** (`data/concepts_v3/`, 500/domain)
   - Qwen4-35B generation was piloted on 2× A800: ~1 concept/min/job at
     ~full schema output; 2,700 new concepts would take >12 h per shard.
     Expansion jobs were cancelled after confirming throughput, to avoid
     occupying GPUs without finishing.
   - Recommended next step: extract a book/glossary term bank first (the 721-page
     architecture book + user-provided design/aesthetics books), then use Qwen4
     only to normalize/enrich compact candidate batches.
2. **15,000-query v3 evaluation set** (`data/eval_v3/ai_vague_queries_15000.jsonl`)
   - Run after the 3,000-concept catalog exists:
     `PYTHONPATH=python .venv/bin/python -m devlex_ml.generate_ai_queries --concepts-dir data/concepts_v3 --model ... --qwen4-runtime ... --per-concept 5 --shard-count 2 --output ...`
   - Filter own-term leakage and exact/near duplicates against
     `data/training_v3/{train,val}.jsonl` and the source 300-concept catalog.
   - Must be generated fresh (do not reuse the 1,500 training AI queries as
     evaluation).
3. **v3 training run** — submit `cluster/nemotron_3_embed_8b_v3_gpu3.yaml` on
   A800 after catalog expansion frees GPU slots.
4. **v3 evaluation** — evaluate candidate adapters on 3,000 concepts / 15,000
   AI vague queries with `eval_encoder.py --concepts-dir data/concepts_v3
   --benchmark data/eval_v3/ai_vague_queries_15000.jsonl`.

## Candidate catalog extraction result (web sources)

- Extracted raw web glossary rows: 5,707 unique terms across 20 sources
  (MDN 615, Glossary of Design 778, iSAQB 236, CNCF 82, Wikipedia AI/CS 637,
  Jargon File 2,290, software-craft-glossary 435, UX/UI/design/AI/slang others).
- Selected balanced candidate catalog: **3,000 total = 500/domain** in
  `data/concepts_v3_candidates/catalog/` (50 verified existing + 450 web
  candidates per domain). Schema validated by `load_concepts`.
- Provenance: every candidate carries `source`, `source_url`, `license`,
  `definition_language`, `translation_status`; 2,525 lack `chinese_term` and
  require Qwen4/curation enrichment; slang/relations also need enrichment.

## Enrichment completed (2026-12-23)

- Promoted enriched catalog to `data/concepts_v3/` (6 × 500 = 3,000).
- Schema validation: `load_concepts('data/concepts_v3')` → 3,000 valid entries.
- Filled all 2,525 missing `chinese_term` entries (Google Translate batch;
  475 already source-provided/existing). Translated 317 non-English candidate
  definitions to English.
- Enriched all 2,700 candidates: aliases (including Chinese alias / acronym),
  related_terms + confusable_terms (same-domain e5 embedding + lexical
  similarity), disambiguation (definition/confusable template), and
  search_keywords.
- Slang: 2,340 candidates generated with Qwen4-35B via vLLM HTTP API; 360
  visual-design candidates use deterministic term-based fallback
  (`slang_source=template_fallback`) because the shared Qwen4 server was
  interrupted during the last batches.
- Manifest: `data/concepts_v3_manifest.json`; intermediate candidates remain
  in `data/concepts_v3_candidates/`.

## v3 evaluation set generated (2026-12-23)

- `data/eval_v3/ai_vague_queries_15000.jsonl`: 15,000 unique `ai_vague`
  queries covering all 3,000 concepts (5/concept, 2,500/domain).
- Generated with Qwen4-35B via vLLM on 4 GPUs (main jobs: 418923; top-up:
  418953); raw 16,073 queries; filtered against training_v3 and all legacy
  training/benchmark queries, own-term leakage, duplicates and 4-gram near
  duplicates. 3 clean hand-written top-ups were added for two concepts whose
  own 2-character Chinese terms were too generic (`slang.ed`, `se.relationship`).
- Final validation: 15,000 rows, 3,000 concepts, exactly 5 per concept,
  0 own-term leaks, 0 exact duplicates, 0 exact training overlap;
  `data/eval_v3/dataset_stats.json`.

## v3 training + evaluation completed (2026-12-24)

- Job 418992: COMPLETED, 05:27:12 elapsed; training 18,549.8s; eval 6m44s.
- Adapter: 171MB, downloaded locally `artifacts/runs/devlex-v3-nemotron-3-embed-8b-lora/`
  (SHA256 `dbee771a...489930`, matches remote).
- Published model: `lanshi/devlex-v3-nemotron-3-embed-8b-lora` (public;
  13 files; base normalized to `nvidia/Nemotron-3-Embed-8B-BF16`).
- Published eval results: `lanshi/devlex-eval-results/v3/nemotron-3-embed-8b-lora/`.
- Collection updated (11 entries total).
- v3 benchmark (3,000 concepts / 15,000 queries): base → LoRA R@1
  0.6331 → 0.7238, R@5 0.8811 → 0.9311, MRR@5 0.7322 → 0.8081,
  NDCG@5 0.7697 → 0.8392, val R@1 0.7901 → 0.9235.

## v3 engineering integration (2026-12-24)

- Default runtime catalog switched to `data/concepts_v3` (3,000 concepts;
  500/domain). `data/concepts` remains the verified 300-concept profile
  (`profile="verified"` in Python; `--data-dir data/concepts` in Rust CLI).
- Default `quality` model tier adapter switched to published
  `lanshi/devlex-v3-nemotron-3-embed-8b-lora`.
- Python index/retriever accept both local adapter paths and Hugging Face repo
  ids; `index_sqlite.py` exposes `--tier` (`budget|balanced|quality`, default
  `quality`), `--base-model`, `--adapter`, `--no-adapter`, `--no-dense` and
  stores catalog/status/adapter metadata in `index_meta`.
- Rust catalog parser accepts both v3 string provenance and verified list
  provenance; Rust CLI defaults to the v3 catalog and reports verified vs
  candidate counts in `validate`.
- Python retriever/MCP expose `catalog_concepts` in response payloads; tests
  cover default v3 catalog, v3 source shape, v3 tier defaults, and v3 FTS/MCP
  resolution.
