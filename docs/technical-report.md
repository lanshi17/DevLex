# DevLex Fine-Tuned Embedding Adapters — Comparative Evaluation Technical Report

**Date:** 2026-12-23  
**v4 update:** 2026-12-27 — follow-up v4 study (3,000-concept AI vague 15k, GP-CRA/CAM/ORCP/MRL-ListKD ablations, 500-query human dual-annotated DevLex-Real benchmark, and INT8 ONNX deployment) is summarized in [docs/v4-experiment-report.md](v4-experiment-report.md).
**Evaluation artifacts:** [https://huggingface.co/datasets/lanshi/devlex-eval-results](https://huggingface.co/datasets/lanshi/devlex-eval-results)  
**Model collection:** [DevLex Fine-tuned Adapters](https://huggingface.co/collections/lanshi/devlex-fine-tuned-adapters-6b2a7f4206b3e853ed4f6fb3)

## Executive summary

> **v4 update (2026-12-27):** The v4 study extends evaluation beyond the 300-concept v2 benchmark. On the 3,000-concept / 15,000-query AI vague set, the existing Nemotron-8B v3 adapter remains the strongest overall R@1 (0.7238), while GP-CRA substantially reduces geometry drift (0.4348 → 0.2236) and improves unseen-concept R@1 over frozen-base (0.5721 → 0.6123); on Qwen3-Embedding-0.6B, CAM+ListKD (no MRL) reaches the best R@1 (0.5843). ORCP preserves Top-1 exactly while giving small multi-concept/NDCG gains; sweep shows `stop_ratio=0.35` restores cardinality F1 from 0.1328 to 0.5016. A 500-query human dual-annotated DevLex-Real benchmark yields 326 in-taxonomy evaluation queries after v3_ext catalog expansion (3,000 → 3,028 concepts; mapped token coverage 27.49% → 45.14%). On DevLex-Real, Nemotron-8B E0-v3 (R@1 0.6779) and Qwen0.6B GP-CRA (0.6595) lead their model families, revealing a distinct real-query ranking vs the synthetic set. ONNX INT8 exports cut CPU latency from 58.29ms to 25.99ms with 0.8197 mean cosine agreement. Full tables, protocols, and caveats are in [v4-experiment-report.md](v4-experiment-report.md).

This report compares nine fine-tuned DevLex PEFT LoRA adapters across two dataset generations and five base encoder families: `multilingual-e5-small`, `Harrier-OSS-v1-0.6B`, `Qwen3-Embedding-0.6B`, `Qwen3-Embedding-4B`, and `Nemotron-3-Embed-8B-BF16`. All nine adapters were evaluated on a shared **720-query / 300-concept** v2 benchmark with 4,612 validation queries using the same dense-retrieval evaluation code and the same 300-concept catalog. The five v1 adapters were cross-evaluated on this v2 benchmark (Slurm Job 416586 on GPU1, 00:08:27); the four v2 adapters reuse their final v2 evaluation runs. Shared base models produce identical base R@1 across independent evaluations, confirming protocol consistency.

**Headline conclusions**

- **Best overall:** `Qwen3-Embedding-4B (v2)` — R@1 **0.9917**, MRR@5 **0.9955**, NDCG@5 **0.8707**, Val R@1 **0.9900**.
- **Best ~0.6B small models:** `Qwen3-Embedding-0.6B (v2)` and `Harrier-OSS-v1-0.6B (v2)` are statistically indistinguishable on R@1: 0.9889 vs 0.9875 (one query out of 720). Qwen3-0.6B leads on R@1/MRR@5/hard-negative margin (0.6194); Harrier-0.6B leads slightly on NDCG@5 (0.8537) and Val R@1 (0.9900).
- **Training data matters:** every v2-trained adapter beats its v1 counterpart on the common v2 benchmark: Harrier 0.9639 → 0.9875, Qwen3-0.6B 0.9569 → 0.9889, Qwen3-4B 0.9736 → 0.9917, Nemotron-8B 0.9611 → 0.9764 (R@1).
- **Larger is not automatically better:** `Nemotron-3-Embed-8B-BF16 (v2)` reaches R@1 0.9764 and NDCG@5 0.8572 (slightly below its base 0.8588), with final train loss 0.00055 vs val loss 0.048 — an overfitting signal.
- **Legacy lightweight:** `multilingual-e5-small (v1)` improves R@1 from 0.7097 to 0.9472, but trails all decoder embedders; its 5.4 MB adapter makes it useful for CPU/low-memory extraction.

## 1. Scope and protocol

DevLex maps developer jargon, Chinese/English colloquialisms and vague UI/UX descriptions to canonical engineering and design concepts. Each adapter is a PEFT LoRA adapter over an embedding backbone; evaluation uses dense cosine similarity between the encoded query and 300 concept passages (top-5).

![Dataset expansion v1 to v2](assets/dataset_scaling.png)

### Dataset generations

| Property | v1 | v2 |
|---|---|---|
| Concepts | 86 | 300 (50 per domain) |
| Domains | 6 | 6 |
| Training queries | 3,200 | 9,892 (292 external StackOverflow) |
| Validation queries | 680 | 4,612 (51 external StackOverflow) |
| Benchmark queries | 60 | 720 (60 curated + 660 held-out template) |
| Benchmark task distribution | mostly one-to-one (50/60) | one_to_one 360; one_to_many 120; disambiguation 120; reverse_search 120 |
| Training category ratios | zh 35% / slang 25% / design 20% / alias 10% / confusable 10% | zh 34.0% / slang 24.3% / design 19.4% / alias 9.7% / confusable 9.7% / external 3.0% |

**Common v2 evaluation protocol.** All nine adapters are evaluated against the same 300-concept catalog and the same 720-query benchmark. Each run reports base-model and LoRA metrics: Recall@1/3/5, MRR@5, multi-concept Recall@5, NDCG@5, validation Recall@1, hard-negative win rate and cosine margin. The v1 adapters are cross-generation baselines: trained on 86-concept v1 data, scored on the 300-concept v2 catalog and 720 queries. e5-small was evaluated locally on CPU with the same files.

## 2. Training configuration and compute

### 2.1 Optimisation configuration

| Model | Version | Base size | LoRA | Trainable params | Epochs | Batch × accum | LR | Seq len | Pooling |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B v2 | v2 | 4.088B | r32 / α64 | 66,060,288 | 6 | 32 × g1 | 0.00015 | 192 | last_token |
| Qwen3-0.6B v2 | v2 | 0.616B | r32 / α64 | 20,185,088 | 12 | 64 × g1 | 0.0002 | 192 | last_token |
| Harrier 0.6B v2 | v2 | 0.616B | r32 / α64 | 20,185,088 | 12 | 64 × g1 | 0.0002 | 192 | last_token |
| Nemotron-8B v2 | v2 | 7.997B | r16 / α32 | 44,564,480 | 6 | 4 × g8 | 0.0001 | 192 | mean |
| Qwen3-4B v1 | v1 | 4.088B | r32 / α64 | 66,060,288 | 6 | 32 × g1 | 0.00015 | 192 | last_token |
| Harrier 0.6B v1 | v1 | 0.616B | r32 / α64 | 20,185,088 | 12 | 64 × g1 | 0.0002 | 192 | last_token |
| Nemotron-8B v1 | v1 | 7.997B | r16 / α32 | 44,564,480 | 6 | 16 × g2 | 0.0001 | 192 | mean |
| Qwen3-0.6B v1 | v1 | 0.616B | r32 / α64 | 20,185,088 | 12 | 64 × g1 | 0.0002 | 192 | last_token |
| e5-small v1 | v1 | 0.119B | r16 / α32 | 1,339,392 | 6 | 8 × g2 | 0.0004 | 160 | mean |

All adapters use LoRA (`all-linear` target modules), bf16 training, gradient checkpointing, warmup ratio 0.1, weight decay 0.01, cosine LR schedule, seed 42, and contrastive triplet training with hard negatives mined from `confusable_terms` and same-domain siblings.

### 2.2 Compute footprint and convergence

| Model | Version | Steps | Slurm job | Elapsed | Peak VRAM | Init val loss | Final val loss | Final train loss | Adapter |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B v2 | v2 | 1854 | 413127 | 6.81h | 15.8GB | 0.7170 | 0.1011 | 0.1999 | 264.3MB |
| Qwen3-0.6B v2 | v2 | 1848 | 415108 | 3.85h | 8.7GB | 1.7901 | 0.5144 | 0.4790 | 80.8MB |
| Harrier 0.6B v2 | v2 | 1848 | 413126 | 3.85h | 8.7GB | 2.9989 | 0.5140 | 0.4866 | 80.8MB |
| Nemotron-8B v2 | v2 | 1860 | 413128 | 12.31h | 16.8GB | 0.5695 | 0.0483 | 0.0005 | 178.3MB |
| Qwen3-4B v1 | v1 | 600 | 409738 + 409843 | 0.88h | 15.7GB | 1.2763 | 0.5462 | 0.5994 | 264.3MB |
| Harrier 0.6B v1 | v1 | 600 | 409846 | 0.59h | 8.6GB | 3.1414 | 1.2441 | 1.2450 | 80.8MB |
| Nemotron-8B v1 | v1 | 600 | 410213 | 1.27h | 20.8GB | 0.9611 | 0.3105 | 0.2114 | 178.3MB |
| Qwen3-0.6B v1 | v1 | 600 | 406807 | 0.59h | 8.6GB | 2.1996 | 1.2268 | 1.2351 | 80.8MB |
| e5-small v1 | v1 | 378 | local (CPU smoke run 71.6s) | 0.02h | 0.4GB | 2.7306 | 0.3186 | 0.0309 | 5.4MB |

v1 adapters trained on A800-SXM4-80GB (GPU3) GPUs; v2 adapters trained on an RTX 3090 24GB (GPU1) with gradient checkpointing and per-model batch sizes. Wall-clock comparisons across generations are therefore indicative, not a controlled hardware benchmark. e5-small was a 71.6 s local smoke run.

![v2 training loss curves](assets/loss_curves_v2.png)

![v1 training loss curves](assets/loss_curves_v1.png)

## 3. Results on the common v2 benchmark

![Base vs LoRA R@1 leaderboard](assets/v2_leaderboard.png)

### 3.1 Overall leaderboard

| Rank | Model | Version | Base R@1 | LoRA R@1 | R@3 | R@5 | MRR@5 | NDCG@5 | Val R@1 | Hard-neg win | Hard-neg margin |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Qwen3-4B v2 | v2 | 0.9097 | **0.9917** | 0.9986 | 1.0000 | 0.9955 | 0.8707 | 0.9900 | 0.9994 | 0.5794 |
| 2 | Qwen3-0.6B v2 | v2 | 0.8486 | **0.9889** | 0.9972 | 1.0000 | 0.9937 | 0.8493 | 0.9887 | 0.9991 | 0.6194 |
| 3 | Harrier 0.6B v2 | v2 | 0.8653 | **0.9875** | 0.9986 | 1.0000 | 0.9932 | 0.8537 | 0.9900 | 0.9994 | 0.5992 |
| 4 | Nemotron-8B v2 | v2 | 0.9222 | **0.9764** | 1.0000 | 1.0000 | 0.9882 | 0.8572 | 0.9792 | 0.9995 | 0.5789 |
| 5 | Qwen3-4B v1 | v1 | 0.9097 | **0.9736** | 1.0000 | 1.0000 | 0.9868 | 0.8625 | 0.9332 | 0.9892 | 0.5002 |
| 6 | Harrier 0.6B v1 | v1 | 0.8653 | **0.9639** | 0.9972 | 0.9986 | 0.9795 | 0.8439 | 0.9315 | 0.9903 | 0.4769 |
| 7 | Nemotron-8B v1 | v1 | 0.9222 | **0.9611** | 1.0000 | 1.0000 | 0.9799 | 0.8602 | 0.9404 | 0.9909 | 0.5277 |
| 8 | Qwen3-0.6B v1 | v1 | 0.8486 | **0.9569** | 0.9986 | 1.0000 | 0.9778 | 0.8424 | 0.9152 | 0.9894 | 0.4857 |
| 9 | e5-small v1 | v1 | 0.7097 | **0.9472** | 0.9931 | 0.9958 | 0.9704 | 0.8331 | 0.9200 | 0.9896 | 0.3824 |

### 3.2 Per-task R@1

![Per-task heatmap](assets/v2_per_task_heatmap.png)

| Model | disambiguation | one_to_many | one_to_one | reverse_search | Overall R@1 |
|---|---|---|---|---|---|
| Qwen3-4B v2 | 1.0000 | 0.9833 | 1.0000 | 0.9667 | 0.9917 |
| Qwen3-0.6B v2 | 1.0000 | 0.9917 | 0.9889 | 0.9750 | 0.9889 |
| Harrier 0.6B v2 | 0.9917 | 0.9917 | 0.9917 | 0.9667 | 0.9875 |
| Nemotron-8B v2 | 0.9750 | 0.9500 | 0.9972 | 0.9417 | 0.9764 |
| Qwen3-4B v1 | 0.9500 | 0.9833 | 0.9861 | 0.9500 | 0.9736 |
| Harrier 0.6B v1 | 0.9500 | 0.9417 | 0.9833 | 0.9417 | 0.9639 |
| Nemotron-8B v1 | 0.9167 | 0.9333 | 0.9861 | 0.9583 | 0.9611 |
| Qwen3-0.6B v1 | 0.9000 | 0.9417 | 0.9806 | 0.9583 | 0.9569 |
| e5-small v1 | 0.8833 | 0.9417 | 0.9750 | 0.9333 | 0.9472 |

### 3.3 v1 vs v2 training on the same benchmark

![v1 vs v2 paired comparison](assets/v1_vs_v2_paired.png)

### 3.4 Parameter count vs retrieval quality

![Parameter count vs R@1](assets/param_vs_r1.png)

There is no monotonic size benefit: 4B v2 is best overall, while 8B Nemotron v2 sits below both 0.6B v2 adapters on R@1 and is nearly tied on NDCG@5. The two 0.6B v2 adapters approach 0.99 R@1 with ~81 MB adapters and ~616M base parameters, versus 264 MB / 4.09B for 4B v2.

## 4. Original v1 60-query benchmark results (context only)

Original 86-concept / 60-query results for the five v1 adapters are preserved for provenance; they are not directly comparable to the 720-query v2 table above.

| Model | Base R@1 | LoRA R@1 | R@3 | R@5 | MRR@5 | NDCG@5 | Val R@1 |
|---|---|---|---|---|---|---|---|
| Nemotron-8B v1 | 0.9833 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9756 | 0.9971 |
| Qwen3-0.6B v1 | 0.9000 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9645 | 0.9926 |
| Harrier 0.6B v1 | 0.9667 | **0.9833** | 1.0000 | 1.0000 | 0.9917 | 0.9648 | 0.9912 |
| Qwen3-4B v1 | 0.9333 | **0.9833** | 1.0000 | 1.0000 | 0.9917 | 0.9724 | 0.9956 |
| e5-small v1 | 0.7333 | **0.9333** | 0.9833 | 0.9833 | 0.9556 | 0.9374 | 0.9465 |

## 5. Analysis and discussion

### 5.1 Dataset generation dominates base-model scale

Training on v2 data improves every paired model on the common benchmark: paired R@1 gains are +2.36pp for Harrier, +3.20pp for Qwen3-0.6B, +2.36pp for Qwen3-4B, and +1.53pp for Nemotron-8B. Both 0.6B v2 adapters outperform both v1 4B and v1 Nemotron-8B adapters on R@1 (0.9889/0.9875 vs 0.9736/0.9611). A well-trained 0.6B model with expanded data is therefore a strong budget default.

### 5.2 Small-model comparison (0.6B class)

| Metric | Qwen3-Embedding-0.6B (v2) | Harrier-OSS-v1-0.6B (v2) | Winner |
|---|---|---|---|
| R@1 | **0.9889** | 0.9875 | Qwen3-0.6B (+1 query / 720) |
| R@3 | 0.9972 | **0.9986** | Harrier (+1 query / 720) |
| R@5 | 1.0000 | 1.0000 | tie |
| MRR@5 | **0.9937** | 0.9932 | Qwen3-0.6B |
| NDCG@5 | 0.8493 | **0.8537** | Harrier |
| Val R@1 | 0.9887 | **0.9900** | Harrier |
| Hard-neg margin | **0.6194** | 0.5992 | Qwen3-0.6B |

The difference in R@1 corresponds to a single query out of 720 (0.14pp). With n=720, the 95% normal-approximation interval near R@1≈0.99 is roughly ±0.7pp, so these two models are statistically indistinguishable. Qwen3-Embedding-0.6B has a slight advantage in first-hit recall and hard-negative separation; Harrier-OSS-v1-0.6B has a slight advantage in ranking quality (NDCG@5) and validation recall.

### 5.3 Qwen3-Embedding-4B and 8B scaling

`Qwen3-Embedding-4B (v2)` is the strongest overall model: R@1 0.9917, MRR@5 0.9955, NDCG@5 0.8707, Val R@1 0.9900 with a 4.09B base and 264 MB adapter. It improves over 0.6B v2 by +0.28pp R@1, +0.18pp MRR@5, and +2.14pp NDCG@5, at ~4× base parameters, 3.3× adapter size, and 1.8× training time on comparable RTX 3090 hardware (6.8 h vs 3.9 h).

`Nemotron-3-Embed-8B-BF16 (v2)` is the largest model (8.0B) but underperforms the other v2 adapters on the expanded benchmark: R@1 0.9764 and NDCG@5 0.8572 (slightly below its own base 0.8588). Training loss fell to 0.00055 by step 1860 while validation loss stayed at 0.048 — strong overfitting evidence on synthetic template queries. It took 12.3 hours and should be retuned (early stopping/regularization/fewer steps) and validated on harder real queries before production use.

### 5.4 Hybrid retrieval and reranker results (v1 60-query benchmark)

Separate integration experiments evaluated the full DevLex retrieval pipeline (Dense + SQLite FTS5 BM25 + RRF, with optional Qwen3-Reranker) on the original 60-query v1 benchmark. These results are not directly comparable to the 720-query dense leaderboard above, but illustrate reranker behaviour on the small closed set:

| Embedding adapter | Hybrid R@1 / NDCG@5 | + Reranker R@1 / NDCG@5 | Reranker |
|---|---|---|---|
| Harrier-OSS-v1-0.6B (v1) | 1.0000 / 0.9728 | 1.0000 / 0.9794 | Qwen3-Reranker-0.6B (top-20) |
| Qwen3-Embedding-4B (v1) | 0.9833 / 0.9755 | 1.0000 / 0.9794 | Qwen3-Reranker-0.6B (top-30) |
| Nemotron-3-Embed-8B-BF16 (v1) | 1.0000 / 0.9787 | 1.0000 / 0.9761 | Qwen3-Reranker-8B (top-30) |

On this 60-query benchmark, Qwen3-Reranker-0.6B improved NDCG@5 (Harrier 0.9728→0.9794; Qwen3-4B 0.9755→0.9794), while Qwen3-Reranker-8B did not improve over the hybrid baseline (0.9787→0.9761). These reranker comparisons need to be repeated on the expanded 720-query benchmark before strong conclusions.

## 6. Recommendations

- **Default / balanced production:** `Qwen3-Embedding-4B (v2)` + `Qwen3-Reranker-0.6B` over top-20/30 hybrid candidates. Best quality, 264 MB adapter, Apache-2.0 base.
- **Budget / edge:** `Qwen3-Embedding-0.6B (v2)` first (R@1 0.9889, margin 0.6194), with `Harrier-OSS-v1-0.6B (v2)` an equally valid alternative (higher NDCG@5 0.8537 / Val R@1 0.9900). Both use ~81 MB adapters and ~616M base parameters.
- **Quality 8B tier:** do not promote `Nemotron-3-Embed-8B-BF16 (v2)` without retuning; it currently underperforms smaller models despite higher cost.
- **CPU / legacy fallback:** `multilingual-e5-small (v1)` remains useful for severe memory constraints only.
- **Next evaluation steps:** evaluate dense + hybrid + reranker on the full v2 720 queries for every adapter, add multi-seed runs with confidence intervals, and add a real-query holdout set not generated from templates.

## 7. Limitations and threats to validity

- **Synthetic benchmark:** 660 of 720 v2 benchmark queries are held-out template queries. Although excluded from training, they can share lexical/template patterns with training data, inflating absolute scores; the 60 curated queries are the most realistic subset.
- **Evaluation size:** 720 queries gives 0.14pp granularity for R@1; the original v1 benchmark had 60 queries (1 query = 1.67pp). No confidence intervals or significance tests were computed in the original evaluation tables; differences below ~1pp (e.g., 0.9889 vs 0.9875) should be treated as ties.
- **Single seed and one recipe per model:** run-to-run variance is not measured; v1/v2 hardware and data differ, so wall-clock comparisons are not controlled.
- **Closed concept set:** retrieval is over 86 or 300 curated concepts, not open-web/open-codebase retrieval; absolute scores may not transfer to unseen catalogs or long documents.
- **Cross-generation v1 baselines:** v1 adapters were trained on 86 concepts and evaluated on the 300-concept v2 catalog; this is a distribution-shift lower-bound comparison.
- **Dense-only main leaderboard:** the unified table evaluates `eval_encoder.py` without hybrid BM25/RRF or rerankers; hybrid/reranker results above come from the smaller v1 60-query setup.

## 8. Reproducibility and artifacts

- Results dataset: [https://huggingface.co/datasets/lanshi/devlex-eval-results](https://huggingface.co/datasets/lanshi/devlex-eval-results) (`README.md`, `TECHNICAL_REPORT.md`, `results.json`, `results.csv`, `raw/v1_60/`, `raw/v2_720/`, `assets/`)
- Model collection: [DevLex Fine-tuned Adapters](https://huggingface.co/collections/lanshi/devlex-fine-tuned-adapters-6b2a7f4206b3e853ed4f6fb3) (9 adapters + results dataset)
- Cross-generation evaluation job: Slurm Job 416586, GPU1, 00:08:27, four v1 adapters × base + LoRA
- Evaluation script: `python/devlex_ml/eval_encoder.py` (dense retrieval, top-5); training: `python/devlex_ml/train_encoder.py`
- Raw per-model evaluation JSON and training summaries are in `raw/v2_720/`, `raw/v1_60/` and inside each model repository

## Appendix A: Per-task R@1 (all nine adapters)

| Model | disambiguation | one_to_many | one_to_one | reverse_search | Overall R@1 |
|---|---|---|---|---|---|
| Qwen3-4B v2 | 1.0000 | 0.9833 | 1.0000 | 0.9667 | 0.9917 |
| Qwen3-0.6B v2 | 1.0000 | 0.9917 | 0.9889 | 0.9750 | 0.9889 |
| Harrier 0.6B v2 | 0.9917 | 0.9917 | 0.9917 | 0.9667 | 0.9875 |
| Nemotron-8B v2 | 0.9750 | 0.9500 | 0.9972 | 0.9417 | 0.9764 |
| Qwen3-4B v1 | 0.9500 | 0.9833 | 0.9861 | 0.9500 | 0.9736 |
| Harrier 0.6B v1 | 0.9500 | 0.9417 | 0.9833 | 0.9417 | 0.9639 |
| Nemotron-8B v1 | 0.9167 | 0.9333 | 0.9861 | 0.9583 | 0.9611 |
| Qwen3-0.6B v1 | 0.9000 | 0.9417 | 0.9806 | 0.9583 | 0.9569 |
| e5-small v1 | 0.8833 | 0.9417 | 0.9750 | 0.9333 | 0.9472 |
