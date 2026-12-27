# DevLex v4 实验报告摘要与结果汇总

**日期**：2026-12-27  
**范围**：v3 3,000 概念 / 15,000 AI vague 查询集上的 v4 方法实验；真实人类双标基准 DevLex-Real；v3_ext 词库扩展；ORCP/MMR 检索策略；ONNX INT8/MRL 端侧；强 LLM 与 Coding Agent 盲评工具链。  
**相关文件**：[v4-research-plan.md](v4-research-plan.md) · [technical-report.md](technical-report.md) · [v4-evaluation-implementation-path.md](v4-evaluation-implementation-path.md) · [README.md](../README.md)

---

## Executive Summary（摘要）

1. **默认质量档在 3,000 概念 AI vague 15k 集上仍以 E0 v3 适配器最强**：Nemotron-3-Embed-8B v3 适配器 R@1 `0.7238`（base `0.6331`，+9.07pp），R@5 `0.9311`，NDCG@5 `0.8392`。v4 E1 CAM（R@1 `0.7122`）未能超过 v3 入口，但 **GP-CRA 将几何漂移从约 `0.43` 显著降至 `0.2236`**，同时相比 frozen-base（E2a）提升未见概念 R@1（`0.5721 → 0.6123`）。
2. **Qwen3-Embedding-0.6B 上 CAM/ListKD/GP-CRA 的收益与代价更清晰**：CAM baseline R@1 `0.5339`；GP-CRA 全权重 `.25/.25` 在 15k 集降到 `0.4729`（锚定/拓扑约束过强）；rel-only 恢复至 `0.5255`；**CAM+ListKD（无 MRL）达到最高 R@1 `0.5843`**，且无需教师缓存额外损失。MRL-ListKD 以 1024d R@1 `0.5717` 换取 128/256/512/1024 四档弹性维度；CAM 下 ListKD 相对无 KD 提升 `+2.58pp`（`0.5459 → 0.5717`）。
3. **E3 ORCP 保证 Top-1 零损伤，但多概念与基数判定收益有限**：7 个模型上 `topk / mmr / residual_no_graph / residual` 的 R@1 完全一致；ORCP 在部分模型（如 E0 Nem8B `multi-R@5 0.7819 → 0.7832`、NDCG@5 `0.8042 → 0.8053`；E2b Nem8B `0.7656 → 0.7688`）仅有小幅收益，E4 MRL `0.7950 → 0.7956`。默认 `stop_ratio=0.58` 下 residual 基数 F1 仅 `0.13–0.14`；Qwen sweep 中 `stop_ratio=0.35` 将 cardinality F1 从 `0.1328` 提至 `0.5016`，但 `R@1` 仍不变。延迟上 `topk` p50 约 `0.20ms`，ORCP/MMR 约 `4.1–4.4ms`。
4. **交付 500 条真实查询双标基准 DevLex-Real**：Label Studio 项目 132 完成 500 题 × 2 人 = 1,000 条标注；原始归一化标签一致性低（κ_exact `0.2534`，Jaccard `0.3892`）；映射到 `v3_ext` 后全体 κ_exact `0.5218`、κ_per_concept `0.6524`、Jaccard `0.6813`；有 in-taxonomy 标签查询 `326` 条（n=326 κ_exact `0.3995`，κ_per_concept `0.6515`），双方均有映射标签 `217` 条（κ_exact `0.6297`，Jaccard `0.7680`）。任务类型一致率 `70.0%`，领域一致率 `98.4%`。
5. **v3_ext 词库扩展将映射覆盖率从 27.49% 提升至 45.14%**：保持 v3 基线 3,000 条不变，新增 `data/concepts_v3_ext/` = 3,000 + **28 条高频人类概念** + **43 条别名** = **3,028 条**；in-taxonomy 可评测查询由 `233` 增至 `326`，双标完全一致 `agreed` 由 `103` 增至 `138`。剩余 `174` 条双方均给出词库外概念，`79` 条双方映射不完全一致，`109` 条为单方有映射。
6. **真实 DevLex-Real 评测给出与合成集不同的模型排序**：326 条 in-taxonomy 查询 × 3,028 `v3_ext` 概念上，Nem8B E0 v3 R@1 `0.6779` 最高；Qwen0.6B 上 **GP-CRA R@1 `0.6595`（base `0.6166`，+4.29pp）** 最优，且几何漂移最低 `0.0361`；Qwen0.6B base R@1 `0.6166` 高于 Nem8B base `0.5828`。真实查询上 Seen/Unseen 差距显著（Seen 约 `0.70–0.82`，Unseen 约 `0.37–0.51`）。
7. **端侧 ONNX INT8 可落地**：Qwen0.6B MRL-ListKD 导出 INT8 模型 `598,157,006` 字节（约 571 MiB），自包含；INT8 vs FP32 cosine mean `0.8197` / min `0.7767`，CPU p50 延迟 `25.99ms` vs FP32 `58.29ms`；单文件 SQLite `artifacts/devlex_onnx_qwen06_mrl.sqlite` 约 36 MB，300 概念 dense 基准 INT8 R@1 `0.9806`。
8. **外围交付与边界**：v3 词库完成 v4 清洗与深度修复（23 条合并/截断词条修复、3 条视觉误译修复、220 条波斯/非 CJK 别名移除、261 条无效别名移除、95 条关键词移除、360 条视觉 fallback slang 替换）。强 LLM API baseline 与 Coding Agent 盲评工具已实现（`eval_llm_baseline.py`、`agent_ab_eval.py`），但尚未接入真实外部 API 与真实 Coding Agent 任务执行；实现路径见 `docs/v4-evaluation-implementation-path.md`。

---

## 1. 实验矩阵与完成状态

| 模块 | 内容 | 状态 / 关键产物 |
|---|---|---|
| 词库清洗 | v3 3,000 词库深度修复与关系清理 | 完成；`data/concepts_v3_cleaning_report.json`、`data/concepts_v3_deep_cleaning_report.json` |
| 主实验 E1/E2a/E2b | Nem8B CAM / frozen_base / GP-CRA；Qwen0.6B CAM / GP-CRA | 完成；checkpoints 全部校验（11×4 + 8×8） |
| 消融实验 | GP-CRA anchor/rel/mild；CAM+ListKD / MRL-ListKD / no-KD | 完成；`artifacts/runs/v4_results_summary.json` |
| E3 ORCP | topk/MMR/residual 检索策略 + 参数 sweep | 完成；Job `435341`、`435372` |
| DevLex-Real | 500 题双标、v3_ext 扩展、重映射、一致性 | 完成；`data/eval_v4/devlex_real_annotation_report.json` |
| DevLex-Real Eval | 11 个已有适配器评测（326 题） | 完成；Job `445224`（Nem8B）、`445225`（Qwen0.6B） |
| 端侧量化 | Qwen0.6B MRL-ListKD → ONNX FP32/INT8 + SQLite | 完成；`artifacts/onnx/.../onnx_manifest.json` |
| 强 LLM / Agent | baseline harness、盲评聚合、实现路径调研 | 已实现/已调研，外部 API 与人工盲评尚未执行 |

---

## 2. v3 词库清洗与 v3_ext 扩展

### 2.1 v4 清洗

- 修正翻译/视觉误译：`Widow / Orphan → 孤行/寡行`、`Scale → 比例/尺度`，并修复 `visual.swiss_grid_editorial_layout`、`visual.editorial_fashion_layout`、`visual.editorial_magazine_cover` 等机翻。
- 深度修复：**23 条**合并/截断 Wikipedia 词条规范化与对齐；**3 条**视觉误译修复。
- 别名/关键词清理：移除 **220** 条波斯/非 CJK-Latin 别名、**261** 条无效/重复别名、**95** 条重复/句级关键词；**360** 条视觉 fallback slang 替换为确定性 v4 集合。
- 关系图清理：同域、语义相似度过滤；related_terms 保留 `7,428` 条边，confusable_terms 保留 `4,594` 条边。

### 2.2 DevLex-Real 双标与 v3_ext

- Label Studio 项目 132：`500` 任务、`1,000` 标注（2 位标注者各 500）、`maximum_annotations=2`、`overlap=100%`。
- 新增 `data/concepts_v3_ext/`（profile `v3_ext`）：**3,028** 概念（`ai_agent 501 / software_engineering 524 / frontend_architecture 500 / visual_design 502 / ui_ux 501 / community_slang 500`）；新增 **28** 条高频概念 + **43** 条别名；基础 v3 仍为 3,000 条。
- 高频扩展覆盖示例：`se.http_caching`、`se.cache_control`、`ai.langchain`、`se.browser_cache`、`se.cache_busting`、`se.cache_invalidation`、`se.lru_cache`、`se.git_*`（映射到 `fe.git`）、`ux.wcag_2_0`（映射到 `ux.wcag`）、`fe.use_effect`（映射到 `fe.hooks`）、`ai.token_limit`（映射到 `ai.context_window`）等。

### 2.3 双标一致性

| 统计口径 | n | exact match | Cohen's κ (exact) | per-concept κ | Mean Jaccard |
|---|---:|---:|---:|---:|---:|
| 原始归一化标签 | 500 | 0.2540 | 0.2534 | 0.4333 | 0.3892 |
| 映射后集合（全体，含空集） | 500 | 0.6240 | 0.5218 | 0.6524 | 0.6813 |
| 有 in-taxonomy 标签查询 | 326 | 0.4233 | 0.3995 | 0.6515 | 0.5112 |
| 双方均有映射标签 | 217 | 0.6359 | 0.6297 | 0.7914 | 0.7680 |

- 映射覆盖率：`711 / 1575 = 45.14%`（v3 阶段为 `433 / 1575 = 27.49%`）。
- 合并状态：`agreed 138`、`partial_overlap_needs_adjudication 59`、`disjoint_needs_adjudication 20`、`single_annotator_mapped 109`、`out_of_taxonomy_only 174`。
- 输出文件：`devlex_real_dual_annotations.jsonl`（500）、`devlex_real_eval.jsonl`（326）、`devlex_real_agreed.jsonl`（138）、`devlex_real_disagreements.jsonl`（362）。

---

## 3. 主实验：15,000 AI vague 查询集（3,000 概念）

任务：3,000 concepts / 15,000 queries（5 queries/concept，Qwen4-35B 生成）；指标为 dense top-5 overall。

### 3.1 Nemotron-3-Embed-8B-BF16

| 实验 | 说明 | Base R@1 | FT R@1 | R@5 | NDCG@5 | Seen R@1 | Unseen R@1 | Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | v3 LoRA adapter（已有） | 0.6331 | **0.7238** | **0.9311** | **0.8392** | — | — | — |
| E1 | CAM | 0.6317 | 0.7122 | 0.9251 | 0.8306 | 0.7113 | 0.7123 | 0.4348 |
| E2a | frozen_base | 0.6317 | 0.5845 | 0.8481 | 0.7287 | 0.6960 | 0.5721 | 0.3915 |
| E2b | GP-CRA | 0.6317 | 0.6204 | 0.8781 | 0.7615 | 0.6933 | 0.6123 | **0.2236** |

### 3.2 Qwen3-Embedding-0.6B（消融汇总）

Base R@1 约 `0.3324`（部分前序评测 `0.3321`）。

| 实验 | FT R@1 | R@5 | NDCG@5 | Unseen R@1 | Drift | MRL 128/256/512/1024 |
|---|---:|---:|---:|---:|---:|---|
| CAM baseline | 0.5339 | 0.8060 | 0.6815 | 0.5283 | 0.4183 | — |
| GP-CRA full (.25/.25) | 0.4729 | 0.7745 | 0.6355 | 0.4569 | 0.0362 | — |
| GP-CRA anchor-only | 0.4881 | 0.7767 | 0.6446 | 0.4724 | 0.0462 | — |
| GP-CRA rel-only | 0.5255 | 0.8138 | 0.6817 | 0.5168 | 0.2795 | — |
| GP-CRA mild005 | 0.5151 | 0.8023 | 0.6711 | 0.5047 | 0.1071 | — |
| GP-CRA mild010 | 0.4953 | 0.7927 | 0.6567 | 0.4824 | 0.0684 | — |
| CAM + ListKD (no MRL) | **0.5843** | 0.8421 | 0.7259 | 0.5787 | 0.2671 | — |
| CAM + MRL-ListKD | 0.5717 | 0.8359 | 0.7160 | 0.5657 | 0.2393 | 0.4950 / 0.5249 / 0.5580 / 0.5717 |
| E4 GP-CRA + MRL-ListKD (.20/.20) | 0.5350 | 0.8156 | 0.6875 | 0.5233 | 0.0697 | 0.4482 / 0.4839 / 0.5255 / 0.5350 |
| GP-CRA + ListKD (no MRL) | 0.5463 | 0.8206 | 0.6957 | 0.5381 | 0.0653 | — |
| CAM + MRL (no KD) | 0.5459 | 0.8169 | 0.6930 | 0.5406 | 0.3946 | 0.4706 / 0.5032 / 0.5311 / 0.5459 |

结论：
- Qwen0.6B 上 **CAM+ListKD (no MRL)** 是 15k 集最强 R@1 适配器（`0.5843`）。
- **ListKD 有效**：CAM 下 `0.5459 → 0.5717`（MRL）/+2.58pp；GP-CRA 下 `0.4729 → 0.5350`（MRL-ListKD）/+6.21pp。
- GP-CRA 在 15k 集上以 R@1 换几何保持：极低 drift（`0.0362`）但 R@1 退化；rel-only 是更平衡的消融点。
- MRL 代价可控：CAM+MRL-ListKD 256d R@1 `0.5249` 保持 1024d 的 91.8%，128d 为 `0.4950`。

---

## 4. E3：ORCP / MMR 检索策略与参数 sweep

基准：720-query（300 概念）v2/v3 验证集；7 个适配器上比较 `topk / mmr / residual_no_graph / residual`，并做 Qwen sweep。

- **Top-1 零损伤**：所有 7 个模型、所有策略的 R@1 完全一致（E0 Nem8B `0.9472`；Qwen sweep topk `0.9347`）。
- **多概念小幅收益**：
  - E0 Nem8B：topk `multi-R@5 0.7819 / NDCG5 0.8042` → residual `0.7832 / 0.8053`；MMR `0.7824 / 0.8045`。
  - E2b Nem8B GP-CRA：`0.7656 / 0.7926` → residual `0.7688 / 0.7943`。
  - E4 Qwen MRL-ListKD：topk `multi-R@5 0.7950 / NDCG5 0.8107` → residual `0.7956 / 0.8105`（MMR `0.7955 / 0.8105`）。
  - E2b Qwen GP-CRA：topk `0.7778 / 0.8033` → residual `0.7722 / 0.8005`（略有下降）。
- **基数判定**：默认 `stop_ratio=0.58` 下 residual cardinality F1 在 7 个模型中约 `0.06–0.18`（E0 Nem8B `0.1328`，E3 Qwen sweep `0.1328`）；Qwen sweep 中 `residual_stop0.35_alpha0.55_beta0.6` 将 F1 提升至 `0.5016`（topk/MMR `0.5000`），代价是 `multi-R@5` 从 topk `0.7950` 降至 `0.7948`。
- **延迟**：topk p50 `~0.20ms / p95 0.21ms`；ORCP/MMR p50 `4.1–4.4ms`（纯 CPU Python 选择；实际端到端主要受编码/reranker 支配）。
- 产物：`artifacts/runs/devlex-v4-e3-orcp-eval/summary.json`、`artifacts/runs/devlex-v4-e3-sweep-qwen/summary.json`。

---

## 5. DevLex-Real 真实查询评测

设置：`326` 条 in-taxonomy 查询 × `3,028` 概念 `v3_ext`；`topk`；Seen 以 `data/concepts`（300 verified）为 seen 集合，其余为 unseen。

| 适配器 | Base R@1 | FT R@1 | FT R@5 | FT NDCG@5 | Seen R@1 | Unseen R@1 | Drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 Nem8B v3 | 0.5828 | **0.6779** | 0.8405 | 0.7066 | 0.7838 | 0.5122 | 0.4196 |
| E1 Nem8B CAM | 0.5828 | 0.6687 | 0.8344 | 0.6999 | 0.7770 | 0.4878 | 0.4361 |
| E2a Nem8B frozen_base | 0.5828 | 0.6012 | 0.7975 | 0.6437 | 0.7230 | 0.4146 | 0.3923 |
| E2b Nem8B GP-CRA | 0.5828 | 0.5920 | 0.8221 | 0.6594 | 0.7365 | 0.3740 | 0.2237 |
| E1 Qwen0.6 CAM | 0.6166 | 0.5982 | 0.8160 | 0.6477 | 0.7432 | 0.3984 | 0.4192 |
| E2b Qwen0.6 GP-CRA | 0.6166 | **0.6595** | 0.8190 | 0.6723 | 0.8176 | 0.4309 | **0.0361** |
| E4 Qwen0.6 MRL-ListKD | 0.6166 | 0.6350 | 0.8344 | 0.6789 | 0.7297 | 0.4797 | 0.0694 |
| Qwen0.6 CAM+ListKD (no MRL) | 0.6166 | 0.6258 | 0.8405 | 0.6801 | 0.7432 | 0.4390 | 0.2667 |
| Qwen0.6 CAM+MRL-ListKD | 0.6166 | 0.6227 | 0.8344 | 0.6772 | 0.7365 | 0.4472 | 0.2391 |
| Qwen0.6 CAM+MRL (no KD) | 0.6166 | 0.6411 | 0.8098 | 0.6625 | 0.7703 | 0.4472 | 0.3950 |
| Qwen0.6 GP-CRA+ListKD (no MRL) | 0.6166 | 0.6166 | 0.8405 | 0.6794 | 0.7095 | 0.4715 | 0.0650 |

关键发现：
- 真实查询上 **Nem8B E0 v3 仍最佳（R@1 0.6779）**，而 E1 CAM 略低（`0.6687`）；与 15k AI vague 集排序相比，CAM 在真实集上并未超过 v3。 
- Qwen0.6B 上 **E2b GP-CRA 最佳（`0.6595`）**，比 base（`0.6166`）+4.29pp，且 drift 仅 `0.0361`；与 15k 合成集上 GP-CRA 退化的现象相反，提示真实跨语域查询与合成模板查询存在分布差异。
- 真实查询 Seen/Unseen 落差很大（Seen R@1 ≈ `0.70–0.82`，Unseen ≈ `0.37–0.51`），真实查询大量指向未见概念。
- Qwen MRL：128d `0.5920` / 256d `0.6288` / 512d `0.6043` / 1024d `0.6350`；256d 几乎保住 1024d 的 99.0% R@1，适合端侧。
- 任务级 R@1（E0 Nem8B v3）：`one_to_one 0.701`、`one_to_many 0.672`、`reverse_search 0.614`、`disputed 0.674`、`disambiguation 1.000`（仅 2 条）。
- 产物：`artifacts/runs/devlex-v4-devlex-real-eval/summary.json` 以及两目录下 11 个 `evaluation/*_devlex_real.json/.md`。

---

## 6. 端侧 ONNX INT8 / MRL / SQLite

来源：`artifacts/onnx/qwen3_emb_0.6b_mrl_listkd_int8/onnx_manifest.json`、`artifacts/devlex_onnx_qwen06_mrl.sqlite`。

- 导出模型：`model_int8.onnx`（598,157,006 字节，约 571 MiB，自包含）与 `model_fp32.onnx` + 外部权重；支持 `prefix_dims=128/256/512/1024`、`max_length=192`。
- INT8 数值校验：min cosine `0.776745`、mean cosine `0.819674`（相对 FP32）。
- CPU 编码延迟：INT8 p50 `25.986ms` / p95 `26.344ms`，FP32 p50 `58.29ms` / p95 `58.494ms`（batch 3 测量，约 2.24× 加速）。
- SQLite 索引：`artifacts/devlex_onnx_qwen06_mrl.sqlite` 约 36 MB，3,000 概念、存储 128/256/512/1024 四档 INT8 表；本地 300 概念 dense 基准 R@1 `0.9806`。

---

## 7. 强 LLM Baseline、Coding Agent 与盲评状态

- **强 LLM API baseline**：`python/devlex_ml/eval_llm_baseline.py` 已实现 Zero/Few-shot/RAG 模板、OpenAI-compatible HTTP 客户端、受控词表映射、Recall / in-taxonomy / OOS hallucination / consistency / P50/P95 / 千次成本统计；尚无外部 API Key/Endpoint，因此未产生实际 API 结果。
- **Coding Agent 盲评**：`python/devlex_ml/agent_ab_eval.py` 已实现盲评 JSONL 聚合、任务类型胜率、配对 Bootstrap CI、术语一致率差、交互轮次下降统计；尚无真实 Coding Agent A/B 运行数据与人类盲评。
- **对外调研路径**：`docs/v4-evaluation-implementation-path.md` 已整理 Inspect AI / Promptfoo / lm-evaluation-harness、SWE-bench Verified/Multimodal、SWE-smith、Terminal-Bench、Design2Code、Arena-Hard-Auto、Chatbot Arena 与 MT-Bench 的具体落地路径。
- **后续阻塞项**：真实强 LLM API 凭证/代理、Coding Agent 沙箱镜像与任务集、第三轮人工仲裁（当前 `79` 条冲突 + `174` 条 out-of-taxonomy）。

---

## 8. 结论与下一步

### 已确认结论

1. v3 3,000 概念 / 15,000 AI vague 评测下，v4 方法未能在 Nem8B R@1 上超越 v3 入口（`0.7238`）；但 **GP-CRA 的几何保持价值得到一致证据**（drift 显著下降，未见概念相比 frozen-base 提升），且 Qwen0.6B 上 CAM/ListKD/GP-CRA/ MRL 各组件行为已完整分离。
2. 真实 DevLex-Real 评测与合成集排序不一致，说明**必须保留真实人类查询基准**；当前 326 条 in-taxonomy 查询已可用于后续模型对比，但需扩充尾部词库/仲裁才能覆盖剩余 174 条。
3. 检索层 ORCP 的 Top-1 安全性已验证；当前主要收益集中在多概念 NDCG/multi-R@5 的边际提升；基数判定必须将 `stop_ratio` 从 0.58 调到约 0.35 才可用，但这会牺牲少量 NDCG/延迟。
4. ONNX INT8 + MRL SQLite 已可端侧部署，256d/INT8 是有价值的轻量配置。

### 下一步建议

1. 对 DevLex-Real 的 `79` 条冲突做第三轮仲裁；对 `174` 条 out-of-taxonomy 查询按频率 >=2 做第二轮词库扩展（或在平台提供可搜索概念选择器重标）。
2. 为 DevLex-Real 增加 ORCP / MMR / 重排序器端到端对比（目前 eval_encoder 结果仅为 dense topk）。
3. 接入外部强 LLM API，完成 Zero/Few-shot/RAG baseline；并行构建 Coding Agent A/B 沙箱任务与 Label Studio 盲评项目。
4. 若用于论文主表：优先报告 DevLex-Real + 15k 双基准，明确 v3_max/E0 与 Qwen0.6B 最佳配置的差异，避免仅凭合成集宣称 v4 全面优于 v3。

---

## 9. 复现与验证

```bash
# v4 词库扩展与重映射
PYTHONPATH=python .venv/bin/python -m devlex_ml.build_v3_ext_catalog
PYTHONPATH=python .venv/bin/python -m devlex_ml.import_devlex_real_annotations

# Rust catalog 校验
./target/debug/devlex validate --data-dir data/concepts_v3_ext
./target/debug/devlex validate --data-dir data/concepts_v3
./target/debug/devlex validate --data-dir data/concepts

# Python 测试
PYTHONPATH=python .venv/bin/python -m unittest discover -s tests -v
```

**验证结果（2026-12-27）**
- Python 测试：`Ran 27 tests, OK`
- Rust CLI：`concepts_v3_ext` 3,028 concepts / `concepts_v3` 3,000 concepts / `concepts` 300 concepts，全部 `OK`
- DevLex-Real 评测 Jobs：`445224` COMPLETED（Nem8B，08:49）、`445225` COMPLETED（Qwen0.6B，06:17）
- E3 Jobs：`435341` COMPLETED（00:09:50）、`435372` COMPLETED（00:01:45）
- 训练/消融 Jobs：`434284–434289`、`434579`、`435389–435392`、`435776–435779` 全部 COMPLETED；checkpoints 校验通过
