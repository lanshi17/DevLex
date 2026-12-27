# DevLex v5 研究计划：真实查询闭环、强 LLM/Agent 实证与可部署检索

**日期**：2026-12-27
**定位**：在 v4 方法探索与 DevLex-Real 基准基础上，收敛到可验证的研究结论与可交付的端侧检索系统。
**前置材料**：[v4-experiment-report.md](v4-experiment-report.md) · [v4-research-plan.md](v4-research-plan.md) · [v4-evaluation-implementation-path.md](v4-evaluation-implementation-path.md)

---

## 1. v4 证据复盘与 v5 核心主张

### 1.1 v4 已经观察到的事实

| 方向 | v4 证据 | v5 不能忽略的限制 |
|---|---|---|
| 主模型（15k AI vague） | Nem8B v3 E0 R@1 `0.7238` 仍是最高；GP-CRA drift 降至 `0.2236`，但 R@1 `0.6204`；Qwen0.6B CAM+ListKD（无 MRL）R@1 `0.5843` 为该模型族最高 | v4 方法没有在 15k 集上超过 Nem8B E0；GP-CRA 全权重在 Qwen 上明显退化 |
| 真实查询 DevLex-Real | 326 条 in-taxonomy 查询：Nem8B E0 `0.6779` 最高；Qwen0.6B GP-CRA `0.6595` 最高（base `0.6166`） | 只有 500 题中 326 条映射成功；79 条双方冲突、109 条单方映射、174 条词库外；κ exact 仅 `0.3995`（in-taxonomy） |
| ORCP/多概念检索 | Top-1 零损伤；多概念/NDCG 小幅提升；`stop_ratio=0.35` 才把 cardinality F1 拉到 `0.5016` | 仅在 720-query 合成集（300 概念）验证；未在 DevLex-Real 上做端到端 reranker + ORCP 评测 |
| 端侧 | ONNX INT8 ~571 MiB；CPU p50 `25.99ms` vs FP32 `58.29ms`；SQLite ~36 MB | 仅测 300 概念 dense；未测 3,028 概念完整链路、内存与端到端延迟 |
| 强 LLM / Coding Agent | 工具与实现路径已就绪 | **尚无真实 API baseline，尚无真实 Coding Agent 任务 A/B 盲评数据**；当前不能声称“DevLex 比强 LLM/裸 Agent 更好” |

### 1.2 v5 核心主张（待验证）

- **C1（强 LLM 对照价值）**：在真实开发者查询上，受控 DevLex 检索（MCP/结构化概念）相较直接调用强通用 LLM（Zero/Few-shot/RAG）在术语准确率、in-taxonomy 合规率、OOS 幻觉控制、一致性与成本/延迟上具有可量化优势或明确边界。
- **C2（Coding Agent 下游价值）**：在真实可执行 Coding Agent 任务上，带 DevLex MCP 术语锚定的 A 组相较裸 Agent B 组，在任务通过率、盲评胜率、术语一致率或交互轮次/成本上可测出稳定收益。
- **C3（模型与检索可部署收益）**：将 v4 的 GP-CRA/ListKD/ORCP 与真实基准结合后，v5 配置能在 DevLex-Real 上超过 v4 最佳配置，同时在 15k AI vague 上不出现超出预设阈值的回退，并能在端侧 ONNX/SQLite 上保持可用延迟。

## 2. 评审式风险审计（先解决最可能推翻结论的问题）

### P0 — 阻断级

1. **“v4 改进有效”的主结论目前不成立**：15k 集上 Nem8B v4 未超过 E0，Qwen0.6B 的 CAM+ListKD 是最佳但和 GP-CRA 的真实集排序相反。
   - 处理：v5 预先规定双主指标（DevLex-Real R@1 与 15k R@1 的 paired bootstrap CI），不允许只在有利基准上报；对 Nem8B/Qwen 分别报告，不混写“v4 全面优于 v3”。
2. **DevLex-Real 标签噪声与选择偏差**：326 条来自 500 条，映射使用人工扩展的 v3_ext 规则；79 条冲突用并集合并，可能高估/污染指标。
   - 处理：冻结 v5 benchmark 三档：`agreed_only`（138 条，干净核心）、`both_mapped`（217 条，含 79 冲突）、`all`（326 条，敏感性上界）；冲突与单词库外分别进入仲裁/词库缺口队列。所有 v5 主表同时报告 core 与 all，并报告 OOS 保留集（174 条）。
3. **C1/C2 当前没有任何直接实验证据**：v4 只做了工具和调研；没有真实 API 调用、没有真实 Coding Agent 任务运行、没有盲评数据。
   - 处理：v5 Phase 1 必须先完成强 LLM 实际 API baseline；Phase 2 完成 Coding Agent A/B 盲评。未完成前不写“why not ask strong LLM”的结论。
4. **ORCP 评估存在基准过小与参数失配**：720 条 / 300 概念、`stop_ratio=0.58` 基数 F1 仅 0.13；真实基准上未验证。
   - 处理：在 DevLex-Real（326 条 × 3,028 概念）上跑端到端 topk / MMR / ORCP（`stop 0.58` vs `0.35`）/ reranker 组合；预注册主指标为 `multi-R@5 / recall of multi-gold`，同时报告 R@1 不下降约束与 p50/p95 延迟。

### P1 — 重要级

5. **v5 模型消融的公平调参风险**：v4 GP-CRA 锚定/拓扑权重只试了少数点；若 v5 用不同训练/调参预算比较，无法归因。
   - 处理：固定同一训练数据（`data/training_v3`）、同一步数/种子，只改变 loss 权重/组合；至少 2 个随机种子或 paired bootstrap 报告，不在 DevLex-Real 上调参（只作为测试集）。
6. **端侧指标只测 dense 300 概念**：需要验证 3,028 概念、INT8 MRL、SQLite FTS5+RRF 与 reranker 的 CPU/内存/延迟。
   - 处理：v5 Packaging 增加 3,028 概念端到端 benchmark，区分编码、检索、rerank 三段延迟，记录 RSS 与吞吐。

### P2 — 次要级

7. **人工盲评一致性**：若盲评只有 1 位评审或没有 κ，不足以支持“审美/可用性更优”的结论；采用 2 位盲评 + 20% 重叠 + κ 门槛。
8. **外部 API 成本/限流与可复现性**：固定模型版本、prompt 版本、temperature=0、缓存 hash、token 计数与价格表；报告 3 次重复一致性。

## 3. v5 实验矩阵与判读规则

### Phase 0：冻结 DevLex-Real-v5 基准（本地已开始）

- 产出 `data/eval_v5/`：
  - `devlex_real_v5_eval_agreed_only.jsonl`（138，主干净核心）
  - `devlex_real_v5_eval_both_mapped.jsonl`（217，敏感性）
  - `devlex_real_v5_eval_all.jsonl`（326，上界）
  - `devlex_real_v5_adjudication_queue.jsonl`（188 = 79 冲突 + 109 单方映射）
  - `devlex_real_v5_catalog_gap_queue.jsonl`（174 条 OOS 查询）
  - `devlex_real_v5_manifest.json`
- 本地 Label Studio 仲裁任务已生成（尚未上传）：
  - `data/eval_v5/labelstudio_adjudication_tasks.json`（188 条导入任务）
  - `data/eval_v5/labelstudio_adjudication_config.xml`（仲裁标注界面）
  - `data/eval_v5/labelstudio_adjudication_project.json`（项目创建元数据）
- 强 LLM baseline 协议已通过本地 mock server 端到端测试（三分支 × repeats × 成本/延迟/OOS 校验），并在 v5 三个 split（138/217/326）上跑通 4,086 次 mock HTTP 请求；同时修复了 canonical-term 被 alias 覆盖的 lookup 优先级缺陷（例如 `Git` 应映射到 `fe.git` 而非 `ai.gitops`）。
- 后续：将 188 条队列上传 Label Studio 做第三轮仲裁；把 174 条 OOS 按频率/概念归并为 v4 词库候选（不使用 DevLex-Real 结果调模型，只做 benchmark 修订）。
- **判读**：若仲裁后 agreed-only 提升到 ≥217 条且 κ 仍 ≥0.6，则 v5 主表用扩展 core；否则保持 138 为 clean core，326 仅作敏感性。

### Phase 1：强 LLM 实际 API baseline（C1）

- 模型：至少 4 个不同家族的真实 API（建议 OpenAI、Anthropic、Google、DeepSeek/Qwen；以实际可用凭证为准），固定模型名/版本与日期；开源本地模型另列。
- 条件（同 query、同候选词表、同判定脚本）：
  1. Zero-shot 直接答
  2. Few-shot（k=5，固定示例，跨模型一致）
  3. RAG：BM25/dense 从 v3_ext 取 top-5 注入
  4. DevLex MCP 结构化 `resolve_term` 输出
- 数据：DevLex-Real `all` 326（主）+ `agreed_only` 138（干净）+ 15k 分层抽样 300（分布外检查）；DevLex MCP/检索结果不泄漏 query 标签。
- 指标：R@1 / R@5（可映射）、in-taxonomy compliance、OOS hallucination rate、JSON schema 合规率、3 次重复 consistency、p50/p95 延迟、每千次调用成本（含缓存/重试）。
- **判读规则**：
  - 若 DevLex MCP 的 in-taxonomy/R@1 显著高于所有强 LLM 条件（paired bootstrap 95% CI 不含 0）且成本可控 → 支持 C1；
  - 若强 LLM+候选列表 RAG 已经追平/超过 → C1 收窄为“端侧/低延迟/受控合规优势”，删除“精度更高”表述；
  - 若结果依赖少数模型 → 不宣称跨模型族普适优势。

### Phase 2：Coding Agent 真实任务与盲评（C2）

- 任务来源（统一 schema + 许可证/commit 锁定）：
  - SWE-bench Multimodal / Verified 子集（真实 GitHub issue + 测试补丁）
  - Design2Code 截图→HTML/CSS 视觉任务
  - 30–50 条自建中文 Vibe Coding/前端真实需求（脱敏 + 授权检查）
- 目标 60–100 个可执行任务（优先 60 条人类盲评样本）。
- A/B 设计：
  - A：裸 Coding Agent（仅原始需求）
  - B：同一 Agent + DevLex MCP `resolve_term` 注入（保留原始需求，附受控概念/消歧约束）
  - 同模型/工具/超时/沙箱镜像；随机 A/B 顺序、双盲展示；记录完整轨迹、轮数、token 与时间。
- 指标：测试通过率 `FAIL_TO_PASS/PASS_TO_PASS`、回归率、盲评 A/B 胜率（含 tie）、术语一致率、平均交互轮数、延迟/成本；2 位盲评 + 20% 重叠 + Cohen's κ；另跑 3 个不同模型家族 LLM Judge 做自动盲评并报告 Judge–Human κ。
- **判读**：A/B 盲评胜率 paired bootstrap 95% CI 下限 >0 且测试通过率不降 → 支持 C2；若只改善术语一致率不改善任务结果 → 结论限定为“可解释锚定/交互效率”，不宣称任务质量提升。

### Phase 3：v5 模型与检索组合（C3）

在 DevLex-Real 冻结后运行，禁止用 DevLex-Real 调参：

**Qwen3-Embedding-0.6B（优先，成本低）**

| 配置 | 训练目标 | 目的 |
|---|---|---|
| Q0 | CAM + ListKD（no MRL，v4 最佳） | v5 基线 |
| Q1 | CAM + ListKD + GP-CRA rel-only（低权重） | 保真实几何/提升 DevLex-Real，看 15k 回退 |
| Q2 | CAM + ListKD + GP-CRA mild005 | 折中权重 |
| Q3 | GP-CRA rel-only + MRL-ListKD（1024/256） | 端侧弹性配置 |
| Q4 | Q0 + 2 seeds | 方差估计（至少 Q0/Q1） |

**Nem8B（作为上限基线，非必须重训）**

- 保留 E0 v3 为质量基线；仅当 Qwen 结论需要 8B 对照时，再跑 GP-CRA rel-only/低权重 1–2 个配置。

**统一评测协议**
- 每个配置同时评：15k AI vague（固定 3000 概念，按 v4 协议）+ DevLex-Real `all`/`agreed_only`（v3_ext 3,028 概念）+ seen/unseen + geometry drift。
- 选型规则：DevLex-Real `agreed_only` R@1 提升（paired bootstrap CI 下限 >0）且 15k R@1 下降不超过 1.0pp，或两者同时提升；否则不替换默认模型。
- 产物：`artifacts/runs/devlex-v5-*`；写回 v5 报告，不覆盖 v4 artifacts。

### Phase 4：检索与端侧打包（C3 工程部分）

- 在 DevLex-Real 上评 topk / MMR / ORCP（stop 0.35 vs 0.58）/ reranker top-20；记录质量-延迟 Pareto。
- ONNX INT8 + SQLite 3,028 概念端到端 benchmark：分编码/检索/rerank 延迟、RSS、p50/p95；确认 MCP `resolve_term` 输出字段（`intent_cardinality`、`disambiguation_warnings`、`residual_sim`）。
- 产物：`docs/v5-experiment-report.md`、v5 模型卡/配置、SQLite/ONNX manifest。

## 4. 里程碑与外部依赖

| 里程碑 | 交付物 | 依赖 |
|---|---|---|
| M0（本轮已启动） | `data/eval_v5/` 基准分档与两个待处理队列、本计划文档 | 无 |
| M1 | 第三轮仲裁结果 + v5 frozen benchmark manifest | 标注平台人工仲裁（188 条） |
| M2 | 强 LLM API baseline 真实结果（C1） | 至少 4 家族 API Key/Endpoint |
| M3 | Coding Agent 真实任务集 + A/B 盲评（C2） | 沙箱、任务集、外部 Agent/API、盲评人力 |
| M4 | Qwen0.6B v5 训练/消融与双基准选型（C3） | `furong` 显式确认后提交 Slurm |
| M5 | 端到端检索/ONNX 3,028 概念评测与最终报告 | M2–M4 |

## 5. 当前阻塞与下一步

1. **需要人工决策**：是否上传 `devlex_real_v5_adjudication_queue.jsonl`（188 条）到 `lab-frp:8080` 做第三轮仲裁；是否扩充 174 条 OOS 对应词库。
2. **需要凭证**：强 LLM API baseline 至少 2–4 个模型家族的实际 endpoint/API key（不写入仓库，走环境变量或外部注入）。
3. **需要确认**：是否允许在 `furong` 提交 Phase 3 Qwen0.6B v5 训练/消融作业（遵守 `peft-cluster-finetuning`：提交前需显式确认资源与 job 列表）。
4. **可立即本地继续（无外部依赖）**：为 `devlex_real_v5_adjudication_queue` 生成 Label Studio 任务 JSON 与说明；为强 LLM baseline 增加多 provider 适配层并用本地 mock server 做协议测试；为 Phase 4 在本地用现有 ONNX 模型构建 3,028 概念 v3_ext 索引并测端到端延迟。

---

## 6. 停止条件与禁止事项

- 没有 DevLex-Real `agreed_only` 与 15k 双重结果时，不宣称 v5 模型“全面优于 v4/v3”。
- 没有真实 API 输出前，不以模拟/估算数字代替强 LLM baseline。
- 没有盲评数据与 κ 时，不宣称“人评价更高/审美更好”。
- 不在 DevLex-Real 上选择超参数；DevLex-Real 从 v5 起冻结为测试基准，调参只看训练/验证协议。
- 不把 174 条 OOS 查询强行塞入 taxonomy-constrained recall 主表；OOS 单独作为合规/覆盖评估。
