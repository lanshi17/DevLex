# DevLex v4：强 LLM Baseline、Coding Agent 真实任务与盲评实现路径

**日期**：2026-12-27  
**范围**：方向 2（DevLex-Real / 去偏评测）与方向 4（强 LLM 对照、Coding Agent 下游实证）  
**依据**：公开文档与论文调研（见文末来源），结合现有 DevLex 代码与 `lab-frp:8080` Label Studio 平台。

---

## 1. 强 LLM 实际 API Baseline

### 1.1 推荐基座

**首选：Inspect AI（UK AISI）** — 适合统一跑多 provider、MCP 工具、沙箱与 agent 任务。

- 官方文档：<https://inspect.aisi.org.uk/>
- Provider 列表：<https://inspect.aisi.org.uk/providers.html>
- Agent 支持：<https://inspect.aisi.org.uk/agents.html>
- 内置能力：
  - OpenAI、Anthropic、Google/Gemini（含 Vertex）、OpenRouter、LiteLLM、OpenAI-compatible API
  - Eval 缓存（`Caching`）、并发（`Concurrency`）、重试/fallback、结构化输出、batch 模式
  - MCP tools、Docker/K8s/Modal sandbox、内置 ReAct Agent/Deep Agent，及通过 Inspect SWE 调用 Claude Code / Codex CLI
  - 日志、标准 scorer、model-graded scorer、数据帧分析

**备选/互补**：

- **Promptfoo** — 声明式 YAML 配置，CLI/库/CI 集成，支持 OpenAI/Anthropic/Azure/Google/自定义 LLM API、缓存与并发；适合做 Prompt × Model 矩阵对比。  
  <https://www.promptfoo.dev/docs/intro/> · <https://github.com/promptfoo/promptfoo>
- **lm-evaluation-harness** — 若需与公开标准基准对齐（MMLU 等）或复用其 OpenAI-compatible API 后端与 SQLite response cache（`--use_cache`、`--log_samples`）。  
  <https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md>

### 1.2 具体落地方案（DevLex）

现有 `python/devlex_ml/eval_llm_baseline.py` 已具备 Zero-shot / Few-shot / RAG Prompt 构造、JSON 解析、受控词表映射、Recall、in-taxonomy/OOS 幻觉率、consistency、P50/P95 延迟与成本统计；下一步按如下路径扩展：

1. 新增 `python/devlex_ml/llm_baseline/` 模块：
   - `providers.py`：统一 `Inspect AI model string` 或原生 HTTP 适配（OpenAI-compatible / Anthropic Messages / Gemini），从环境变量读取 key，统一返回 `{text, usage, latency, model_version}`。
   - `cache.py`：按 `sha256(model + params + prompt)` 落盘 JSONL 缓存，支持断点重跑。
   - `prompts.py`：Zero-shot / Few-shot / RAG 模板；强制 JSON 输出；RAG 候选来自 `DevLexRetriever` 或 `FTS5`。
   - `scorers.py`：复用 `_score_predictions` / `bootstrap_ci`，增加：
     - `top_k` 命中率
     - in-taxonomy compliance / OOS rate / hallucination query rate
     - 3 次重复一致性（consistency）
     - 延迟 P50/P95、tokens、千次调用成本
2. 两个运行入口：
   - **推荐路径（Inspect）**：编写 `devlex_llm_eval.py`（`@task` + JSONL dataset + custom scorer），命令行：
     ```bash
     inspect eval devlex_llm_eval.py \
       --model openai/gpt-5.2 \
       --model anthropic/claude-sonnet-4-5 \
       --model google/gemini-3-pro \
       --log-dir artifacts/evals/llm_baseline
     ```
   - **轻量路径（现有脚本）**：配置 `DEVLEX_LLM_BASE_URL` / `DEVLEX_LLM_API_KEY` / `DEVLEX_LLM_MODEL` 运行已有 OpenAI-compatible 客户端；增加 `--concurrency`、`--cache-dir`、`--repeats 3`。
3. 评测集合顺序：
   - `data/eval_v4/devlex_real_seed.jsonl`（当前 343 条真实 Stack Overflow 查询，双标完成后替换为最终 DevLex-Real）
   - `data/eval_v3/ai_vague_queries_15000.jsonl`（主规模评测）
   - `data/external/ai_vague_queries_300_qwen3_4b.jsonl`（跨模型族对照，1000/1500 单族偏差校验）
4. 统计与报告：
   - 固定模型版本、temperature=0、seed、prompt 版本；每个查询 `repeats=3` 报告 consistency。
   - 报告机器可读 JSON + Markdown 表：Model / Zero-shot / Few-shot / RAG / DevLex MCP / OOS / Latency / Cost/1k。

---

## 2. Coding Agent 真实任务生成

### 2.1 可复用公开基准与任务来源

| 来源 | 规模/特点 | 用途与入口 |
|---|---|---|
| **SWE-bench Verified** | 500 个人类审核的真实 GitHub issue 任务；每题含问题描述、仓库版本、测试补丁与 `FAIL_TO_PASS/PASS_TO_PASS` | 真实 Coding Agent 主评测集；<https://www.swebench.com/verified.html> · <https://github.com/SWE-bench/SWE-bench>；官方 bash-only 配置：<https://github.com/SWE-agent/mini-swe-agent/blob/main/src/minisweagent/config/extra/swebench.yaml> |
| **SWE-bench Multimodal** | 517 个含截图/设计稿/wireframe/图表的 issue（v2 保留 480 个可复现任务）；覆盖 JavaScript 视觉软件领域 | 最适合 DevLex Vibe Coding/前端视觉任务；<https://www.swebench.com/multimodal.html> · HuggingFace `SWE-bench/SWE-bench_Multimodal` |
| **SWE-smith** | 可在任意 GitHub 仓库批量生成 100–1000 个合成 bug 任务；已开源 128 仓库 5 万+ 任务 | 扩充真实/合成训练与压力测试集；<https://swesmith.com/> · <https://github.com/SWE-bench/SWE-smith> |
| **Terminal-Bench** | 终端/容器内真实工程任务，适合评估 CLI/环境操作能力 | 终端型 Coding Agent 对照；<https://github.com/harbor-framework/terminal-bench> · <https://tbench.ai> |
| **Design2Code** | 484 个真实网页截图→HTML/CSS 任务，自动指标 + 人工评估 | 前端 UI/审美复刻任务与视觉评分；<https://arxiv.org/abs/2403.03163> · <https://github.com/SALT-NLP/Design2Code> |

### 2.2 DevLex 真实任务生成路径

1. **统一任务 schema**（建议落到 `data/eval_v4/coding_agent_tasks.jsonl`）：
   ```json
   {
     "task_id": "swe-multimodal-<id>",
     "source": "swebench_multimodal|swebench_verified|swebench_smith|design2code|custom",
     "repo": "owner/repo",
     "base_commit": "<sha>",
     "query": "<problem statement>",
     "domain": "frontend_architecture|visual_design|software_engineering|ui_ux|ai_agent",
     "task_type": "one_to_one|one_to_many|disambiguation|reverse_search",
     "visual_assets": ["data/eval_v4/assets/<id>/before.png"],
     "setup_cmd": "...",
     "test_patch": "...",
     "FAIL_TO_PASS": ["..."],
     "PASS_TO_PASS": ["..."],
     "expected_concepts": ["visual.visual_hierarchy", "visual.whitespace"],
     "license": "..."
   }
   ```
2. **采集脚本**：
   - `python/devlex_ml/fetch_coding_tasks.py`：通过 HuggingFace Datasets/GitHub API 拉取 SWE-bench Verified/Multimodal/SWE-smith；按许可证与仓库过滤；记录 SHA256 与数据版本。
   - `python/devlex_ml/convert_swe_tasks.py`：转换为统一 schema，抽取 issue 文本、仓库、commit、测试补丁；写入 `data/eval_v4/coding_agent_tasks.jsonl`。
   - `python/devlex_ml/build_visual_assets.py`：对前端/UI 任务用 Playwright 在沙箱内截取 before/after 页面并保存。
3. **目标规模（贴合论文计划）**：
   - 100–200 个自动化可执行任务：优先 SWE-bench Multimodal + Verified 子集
   - 60–100 个真实 DevLex 下游任务：50% 前端视觉（截图/wireframe→代码）、30% 架构/后端 issue、20% 中文 Vibe Coding 真实需求（来源脱敏 + 授权检查）
   - 额外 100–500 个 SWE-smith 合成任务用于细粒度消融/压力测试
4. **Agent 运行**：
   - 通过 **Inspect AI + Inspect SWE** 或 **mini-SWE-agent + SWE-bench harness** 在隔离 Docker 沙箱执行；记录完整轨迹、工具调用、tokens、时间。
   - A/B 两组：
     - A：裸 Prompt（仅给 issue/需求）
     - B：DevLex MCP 术语锚定 Prompt + `resolve_term` 输出注入（保留原始需求，附受控概念与消歧约束）
   - 自动化指标：
     - `FAIL_TO_PASS` 通过率 / `PASS_TO_PASS` 回归通过率（pass@1）
     - 任务完成率、回归率、平均交互轮数、工具调用数、token/成本、P50/P95 延迟
     - 前端视觉任务：Playwright 截图 + Design2Code 类指标 + 术语一致率检查

---

## 3. 盲评（Blind Evaluation）实现路径

### 3.1 方法论依据

- **Chatbot Arena**：人工成对盲评 + 随机位置 + Elo/Bradley-Terry 排名；已被验证与专家评估一致。  
  <https://arxiv.org/abs/2403.04132>
- **MT-Bench / LLM-as-a-Judge**：强 LLM 评审可与人类偏好达到 >80% 一致；需处理位置偏差、冗长偏差、自增强偏差。  
  <https://arxiv.org/abs/2306.05685>
- **Arena-Hard-Auto**：自动化 LLM benchmark 与 LLM judge 流程，适合规模化自动盲评。  
  <https://github.com/Arena-OSS/arena-hard-auto>
- **Inspect AI Agents**：支持 ReAct/Deep Agent、SWE agents、MCP tools、sandbox、human agent、intervention，适合统一自动评分与人类盲评编排。  
  <https://inspect.aisi.org.uk/agents.html>

### 3.2 人工盲评路径（结合 lab-frp Label Studio）

1. 在 `lab-frp` 的 Label Studio（`http://127.0.0.1:8080`）新建项目 `DevLex Coding Agent 盲评 A/B v1（N 条）`：
   - 任务字段：`task_id`, `query`, `artifact_a`, `artifact_b`, `domain`, `trajectory_link`；A/B 顺序随机化，隐藏模型/工具身份。
   - 标注配置：
     - `winner`: `A` / `B` / `tie`
     - `terminology_accuracy`（1–5）、`task_quality`（1–5）、`brand_or_ui_fidelity`（1–5）
     - `terminology_consistent`（bool）、`notes`
   - 双人独立盲评：`maximum_annotations=2`、`overlap_cohort_percentage=100`；争议由第三位仲裁者 adjudication。
2. 导出 Label Studio JSON 后转换到 `python/devlex_ml/agent_ab_eval.py` 所需 JSONL（已实现指标）：
   - `win_rate_a/b/tie`、分任务类型胜率、配对 Bootstrap 95% CI
   - 分数差 `a-b`、术语一致率差、平均交互轮次与下降百分比
3. 质量门槛：
   - 2 位标注者完成 ≥20% 重叠样本；计算 Cohen's κ（已有 `build_devlex_real.py` 同款函数），κ < 0.4 需重新定义 rubric。
   - 至少 3 位不同模型家族 Judge（如 GPT/Claude/Gemini）交叉评审 auto subset；报告 Judge–Human κ 与位置偏差（交换 A/B 后胜率一致性）。

### 3.3 自动 LLM-as-a-Judge 路径

1. **Judge 输入**：任务 query + 受控概念约束 + 候选答案 A/B（随机顺序）+ rubric。
2. **两次对称调用**：`(A,B)` 与 `(B,A)`；仅当两次一致才计有效投票，减少位置偏差；报告 swap consistency。
3. **Judge 选择**：跨模型族（避免 self-enhancement bias）；温度 0；强制结构化输出。
4. **与人工对齐**：在 20% 人工标注子集上计算 Judge–Human Cohen's κ；κ 达标后再扩展到全量。
5. **接入方式**：Inspect AI `model_graded_qa` / 自定义 `@scorer`；或现有 `eval_llm_baseline.py` 的 OpenAI-compatible 客户端 + `agent_ab_eval.py` 汇总。

### 3.4 建议执行顺序

1. 先落地 `coding_agent_tasks.jsonl`（SWE-bench Multimodal 子集 + 30–50 条自建前端/架构真实任务）。
2. 跑 A/B 两组 agent（Inspect SWE/mini-SWE-agent），采集自动 pass@1 + 轨迹指标。
3. 将 60–100 条样本上传到 Label Studio 做双人盲评；导出接入 `agent_ab_eval.py`。
4. 同时跑 3 家族 LLM Judge 自动盲评；在 20% 人工子集验证 Judge–Human κ。
5. 产出 Table 3：A/B 盲评胜率、术语一致率、交互轮次、延迟/成本与自动通过率。

---

## 4. 对 DevLex 现有代码的落点

| 已有/待新增脚本 | 作用 |
|---|---|
| `python/devlex_ml/eval_llm_baseline.py`（已有） | Zero/Few/RAG 基线与 OOS/延迟/成本统计 |
| `python/devlex_ml/agent_ab_eval.py`（已有） | 盲评 JSONL → 胜率/Bootstrap/轮次下降汇总 |
| `python/devlex_ml/build_devlex_real.py`（已有） | 真实人查询双标模板 + Cohen's κ + adjudication |
| `python/devlex_ml/upload_devlex_real_to_labelstudio.py`（已有） | 自动创建 Label Studio 项目和导入任务 |
| `python/devlex_ml/fetch_coding_tasks.py`（待新增） | 拉取/转换 SWE-bench / SWE-smith / Design2Code 为统一任务 schema |
| `python/devlex_ml/build_visual_assets.py`（待新增） | Playwright 截图与视觉任务资产 |
| `python/devlex_ml/run_coding_agent_ab.py`（待新增） | 隔离沙箱 A/B 运行、MCP 开关、轨迹日志 |
| `python/devlex_ml/eval_agent_judge.py`（待新增） | 多家族 LLM Judge 自动盲评 + swap consistency + κ |

## 5. 信息来源（2026-12-27 访问）

- Inspect AI: <https://inspect.aisi.org.uk/> · <https://inspect.aisi.org.uk/providers.html> · <https://inspect.aisi.org.uk/agents.html>
- Promptfoo: <https://www.promptfoo.dev/docs/intro/> · <https://github.com/promptfoo/promptfoo>
- lm-evaluation-harness: <https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md>
- SWE-bench Verified: <https://www.swebench.com/verified.html>
- SWE-bench Multimodal: <https://www.swebench.com/multimodal.html>
- SWE-smith: <https://swesmith.com/> · <https://github.com/SWE-bench/SWE-smith>
- Terminal-Bench: <https://github.com/harbor-framework/terminal-bench>
- Design2Code: <https://arxiv.org/abs/2403.03163> · <https://github.com/SALT-NLP/Design2Code>
- Arena-Hard-Auto: <https://github.com/Arena-OSS/arena-hard-auto>
- Chatbot Arena: <https://arxiv.org/abs/2403.04132>
- MT-Bench / LLM-as-a-Judge: <https://arxiv.org/abs/2306.05685>
