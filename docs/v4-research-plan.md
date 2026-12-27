# DevLex v4 研究主题与算法优化完整方案

**日期**：2026-12-24  
**定位**：DevLex v4 研究课题定型与核心算法升级方案（聚焦**方向 1：算法与建模创新**，并协同数据去偏、Agent 实证与端侧轻量化形成完整研究闭环）  
**基线参考**：[README.md](../README.md)、[technical-report.md](technical-report.md)、[v3-plan.md](v3-plan.md)
**实验执行结果**：[v4-experiment-report.md](v4-experiment-report.md)（2026-12-27 更新）

---

## 1. 背景诊断与研究主题确定

### 1.1 现状核心诊断

截至 v3 版本，DevLex 已建立 6 领域 3,000 概念词库（300 已核验 + 2,700 网络候选）、9+ 个公开微调 LoRA 适配器、零依赖 Rust CLI 以及 SQLite FTS5 + Dense + Reranker + MCP 闭环，但在研究深度与不可替代性上存在明显的结构性矛盾：

| 维度 | 现状亮点 | 核心瓶颈 |
|---|---|---|
| **场景与工程** | 精准切入 Vibe Coding / 跨职能沟通的逆向术语翻译；零依赖 Rust + 单文件 SQLite + MCP 落地扎实 | 默认 `quality` 档绑定 `8B Embedding + 0.6B Reranker`，难以作为轻量本地工具秒启 |
| **算法与模型** | 在 300 概念微调后实现了向 3,000 概念（2,700 未见概念）的显著迁移（R@1 `0.6331 → 0.7238`，+9.07pp） | 底层仍为标准 LoRA + InfoNCE + 固定权重 RRF；宣称的 1:N 模糊症状拆解实为单向量 Top-K；`Nemotron-8B v2` 在模糊查询上出现模板过拟合退化（`0.7267 → 0.7200`）；0.6B 与 8B 在模糊查询上差距达 **15.6pp** |
| **数据与评测** | 主动构造防泄漏模糊压力测试，识别出 v2 模板集饱和问题 | v3 训练与 15,000 评测集均由 `Qwen4-35B` 同源生成，缺真实人类查询集；v3 词库含机翻直译与错误关联噪声；缺强 LLM Baseline 与 Agent 下游实证 |

上述数据背后其实蕴含着三个极具研究价值的实证现象：
1. **模板过拟合逆向缩放现象**：扩大模板训练集后，更大容量的 `Nemotron-8B v2` 在模糊查询上反而劣化到低于基座模型，而小容量或少步数版本更稳健。
2. **10%→100% 跨概念零样本语域迁移**：仅用 10%（300 个）概念训练，即可在 90%（2,700 个）未见概念上获得 +9.07pp R@1 提升，暗示微调学到的不仅是实体记忆，而是某种可迁移的“跨语域映射算子”。
3. **1:N 复合模糊语义与单向量坍缩矛盾**：真实口语/审美描述常同时隐含多个正交概念维度，单向量 Top-K 检索容易被单一主导语义占据，且无法自动判定查询基数（1:1 还是 1:N）。

### 1.2 确定的研究主题

> **中文题目**：**面向 AI 编程智能体的跨语域术语锚定：从模糊自然语言到受控概念空间的轻量化对齐与复合检索**  
> **英文题目**：*Cross-Register Terminology Grounding for Coding Agents: Lightweight Colloquial-to-Canonical Alignment and Multi-Concept Retrieval*

### 1.3 核心研究问题（Research Questions）

- **RQ1（跨语域对齐机制与零样本概念迁移）**：  
  在仅覆盖少量规范概念的训练监督下，对比微调为何能迁移至大规模未见概念？为何标准对称 InfoNCE 会导致高容量编码器在模板数据上破坏全局语义拓扑？通过**几何保持的非对称跨语域对齐（GP-CRA）**能否同时根治过拟合与放大未见概念泛化？
- **RQ2（1:N 复合模糊症状拆解与易混淆术语消歧）**：  
  面对同时包含多个隐含维度的模糊需求（如视觉审美吐槽、架构痛点描述），如何通过无需额外大模型调用的**正交残差多概念检索（ORCP）与术语图谱调制**，实现高覆盖度互补召回、易混淆词边界隔离以及 `1:1` vs `1:N` 自适应判定？
- **RQ3（轻量端侧迁移与 Coding Agent 下游实证价值）**：  
  通过**跨尺度列表蒸馏与嵌套表征（MRL-ListKD）**将 `8B + Reranker` 能力压缩至 `0.6B` 轻量编码器后，本地毫秒级受控术语锚定（MCP）相比“直接将模糊需求交给强通用 LLM”，在术语准确度、受控合规率、延迟/成本以及下游 Coding Agent 生成质量上能否建立可量化的实证优势？

### 1.4 出口定位（学术与工程双轨统一）

- **学术出口**：面向 ACL / EMNLP / SIGIR（主会方法论或 Resource/Findings）或硕士/博士学位论文核心章节——以 **GP-CRA（RQ1）+ ORCP（RQ2）+ MRL-ListKD（RQ3）** 作为方法主体，以 **去偏真实评测基准 + Agent 下游对照实验** 作为实证支撑。
- **工程与开源出口**：形成“**单文件 SQLite + 蒸馏 0.6B ONNX 毫秒级本地 MCP**”作为默认本地档、`8B + Reranker` 作为高精度服务端档的统一产品架构。

---

## 2. 方向 1 详细技术方案：算法与建模创新升级

本节给出三个核心算法模块的数学定义、工程实现细节与代码落点。所有改动均保持与现有训练/评测入口向后兼容。

### 2.0 现有训练代码隐性缺陷审计（优先修复）

审查 `python/devlex_ml/train_encoder.py` 中 `contrastive_infonce_loss`（第 173–199 行）发现两处会影响难负样本学习与易混淆词边界的隐性问题：

1. **跨样本假负例未掩码**：`sim_pos` 掩码了 batch 内同 `concept_id` 的其他正样本，但拼接的 `n_emb`（整个 batch 所有样本的 `hard_negatives`）未检查 `hard_negative_ids[k] == concept_ids[i]`。若样本 $j$ 的硬负例恰好是样本 $i$ 的正样本，会被当作强负样本推远。
2. **硬负样本加权错位**：当前代码对整个 `sim_neg` 矩阵的每一列统一加上 `math.log(hard_neg_weight)`，意味着查询 $i$ 不仅放大了自己硬负例的权重，也错误地放大了 batch 内其他查询硬负例的权重。

**修复方式**：在 `ContrastiveTripletDataset` 和 `make_collate_fn` 中透传 `hard_negative_ids`、`category` 与 `confusable_mask`（由当前 concept 的 `confusable_terms` 解析），并在损失函数中：
- 对任意 $(i, k)$ 满足 `hn_concept_ids[k] == concept_ids[i]` 的位置置 `-1e4` 掩码；
- 仅对属于查询 $i$ **自身**的硬负例列（`owner_idx[k] == i`）施加专用权重与加性余弦间隔（Margin）。

---

### 2.1 模块 1A：GP-CRA — 几何保持的跨语域对比对齐

#### 核心思想（Asymmetric Register-Shift Hypothesis）

跨语域检索的本质是将分布分散、表达非规范的**源语域（口语、黑话、审美症状、代码混写）**映射到结构稳定、语义清晰的**目标语域（规范工程/设计概念空间）**。
- 在预训练大编码器（如 Nemotron-8B / Qwen3-4B/0.6B）中，**规范概念侧（Passage）的相对语义几何本身已经具有极强的全局结构**（覆盖 3,000 乃至更广概念）。
- 标准对称 InfoNCE 同时剧烈移动查询向量 $q_i$ 和规范概念向量 $p_i$，高容量模型在训练 300 个已见概念时会将这 300 个 $p_i$ 拉入特化子空间，破坏其与 2,700 个未见概念的几何一致性，导致模板过拟合与跨概念泛化受限。
- **GP-CRA** 在显式拉大易混淆词边界的同时，对规范概念侧施加**预训练流形锚定 + 相对拓扑保持约束**，迫使 LoRA 重点学习概念无关的语域平移/对齐算子。

#### 数学定义

设 batch 大小为 $B$，查询嵌入 $q_i \in \mathbb{S}^{d-1}$、正样本概念嵌入 $p_i \in \mathbb{S}^{d-1}$、batch 内拼接硬负例嵌入 $n_k \in \mathbb{S}^{d-1}$（归属查询 $\text{owner}(k) \in \{1,\dots,B\}$，对应概念 ID $c_k^{\text{neg}}$）。训练启动前使用冻结基座模型预计算所有概念的基座嵌入 $p_i^{\text{base}} \in \mathbb{S}^{d-1}$。

总损失函数为：

$$\mathcal{L}_{\text{GP-CRA}} = \mathcal{L}_{\text{CAM}} + \lambda_{\text{anchor}}\mathcal{L}_{\text{anchor}} + \lambda_{\text{rel}}\mathcal{L}_{\text{rel}}$$

1. **混淆感知加性 Margin 对比损失（$\mathcal{L}_{\text{CAM}}$）**：
   - 正样本 logits：
     $$S^{\text{pos}}_{i,j} = \begin{cases} \frac{\langle q_i, p_i \rangle - m_{\text{pos}}}{\tau}, & j = i \\ -10^4, & j \neq i \text{ and } c_j = c_i \\ \frac{\langle q_i, p_j \rangle}{\tau}, & \text{otherwise} \end{cases}$$
   - 硬负例 logits（含假负例掩码 + 自身硬负例专属 Margin/权重）：
     $$S^{\text{neg}}_{i,k} = \begin{cases} -10^4, & c_k^{\text{neg}} = c_i \\ \frac{\langle q_i, n_k \rangle + m(i, k)}{\tau} + \log w_{\text{own}}, & \text{owner}(k) = i \\ \frac{\langle q_i, n_k \rangle}{\tau}, & \text{otherwise} \end{cases}$$
     其中对于查询 $i$ 自身的硬负例，若 $c_k^{\text{neg}} \in \text{confusable}(c_i)$ 或样本类别为 `confusable_contrast`，则取 $m(i, k) = m_{\text{conf}}$（默认 `0.06`）；若为同域兄弟硬负例，则取 $m(i, k) = m_{\text{sib}}$（默认 `0.02`）。
   - 拼接 $L = [S^{\text{pos}}, S^{\text{neg}}]$，计算交叉熵 $\mathcal{L}_{\text{CAM}} = \text{CE}(L, [0, 1, \dots, B-1])$。

2. **规范概念自锚定损失（$\mathcal{L}_{\text{anchor}}$）**：
   $$\mathcal{L}_{\text{anchor}} = \frac{1}{B}\sum_{i=1}^{B} \left(1 - \langle p_i, p_i^{\text{base}} \rangle\right)$$
   直接惩罚已见概念向量偏离预训练语义锚点的余弦漂移。

3. **概念间拓扑结构保持损失（$\mathcal{L}_{\text{rel}}$）**：
   在当前 batch 的去重正样本概念集合 $U = \{u_1, \dots, u_M\}$（以及可选的硬负例概念集合）上构造规范概念相似度分布：
   $$Q^{\text{base}}_{a,b} = \frac{\exp(\langle p^{\text{base}}_{u_a}, p^{\text{base}}_{u_b} \rangle / \tau_g)}{\sum_{b' \neq a}\exp(\langle p^{\text{base}}_{u_a}, p^{\text{base}}_{u_{b'}} \rangle / \tau_g)}, \quad Q^{\text{cur}}_{a,b} = \frac{\exp(\langle p_{u_a}, p_{u_b} \rangle / \tau_g)}{\sum_{b' \neq a}\exp(\langle p_{u_a}, p_{u_{b'}} \rangle / \tau_g)}$$
   $$\mathcal{L}_{\text{rel}} = \frac{1}{M}\sum_{a=1}^{M} \text{KL}\!\left(Q^{\text{base}}_{a,\cdot} \,\Big\|\, Q^{\text{cur}}_{a,\cdot}\right)$$
   保持概念之间的局部邻域和层级关系，避免“已见概念聚团、未见概念漂离”。

4. **极端对照模式（Asymmetric Query-Only LoRA，用于消融验证 RQ1）**：
   提供配置开关 `passage_mode: "frozen_base"`：在训练前向传播中，查询侧走带 LoRA 的模型 $f_{\theta+\Delta\theta}(q)$，而 Passage 侧直接查表使用冻结基座向量 $p^{\text{base}}$（不更新 Passage 梯度）。该模式零额外显存、训练速度提升约 1.8×，且可与 `passage_mode: "gp_cra"`、`passage_mode: "standard"` 构成严格三方对照。

#### 零额外显存工程实现

- **基座向量预计算**：在 `run_training()` 中，LoRA 注入之前（或通过 `raw_model.disable_adapter()`），对训练集覆盖的概念 passage（300 条，耗时 < 2 秒）进行一次性编码并缓存在 `dict[concept_id, Tensor]` 中（总内存 `< 5 MB`），训练步内按 `concept_ids` 直接索引，**零额外前向传播、零双模型显存开销**。
- **YAML 配置扩展**（全字段带安全默认值，不破坏旧 YAML）：

```yaml
training:
  loss_mode: gp_cra            # standard | cam | gp_cra
  passage_mode: shared_lora    # shared_lora | frozen_base
  temperature: 0.05
  hard_neg_weight: 1.5
  confusable_margin: 0.06
  sibling_margin: 0.02
  positive_margin: 0.0
  geo_anchor_weight: 0.25      # lambda_anchor
  geo_rel_weight: 0.25         # lambda_rel
  geo_temperature: 0.10        # tau_g
  concepts_dir: data/concepts  # 用于识别 confusable_terms 与预计算 base passage
```

---

### 2.2 模块 1B：ORCP — 正交残差多概念检索与术语图谱调制

#### 核心思想

当用户输入一句复合模糊需求（例如：*“这个后台页面看着特别挤、没有呼吸感，而且主次按钮分不清，像十年前的系统”*），查询向量 $q^{(0)}$ 实际上是多个正交概念（`Whitespace`、`Visual Hierarchy`、`Design System`）的线性叠加方向。
- 普通 Top-K 仅按 $\langle q^{(0)}, c_j \rangle$ 排序，极易返回主维度的若干近义词，漏掉其余维度；
- 标准 MMR 仅基于文档间相似度做惩罚，缺乏“已解释语义扣除”机制，也无法利用 DevLex 词库特有的 `related_terms` / `confusable_terms` 结构化关系。

**ORCP（Orthogonal Residual Concept Pursuit）** 在 Hybrid RRF / Reranker 召回的候选池 $\mathcal{C}$（规模 $M=30$）上执行迭代正交残差分解与图谱调制，开销仅 $O(K \cdot M \cdot d)$（< 0.5 ms）。

#### 完整算法流程

**输入**：
- 查询 L2 归一化向量 $q^{(0)} \in \mathbb{S}^{d-1}$；
- 候选概念集合 $\mathcal{C} = \{j_1, \dots, j_M\}$，其 L2 归一化向量 $c_j \in \mathbb{S}^{d-1}$，归一化先验分 $s_0(j) \in [0, 1]$（由 Hybrid RRF 或 Reranker 得分 min-max 归一化）；
- 术语关系图邻接表：`related_adj[u]`（互补相关术语）、`confusable_adj[u]`（易混淆术语）；
- 超参数：残差投影衰减 $\alpha \in [0.4, 1.0]$（默认 `0.55`）、先验融合权重 $\beta \in [0, 1]$（默认 `0.60`）、图谱加成 $\gamma_{\text{rel}}$（默认 `0.04`）、混淆抑制 $\gamma_{\text{conf}}$（默认 `0.08`）、冗余惩罚 $\lambda_{\text{red}}$（默认 `0.06`）、自适应停止比值 $\theta_{\text{stop}}$（默认 `0.58`）、最大返回数 $K$。

**步骤**：
1. 初始化已选列表 $S = []$，当前残差向量 $q \leftarrow q^{(0)}$，记录首选绝对分 $r_{\max}^{(1)}$。
2. 对 $t = 1, \dots, K$：
   - **Step $t=1$**：直接选择先验与语义综合最高分（保护 `R@1` 不受任何退化）：
     $$j_1 = \arg\max_{j \in \mathcal{C}} \left[ \beta\, s_0(j) + (1-\beta)\,\langle q^{(0)}, c_j \rangle \right]$$
     记录基准余弦相似度 $r_1 = \max(\langle q^{(0)}, c_{j_1} \rangle, \epsilon)$。
   - **Step $t \ge 2$**：对每个未选候选 $j \in \mathcal{C} \setminus S$ 计算残差调制得分：
     $$r^{(t)}(j) = \langle q, c_j \rangle$$
     $$g(j; S) = \gamma_{\text{rel}}\,\mathbb{I}[j \in \mathcal{N}_{\text{rel}}(S)] - \gamma_{\text{conf}}\,\mathbb{I}[j \in \mathcal{N}_{\text{conf}}(S) \land \text{mode} \neq \text{disambiguate}]$$
     $$\text{Score}^{(t)}(j) = \beta\, s_0(j) + (1-\beta)\,r^{(t)}(j) + g(j; S) - \lambda_{\text{red}} \max_{s \in S}\langle c_j, c_s \rangle$$
     选出 $j_t = \arg\max_{j \in \mathcal{C} \setminus S} \text{Score}^{(t)}(j)$。
   - **残差能量比计算（自适应基数判定）**：
     计算 $\rho_t = r^{(t)}(j_t) / r_1$（$t \ge 2$）。若首次出现 $\rho_t < \theta_{\text{stop}}$，记录 `primary_count = t - 1`（当 `primary_count == 1` 时判定为 `1:1`，否则为 `1:N`；仍可返回完整的 Top-$K$ 作为候选，但明确区分主匹配概念与参考概念）。
   - **正向正交残差投影更新（Matching Pursuit 能量保持）**：
     $$p_t = \max\!\left(0, \langle q, c_{j_t} \rangle\right), \qquad q \leftarrow q - \alpha\, p_t\, c_{j_t}$$
     保留未归一化的残差向量能量 $\|q\|_2^2$（随 $\alpha \in (0, 2)$ 单调递减）：对于纯粹 `1:1` 查询，$q$ 的能量在扣除首选概念后迅速坍缩至 $(1-\alpha)$，使 $\rho_2 \ll \theta_{\text{stop}}$；而对于复合 `1:N` 查询，与已选概念正交的次要维度能量被完整保留，从而自然浮出并触发 `1:N` 判定。
3. **消歧提示透出（Disambiguation Warnings）**：
   对最终选出的主概念集合 $S_{\text{primary}}$，将其在候选池 Top-10 内被抑制的 `confusable_terms` 单独收集至 `disambiguation_warnings` 字段（附带 `disambiguation` 辨析说明），供 Coding Agent 作为**负向约束（Do-Not-Confuse）**使用。

#### 关键性质保证

- **Top-1 零损伤定理**：当 $t=1$ 且 $\beta$ 对齐原排序时，`R@1` 与原系统严格一致或持平，同时显著提升 1:N `multi-R@5`、`NDCG@5` 与概念覆盖多样性。
- **结构化输出升级**（[retriever.py](file:///home/lanshi/Projects/OpenSource/Admin/DevLex/python/devlex_ml/retriever.py) & [mcp_server.py](file:///home/lanshi/Projects/OpenSource/Admin/DevLex/python/devlex_ml/mcp_server.py)）：
  - 新增 `intent_cardinality`: `"1:1"` 或 `"1:N"`；
  - 新增 `primary_count`: 推荐采纳的主概念数量；
  - 新增 `disambiguation_warnings`: 易混淆术语警示与辨析；
  - 每个结果项的 `signals` 中新增 `residual_sim` 与 `graph_adjustment`。

---

### 2.3 模块 1C：MRL-ListKD — 跨尺度列表蒸馏与嵌套表征

#### 核心思想

将 `Nemotron-8B (v3/v4 GP-CRA)` 的跨语域泛化广度与 `Qwen3-Reranker-0.6B` 的精细交叉消歧能力，统一蒸馏到单个轻量 **`Qwen3-Embedding-0.6B`**（`hidden_size=1024`，Apache-2.0），并叠加 **Matryoshka Representation Learning（MRL）**，使单个适配器支持 `128 / 256 / 512 / 1024` 四档弹性维度输出。

#### 两阶段蒸馏流程

##### Stage 1：离线教师融合软排序缓存（`python/devlex_ml/distill_teacher_scores.py`）

1. 使用教师编码器（`Nemotron-8B` + 最优 v3/v4 LoRA）对全部概念库建立向量索引。
2. 对每条训练查询 $q_i$（来自 `data/training_v3/train.jsonl`，以及可选的未标注模糊查询扩充集）：
   - 召回教师 Dense Top-$M$（$M=24$）候选，强制并入真实正样本 `concept_id` 与全部 `hard_negative_ids`；
   - 使用 `Qwen3-Reranker-0.6B` 对候选集做交叉编码打分 $s_{\text{rerank}}(q_i, c)$；
   - 计算标准化融合教师分：
     $$s_T(q_i, c) = w_d \cdot \tilde{s}_{\text{dense}}(q_i, c) + (1 - w_d) \cdot \tilde{s}_{\text{rerank}}(q_i, c) \quad (w_d = 0.4)$$
   - 缓存为紧凑 JSONL：
     ```json
     {"query_idx": 0, "concept_id": "ux.command_palette", "candidate_ids": ["ux.command_palette", "ux.tooltip", "..."], "teacher_scores": [3.82, 1.15, "..."]}
     ```
   - 算力估算：11,392 条查询 × 24 候选，在单卡 A800-80GB 上批处理约 **25–40 分钟**即可一次性落盘复用。

##### Stage 2：多粒度 MRL 列表蒸馏训练

学生模型 `Qwen3-Embedding-0.6B`（LoRA `r=32, alpha=64`）输出 L2 归一化向量后，在嵌套维度集合 $\mathcal{D} = \{128, 256, 512, 1024\}$ 上截取前 $d$ 维并重新 L2 归一化：
$$q_i^{(d)} = \frac{q_i[:d]}{\|q_i[:d]\|_2}, \qquad c^{(d)} = \frac{c[:d]}{\|c[:d]\|_2}$$

在每个维度 $d$ 上同时计算三项监督信号，并叠加几何保持约束：

$$\mathcal{L}_{\text{MRL-KD}} = \sum_{d \in \mathcal{D}} w_d \left[ \lambda_{\text{cam}}\mathcal{L}_{\text{CAM}}^{(d)} + \lambda_{\text{kl}}\mathcal{L}_{\text{ListKL}}^{(d)} + \lambda_{\text{mse}}\mathcal{L}_{\text{MarginMSE}}^{(d)} \right] + \lambda_{\text{geo}}\mathcal{L}_{\text{geo}}^{(1024)}$$

1. **ListNet KL 蒸馏损失（$\mathcal{L}_{\text{ListKL}}^{(d)}$）**：
   $$P_T(c \mid q_i) = \text{softmax}\!\left(\frac{s_T(q_i, c)}{\tau_T}\right), \qquad P_S^{(d)}(c \mid q_i) = \text{softmax}\!\left(\frac{\langle q_i^{(d)}, c^{(d)} \rangle}{\tau_S}\right)$$
   $$\mathcal{L}_{\text{ListKL}}^{(d)} = \tau_T^2 \cdot \text{KL}\!\left(P_T(\cdot \mid q_i) \,\Big\|\, P_S^{(d)}(\cdot \mid q_i)\right)$$
2. **Margin-MSE 蒸馏损失（$\mathcal{L}_{\text{MarginMSE}}^{(d)}$）**：
   对教师 Top-$M$ 中每个负样本 $c^-$，对齐正负样本间隔：
   $$\mathcal{L}_{\text{MarginMSE}}^{(d)} = \frac{1}{|N_i|}\sum_{c^- \in N_i}\left[\left(\langle q_i^{(d)}, c^{+(d)}\rangle - \langle q_i^{(d)}, c^{-(d)}\rangle\right) - \gamma_s \left(s_T(q_i, c^+) - s_T(q_i, c^-)\right)\right]^2$$
3. **维度权重**：默认 $w = \{128: 0.15,\; 256: 0.25,\; 512: 0.25,\; 1024: 0.35\}$，在保证满维精度的同时最大化 `256d` 端侧可用性。

#### 端侧收益预估

| 截断维度 | 3,000 概念 FP32 索引体积 | 3,000 概念 INT8 索引体积 | 适用形态 |
|---:|---:|---:|---|
| `1024d` | 12.0 MB | 3.0 MB | 本地 Python MCP 高精度档 |
| `512d` | 6.0 MB | 1.5 MB | 本地平衡档 |
| `256d` | 3.0 MB | **0.75 MB** | 极速端侧 Rust / ONNX MCP 默认档 |
| `128d` | 1.5 MB | 0.38 MB | 极限内存/移动端嵌入 |

---

## 3. 配套协同方向（形成完整研究闭环）

为确保方向 1 的算法成果在论文评审与实际使用中无短板，需与以下三个配套方向衔接：

### 3.1 方向 2：数据清洗与去偏评测体系（消除评审硬伤）

1. **v3 词库定向清洗**：编写自动质检脚本扫描 `data/concepts_v3/`，剔除非中英文残留别名（如波斯语原文），校正 Google Translate 领域直译错误（如 `Widow/Orphan → 孤行/寡行`、`Scale → 比例/尺度`），按相似度阈值和同域一致性清洗 `related_terms`/`confusable_terms`，并补全 `visual_design` 剩余 360 条 `template_fallback` slang。
2. **双轨去偏评测集（DevLex-Bench v4）**：
   - **DevLex-Real（300~500 条真实人类查询）**：来自脱敏 GitHub Issues、Stack Overflow、中文开发/设计社区与人工标注，双人独立标注并计算 Cohen's $\kappa$，覆盖 1:1、1:N、N:1、消歧、反向搜索。
   - **Cross-Family Synthetic Eval**：使用与训练同源模型（Qwen4-35B）不同家族的 LLM 生成对照模糊评测集，定量汇报“同源生成偏置（Same-Family Inflation）”。
3. **Seen-300 vs Unseen-2,700 拆分报告**：在 [eval_encoder.py](file:///home/lanshi/Projects/OpenSource/Admin/DevLex/python/devlex_ml/eval_encoder.py) 中原生输出整体、已见 300 概念、未见 2,700 概念三组指标及 95% Bootstrap CI。

### 3.2 方向 3：对抗强 LLM 的实证壁垒（回答“为何不直接问强模型”）

1. **Controlled Terminology Mapping 对比实验**：在 DevLex-Real 与 3,000 概念集上对比 `DevLex（蒸馏 0.6B / GP-CRA 8B）` vs `强通用 LLM（Zero-shot / Few-shot / RAG）`，评测 Top-k 召回、受控词表合规率（Out-of-Taxonomy / 幻觉率）、输出一致性、P50/P95 延迟与千次调用成本。
2. **Coding Agent 端到端下游 A/B 实验**：选取 60~100 个真实 Vibe Coding 任务（前端视觉美化、系统架构选型、AI Agent 工程方案），对比“裸模糊 Prompt”与“DevLex MCP 术语锚定 + 混淆词约束”两组生成效果（双盲专家评估 + 多模型 Judge 胜率 + 对话修正轮次）。

### 3.3 方向 4：端侧轻量化落地（消除架构割裂）

- 将模块 1C 产出的 `Qwen3-Embedding-0.6B (MRL-ListKD)` 导出为 ONNX INT8，配合 SQLite 预存 `256d/512d` 量化向量，在轻量 Python 运行时与可选 Rust 后端中实现 **CPU 10~30ms 级“稠密 + FTS5 + ORCP 1:N”混合检索**，替代 8B 作为本地 MCP 默认配置。

---

## 4. 完整实验矩阵、评估协议与算力规划

### 4.1 消融与主实验矩阵

| 编号 | 实验组 | 底座模型 | 关键变量 | 核心验证问题 | 主要观测指标 |
|---|---|---|---|---|---|
| **E0** | v3 基线复现 | `Nemotron-8B` / `Qwen3-0.6B` | 标准 InfoNCE（现状） | 补齐 Seen-300 / Unseen-2,700 拆分基线 | Overall / Seen / Unseen R@1, NDCG@5 |
| **E1** | Bugfix + CAM | `Nemotron-8B` / `Qwen3-0.6B` | 修复假负例掩码 + 自身混淆 Margin | 隔离负采样修复与动态 Margin 净收益 | Confusable Win-Rate & Margin, R@1 |
| **E2a** | 非对称极限 | `Nemotron-8B` / `Qwen3-0.6B` | `passage_mode=frozen_base`（纯 Query LoRA） | **验证 RQ1 科学假设**：冻结规范空间能否止住过拟合 | Vague Stress R@1, Unseen-2,700 R@1, Train-Val Gap |
| **E2b** | **GP-CRA（完整版）** | `Nemotron-8B` / `Qwen3-0.6B` | `CAM + Anchor + Rel-KL` | **RQ1 主方法**：对比 E0/E1/E2a 证明最优泛化与边界 | **Unseen-2,700 R@1**、Seen-300 R@1、Vague R@1 |
| **E3** | **ORCP 1:N 检索** | 复用 E0/E2b 向量（零训练） | `Top-K` vs `MMR` vs `ORCP (无图谱)` vs `ORCP (含图谱)` | **RQ2 主方法**：验证复合意图拆解与 1:1 零退化 | `one_to_many` & `reverse` **multi-R@5 / NDCG@5**、`one_to_one` R@1、基数判定 F1 |
| **E4** | **MRL-ListKD** | `Qwen3-Embedding-0.6B` | `0.6B GP-CRA` vs `ListKD` vs `MRL-ListKD (128/256/512/1024d)` | **RQ3 轻量化**：验证 0.6B 逼近 8B 与维度 Pareto 曲线 | 各维度 R@1/NDCG@5、与 8B 差距收窄幅度、索引体积 |
| **E5** | 强 LLM Baseline | Claude / GPT / Qwen-Max | Zero-shot / Few-shot vs DevLex | 证明受控词表合规率、延迟与成本壁垒 | R@1/R@5、幻觉率、P95 延迟、成本 |
| **E6** | Agent 下游 A/B | Coding Agent + MCP | 裸 Prompt vs DevLex MCP Grounding | 证明真实工程与前端生成端到端增益 | 盲评胜率、视觉/架构评分、交互轮次 |

### 4.2 严格评估协议

- **防泄漏与泛化拆分**：所有 3,000 概念实验强制输出 **Seen-300（训练可见概念）** 与 **Unseen-2,700（完全零样本未见概念）** 分层指标。
- **统计稳健性**：所有核心指标汇报 2,000 次确定性 Bootstrap 95% 置信区间；主对比实验（E0 vs E2b、E0 vs E4）运行至少 2~3 个随机种子或执行配对置换检验（Paired Permutation Test, $p < 0.05$）。
- **过拟合诊断曲线**：记录训练每 200 步的 `train_loss`、`val_loss`、**Base 几何漂移度** $\mathbb{E}[1 - \langle p_i, p_i^{\text{base}} \rangle]$ 与 **Unseen-2,700 R@1**，直接绘制“几何漂移 vs 泛化退化”相关性图。

### 4.3 `furong` 集群算力与时长预估（遵守 `peft-cluster-finetuning` 规范）

> 所有 Slurm 作业仅在本地完成单测与配置校验、并获得用户明确确认后提交。

| 任务 | 建议分区 / GPU | 预估单次时长 | 说明 |
|---|---|---:|---|
| E1 / E2a / E2b（`Qwen3-0.6B` 快速消融） | `GPU3` / 1× A800-80GB（或 `GPU1` 3090） | ~1.5h / 次 | 先在 0.6B 跑全量超参搜索与消融 |
| E2a / E2b（`Nemotron-8B` 主验证） | `GPU3` / 1× A800-80GB | ~3.5h（frozen_base）/ ~5.5h（GP-CRA） | 重点验证根治 v2 过拟合与 Unseen-2,700 提升 |
| Stage 1 教师打分缓存（8B + Reranker） | `GPU3` / 1× A800-80GB | ~0.6h | 一次性生成，供所有蒸馏消融复用 |
| E4（`Qwen3-0.6B` MRL-ListKD） | `GPU3` / 1× A800-80GB | ~2.0h / 次 | 产出 `128/256/512/1024d` 单模型多档表征 |

---

## 5. 代码改动清单与分阶段实施里程碑

### 5.1 精确文件改动清单

| 文件路径 | 改动类型 | 核心内容 |
|---|---|---|
| `python/devlex_ml/multi_concept.py` | **新增** | 实现模块 1B：ORCP 正交残差检索、术语图谱调制、MMR 对照基准、自适应 1:1/1:N 判定与消歧警告提取 |
| `python/devlex_ml/train_encoder.py` | **扩展** | 修复硬负例假负例掩码与权重错位；实现模块 1A（`precompute_base_passages`、`gp_cra_loss`、`passage_mode=frozen_base`）；实现模块 1C（`Matryoshka` 多维切片与 `ListKL + MarginMSE` 蒸馏损失） |
| `python/devlex_ml/distill_teacher_scores.py` | **新增** | 实现模块 1C Stage 1：调用 `Nemotron-8B` + `Qwen3-Reranker-0.6B` 离线生成教师 Top-$M$ 软排序缓存 |
| `python/devlex_ml/eval_encoder.py` | **扩展** | 新增 `Seen-300 / Unseen-2,700` 拆分指标、基座几何漂移度诊断、多维 MRL 评测（`--eval-dims 128,256,512,1024`）以及 ORCP / MMR 1:N 评测开关 |
| `python/devlex_ml/retriever.py` | **扩展** | 接入可选 ORCP 策略（`multi_concept_strategy="residual"`），返回 `intent_cardinality`、`primary_count`、`disambiguation_warnings` |
| `python/devlex_ml/eval_retriever.py` | **扩展** | 支持 3,000 概念全链路评测、对比 `topk / mmr / residual` 及 P50/P95 延迟统计 |
| `cluster/*_v4_*.yaml` | **新增** | 为 E1 / E2a / E2b / E4 提供标准化的 `furong` 集群实验配置与 sbatch 模板 |
| `tests/test_devlex_ml.py` | **扩展** | 覆盖假负例掩码、GP-CRA 梯度与零漂移单测、ORCP 残差正交性与 1:1 保护单测、MRL-ListKD 维度切片单测 |

### 5.2 分阶段推进节奏

1. **Step 1（本地立即执行，零 GPU 依赖）**：
   - 实现 `multi_concept.py`（ORCP + MMR）并接入 `retriever.py` / `eval_encoder.py` / `eval_retriever.py`；
   - 实现 `eval_encoder.py` 的 `Seen-300 / Unseen-2,700` 拆分统计；
   - 编写完整单元测试并通过 Python/Rust 门禁，立即在本地验证 ORCP 在 `one_to_many` / `reverse_search` 上的零训练增益。
2. **Step 2（本地实现 + 集群准备）**：
   - 在 `train_encoder.py` 完成两处缺陷修复 + 模块 1A（GP-CRA 与 `frozen_base` 消融开关），使用 `e5-small` 本地 CPU 跑通端到端训练与 checkpoint 校验单测；
   - 生成 `furong` 集群配置文件（`E1 / E2a / E2b`），待确认后提交集群实验。
3. **Step 3（跨尺度蒸馏与 MRL）**：
   - 实现 `distill_teacher_scores.py` 与 `train_encoder.py` 的 `MRL-ListKD` 模块，本地冒烟测试通过后，在 `furong` 上执行教师打分缓存与 `Qwen3-Embedding-0.6B` 蒸馏训练，产出维度-精度 Pareto 曲线。
4. **Step 4（配套闭环：方向 2 → 3 → 4）**：
   - 同步推进 v3 词库清洗与 `DevLex-Real` / 异源评测集构建，完成强 LLM Baseline 与 Coding Agent 端到端 A/B 实验，最后导出 0.6B ONNX INT8 落地轻量本地 MCP。

---

## 6. 论文/报告核心图表规划（对应产出）

1. **Figure 1（核心动机图）**：`Nemotron-8B` 在 v1 / v2 / GP-CRA 下的**概念空间几何漂移度 vs 未见概念 R@1** 轨迹曲线，直观展示“模板过拟合如何破坏规范流形，以及 GP-CRA 如何抑制漂移”。
2. **Figure 2（方法架构图）**：DevLex v4 端到端框架图（GP-CRA 跨语域训练 + ORCP 正交残差与图谱调制推理 + MRL-ListKD 端侧蒸馏 + Coding Agent MCP 闭环）。
3. **Table 1（主实验表）**：3,000 概念（Seen-300 / Unseen-2,700）与 DevLex-Real 上 E0–E4 完整对比（含 95% CI）。
4. **Table 2（1:N 复合检索消融）**：Plain Top-K vs MMR vs ORCP（w/o & w/ Graph）在 `one_to_many`、`reverse_search`、`one_to_one` 上的精度、覆盖度与基数判定 F1。
5. **Figure 3（端侧 Pareto 前沿图）**：参数量 / 向量维度（`128d–1024d`）/ CPU 延迟 vs R@1 曲线，对比蒸馏 0.6B、标准 0.6B、4B、8B 与强通用 LLM。
6. **Table 3（Coding Agent 下游 A/B 实验表）**：接入 DevLex MCP 前后在前端 UI、系统架构、AI 工程任务上的盲评胜率、术语一致率与交互轮次对比。
