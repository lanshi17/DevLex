"""Build DevLex contrastive training, validation, and unseen evaluation datasets.

Target training distribution (configured per DevLex spec):
  - 35% zh_colloquial       (中文口语 -> 英文标准术语)
  - 25% dev_slang           (开发者黑话 -> 标准概念)
  - 20% design_description  (设计描述 -> UI/UX 专业概念)
  - 10% en_alias_abbr       (英文缩写、别名 -> 标准概念)
  - 10% confusable_contrast (相似概念 Hard Negatives 边界对比)

Additionally, every training triplet carries explicit `hard_negatives` mined
from `confusable_terms` and same-domain siblings so InfoNCE pushes near-miss
concepts apart.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from devlex_ml.catalog import DOMAINS, format_e5_passage, format_e5_query, load_concepts, repo_root

# Hand-crafted unseen benchmark covering 1:1, 1:N vague UI descriptions, N:1 slang,
# context disambiguation, and Reverse Terminology Search. None of these exact strings
# are placed in train.jsonl.
UNSEEN_EVAL_BENCHMARK: list[dict[str, Any]] = [
    # --- 1:1 Jargon / Chinese colloquial -> Canonical ---
    {"query": "用 AI 帮着写业务代码", "expected_ids": ["ai.assisted_programming"], "task": "one_to_one", "domain": None},
    {"query": "靠感觉跟 AI 对话写完功能不细看代码", "expected_ids": ["ai.vibe_coding"], "task": "one_to_one", "domain": None},
    {"query": "让 coding agent 按 spec 自己写代码并跑通测试", "expected_ids": ["ai.agentic_coding"], "task": "one_to_one", "domain": None},
    {"query": "把项目规范和相关代码精准塞进大模型窗口", "expected_ids": ["ai.context_engineering"], "task": "one_to_one", "domain": None},
    {"query": "优化 Agent 的工具接口、沙箱和报错回传循环", "expected_ids": ["ai.harness_engineering"], "task": "one_to_one", "domain": None},
    {"query": "大模型输出结构化 JSON 调用外部 API", "expected_ids": ["ai.tool_calling"], "task": "one_to_one", "domain": None},
    {"query": "给不同 AI 客户端统一接入外部工具的标准协议", "expected_ids": ["ai.mcp"], "task": "one_to_one", "domain": None},
    {"query": "先从外部文档库检索片段再让模型回答", "expected_ids": ["ai.rag"], "task": "one_to_one", "domain": None},
    {"query": "结合实体关系图谱做多跳知识检索", "expected_ids": ["ai.graph_rag"], "task": "one_to_one", "domain": None},
    {"query": "跨对话记住用户习惯和历史决策", "expected_ids": ["ai.memory_management"], "task": "one_to_one", "domain": None},
    {"query": "把高频踩坑经验沉淀成可复用、持续迭代的技能包", "expected_ids": ["ai.skill_evolution"], "task": "one_to_one", "domain": None},
    {"query": "协调多个专职子智能体并行或流水线协作", "expected_ids": ["ai.agent_orchestration"], "task": "one_to_one", "domain": None},
    {"query": "冻结原模型权重只训极少量低秩适配参数", "expected_ids": ["ai.peft"], "task": "one_to_one", "domain": None},
    {"query": "BM25 关键词检索和向量语义检索用 RRF 融合", "expected_ids": ["ai.hybrid_retrieval"], "task": "one_to_one", "domain": None},
    {"query": "大模型凭空捏造不存在的函数名和论文引用", "expected_ids": ["ai.hallucination"], "task": "one_to_one", "domain": None},
    {"query": "把耦合很紧的大模块拆分成边界清晰的小模块", "expected_ids": ["se.decoupling"], "task": "one_to_one", "domain": None},
    {"query": "为了赶上线留了一堆以后得还的烂实现", "expected_ids": ["se.technical_debt"], "task": "one_to_one", "domain": None},
    {"query": "没测试不敢动的老祖宗代码", "expected_ids": ["se.legacy_code"], "task": "one_to_one", "domain": None},
    {"query": "有成熟开源库还自己从头写一遍", "expected_ids": ["se.reinventing_the_wheel"], "task": "one_to_one", "domain": None},
    {"query": "本来只想改个小问题结果顺带修了五个前置环境", "expected_ids": ["se.yak_shaving"], "task": "one_to_one", "domain": None},
    {"query": "核心架构没人审，大家围着命名和分号吵两小时", "expected_ids": ["se.bikeshedding"], "task": "one_to_one", "domain": None},
    {"query": "不改变外部行为的前提下把内部代码整理干净", "expected_ids": ["se.refactoring"], "task": "one_to_one", "domain": None},
    {"query": "每次新建模块都要重复写一堆固定套路代码", "expected_ids": ["se.boilerplate"], "task": "one_to_one", "domain": None},
    {"query": "用 CLI 命令一键生成新项目的目录和基础配置", "expected_ids": ["se.scaffolding"], "task": "one_to_one", "domain": None},
    {"query": "专门测空输入、超大文件和断网超时这种极端条件", "expected_ids": ["se.edge_case"], "task": "one_to_one", "domain": None},
    {"query": "支付请求因为网络重试发两次也不会多扣钱", "expected_ids": ["se.idempotency"], "task": "one_to_one", "domain": None},
    {"query": "靠日志指标和链路追踪定位未知线上故障", "expected_ids": ["se.observability"], "task": "one_to_one", "domain": None},
    {"query": "把小颗粒 UI 组件通过插槽拼成复杂页面", "expected_ids": ["fe.component_composition"], "task": "one_to_one", "domain": None},
    {"query": "只提供无障碍交互和键盘逻辑但完全不带默认样式的组件", "expected_ids": ["fe.headless_ui"], "task": "one_to_one", "domain": None},
    {"query": "把颜色字体间距抽成统一语义变量供设计与代码共用", "expected_ids": ["fe.design_tokens"], "task": "one_to_one", "domain": None},
    {"query": "把服务端生成的静态 HTML 在浏览器端接管激活事件", "expected_ids": ["fe.hydration"], "task": "one_to_one", "domain": None},
    {"query": "按 Figma 设计规范高保真写进前端代码", "expected_ids": ["fe.design_to_code"], "task": "one_to_one", "domain": None},
    {"query": "点赞先立刻变红不等后端返回，报错再回退", "expected_ids": ["fe.optimistic_ui"], "task": "one_to_one", "domain": None},
    {"query": "带半透明模糊滤镜和细亮边框的磨砂卡片", "expected_ids": ["visual.glassmorphism"], "task": "one_to_one", "domain": None},
    {"query": "大黑粗边框配硬投影的高饱和撞色网页风格", "expected_ids": ["visual.neobrutalism"], "task": "one_to_one", "domain": None},
    {"query": "类似苹果产品页那种大小不一圆角卡片拼成的矩阵", "expected_ids": ["visual.bento_grid"], "task": "one_to_one", "domain": None},
    {"query": "界面太挤了，元素之间缺少喘息的空间", "expected_ids": ["visual.whitespace"], "task": "one_to_one", "domain": None},
    {"query": "反复微调像素对齐、边框透明度和悬停手感", "expected_ids": ["visual.ui_polish"], "task": "one_to_one", "domain": None},
    {"query": "界面元素看起来根本不像可以点击或拖动", "expected_ids": ["ux.affordance"], "task": "one_to_one", "domain": None},
    {"query": "把复杂设置藏在折叠面板里，默认只给最常用选项", "expected_ids": ["ux.progressive_disclosure"], "task": "one_to_one", "domain": None},
    {"query": "列表还没数据时显示引导插画和新建按钮", "expected_ids": ["ux.empty_state"], "task": "one_to_one", "domain": None},
    {"query": "内容加载前先展示匹配布局轮廓的灰色闪烁占位", "expected_ids": ["ux.skeleton_screen"], "task": "one_to_one", "domain": None},
    {"query": "图片加载完突然把下面按钮顶跑导致误点", "expected_ids": ["ux.layout_shift"], "task": "one_to_one", "domain": None},
    {"query": "按 Cmd+K 弹出来的全局快捷命令检索弹窗", "expected_ids": ["ux.command_palette"], "task": "one_to_one", "domain": None},
    {"query": "PR 评论区留一句 LGTM 表示代码审查通过", "expected_ids": ["slang.lgtm"], "task": "one_to_one", "domain": None},
    {"query": "自己把问题从头到尾口头讲一遍突然发现 bug 在哪", "expected_ids": ["slang.rubber_duck_debugging"], "task": "one_to_one", "domain": None},
    {"query": "逻辑像绕成一团的意大利面条完全理不清调用链", "expected_ids": ["slang.spaghetti_code"], "task": "one_to_one", "domain": None},
    {"query": "不管业务适用与否盲目照抄大厂模板和仪式", "expected_ids": ["slang.cargo_cult_programming"], "task": "one_to_one", "domain": None},
    {"query": "不是本团队写的开源轮子就排斥非要自研", "expected_ids": ["slang.nih_syndrome"], "task": "one_to_one", "domain": None},
    {"query": "项目里只有一个人懂核心代码，他请假就没人敢动", "expected_ids": ["slang.bus_factor"], "task": "one_to_one", "domain": None},
    # --- 1:N Vague UI / Aesthetic Symptoms (expect multiple related concepts in top-5) ---
    {
        "query": "这个页面看起来很土，不够高级",
        "expected_ids": ["visual.hierarchy", "visual.typography", "visual.whitespace", "visual.consistency", "visual.low_fidelity_anti"],
        "task": "one_to_many",
        "domain": "visual_design",
    },
    {
        "query": "页面看起来很廉价，没有大厂质感",
        "expected_ids": ["visual.low_fidelity_anti", "visual.hierarchy", "visual.consistency", "visual.ui_polish", "visual.color_harmony"],
        "task": "one_to_many",
        "domain": "visual_design",
    },
    {
        "query": "新用户打开后台一脸懵，完全不知道先点哪",
        "expected_ids": ["ux.onboarding", "ux.empty_state", "ux.discoverability", "ux.information_architecture", "ux.cognitive_load"],
        "task": "one_to_many",
        "domain": "ui_ux",
    },
    # --- Context Disambiguation (same vague idea in different domains) ---
    {
        "query": "页面空白太多还是缺数据",
        "expected_ids": ["visual.whitespace"],
        "task": "disambiguation",
        "domain": "visual_design",
        "hard_negative_ids": ["ux.empty_state"],
    },
    {
        "query": "页面空白没有内容时怎么引导用户",
        "expected_ids": ["ux.empty_state"],
        "task": "disambiguation",
        "domain": "ui_ux",
        "hard_negative_ids": ["visual.whitespace"],
    },
    {
        "query": "给 AI 搭工具运行沙箱和反馈接口而不是只改提示词",
        "expected_ids": ["ai.harness_engineering"],
        "task": "disambiguation",
        "domain": "ai_agent",
        "hard_negative_ids": ["ai.prompt_engineering", "ai.context_engineering"],
    },
    {
        "query": "一个流式布局自适应所有宽度，而不是按断点切几套固定模板",
        "expected_ids": ["fe.responsive_design"],
        "task": "disambiguation",
        "domain": "frontend_architecture",
        "hard_negative_ids": ["fe.adaptive_layout"],
    },
    # --- Reverse Terminology Search ---
    {
        "query": "我想让页面有那种苹果官网一样的高级、干净、通透的感觉",
        "expected_ids": ["visual.minimalism", "visual.whitespace", "visual.typography", "visual.subtle_motion", "visual.hierarchy"],
        "task": "reverse_search",
        "domain": None,
        "mode": "reverse",
    },
    {
        "query": "想做出类似 Linear 那种克制暗黑、全键盘快捷操作的开发者工具感",
        "expected_ids": ["visual.dark_mode", "ux.command_palette", "visual.ui_polish", "visual.minimalism", "visual.color_harmony"],
        "task": "reverse_search",
        "domain": None,
        "mode": "reverse",
    },
    {
        "query": "想设计一个既高颜值又有顺滑触感反馈的现代 SaaS 界面",
        "expected_ids": ["ux.micro_interactions", "visual.subtle_motion", "visual.ui_polish", "visual.consistency", "visual.bento_grid"],
        "task": "reverse_search",
        "domain": None,
        "mode": "reverse",
    },
]

# Target stratified benchmark size (each task gets a substantial slice). The 60
# hand-curated rows above are retained and supplemented with held-out-template
# rows generated from catalog fields; every generated query is excluded from the
# training/validation candidate pools.
BENCHMARK_TASK_TARGETS = {
    "one_to_one": 360,
    "disambiguation": 120,
    "one_to_many": 120,
    "reverse_search": 120,
}

DESIGN_DOMAINS = {"visual_design", "ui_ux", "frontend_architecture"}

ONE_TO_ONE_BENCH_TEMPLATES = [
    "同事随口说「{zh}」，正式英文术语是什么？",
    "帮我把「{zh}」翻成地道的英文专业表达",
    "写英文文档时「{zh}」应该用什么标准说法",
    "「{zh}」在英文行业里的规范叫法是什么",
    "如果要用一个英文词准确概括「{zh}」，该用哪个",
    "请教一下，「{zh}」对应的英文 canonical term 是？",
    "团队英文周报里提到「{zh}」，怎么写才专业",
    "面试时被问到「{zh}」，英文应该怎么表述",
    "「{zh}」这个中文说法对应的英文术语",
    "怎么用英文专业术语向海外同事解释「{zh}」",
    "术语表里把「{zh}」收录成什么英文词",
    "用一句话解释「{zh}」的英文标准名",
]

DISAMBIGUATION_BENCH_TEMPLATES = [
    "在{label}语境下，「{phrase}」更准确对应哪一个概念？",
    "团队里说「{phrase}」，按{label}的规范应该归到哪个术语？",
    "{label}中描述的「{phrase}」到底指什么？",
    "听到同事说「{phrase}」，在{label}里应该搜哪个标准概念？",
    "如果需求里写「{phrase}」，{label}的标准术语是什么？",
]

ONE_TO_MANY_BENCH_TEMPLATES = [
    "用户反馈「{phrase}」，这通常涉及哪些相关概念？",
    "想把「{phrase}」这个问题系统改好，需要同时考虑哪些专业概念？",
    "团队在讨论「{phrase}」时，通常会关联到哪些设计或工程术语？",
    "{label}里遇到「{phrase}」这一类问题，应该从哪些概念入手？",
    "「{phrase}」背后可能牵扯到哪些视觉、交互或前端概念？",
]

REVERSE_BENCH_TEMPLATES = [
    "我想让产品有「{kw}」和「{phrase}」的感觉，应该搜哪些设计关键词？",
    "给 AI 设计工具提需求：想要「{kw}」的氛围，同时避免「{phrase}」，英文检索词该用哪些？",
    "做竞品调研时想找「{kw}」风格的参考，应该搜什么英文关键词？",
    "我想做出「{phrase}」那种效果，相关设计概念和英文搜索词是什么？",
    "为了对齐设计方向，描述一下「{kw}」加「{phrase}」这种风格对应哪些概念？",
]


def _benchmark_row(
    query: str,
    expected_ids: list[str],
    task: str,
    source: str,
    *,
    domain: str | None = None,
    mode: str = "resolve",
    hard_negative_ids: list[str] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "query": query.strip(),
        "expected_ids": list(dict.fromkeys(expected_ids)),
        "task": task,
        "domain": domain,
        "source": source,
    }
    if mode != "resolve":
        row["mode"] = mode
    if hard_negative_ids:
        row["hard_negative_ids"] = list(dict.fromkeys(hard_negative_ids))
    return row


def _resolve_related_ids(
    concept: dict[str, Any],
    by_term: dict[str, dict[str, Any]],
    *,
    limit: int = 4,
) -> list[str]:
    ids: list[str] = []
    for term in concept.get("related_terms", []):
        target = by_term.get(str(term).lower())
        if not target or target["concept_id"] == concept["concept_id"]:
            continue
        if target["concept_id"] not in ids:
            ids.append(target["concept_id"])
        if len(ids) >= limit:
            break
    return ids


def _confusable_pairs(
    concept: dict[str, Any],
    by_term: dict[str, dict[str, Any]],
    *,
    limit: int = 3,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen: set[str] = {concept["concept_id"]}
    for term in concept.get("confusable_terms", []):
        target = by_term.get(str(term).lower())
        if not target or target["concept_id"] in seen:
            continue
        seen.add(target["concept_id"])
        pairs.append((concept, target))
        if len(pairs) >= limit:
            break
    return pairs


def build_eval_benchmark(
    concepts: list[dict[str, Any]],
    by_term: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create the stratified evaluation benchmark.

    The 60 hand-curated rows are preserved and tagged `curated`; additional rows
    are generated with benchmark-only query templates over catalog fields and
    tagged `heldout_template`. Every generated query is excluded from train/val
    candidate pools by exact raw-query matching.
    """
    rows: list[dict[str, Any]] = []
    seen_queries: set[str] = set()
    curated_queries = {row["query"].strip().lower() for row in UNSEEN_EVAL_BENCHMARK}
    for row in UNSEEN_EVAL_BENCHMARK:
        copied = dict(row)
        copied.setdefault("source", "curated")
        q = copied["query"].strip()
        if not q or q.lower() in seen_queries:
            continue
        seen_queries.add(q.lower())
        rows.append(copied)
    task_counts = Counter(r["task"] for r in rows)

    def try_add(row: dict[str, Any], task: str) -> bool:
        q = row["query"].strip()
        if not q or q.lower() in seen_queries or q.lower() in curated_queries:
            return False
        if task_counts[task] >= BENCHMARK_TASK_TARGETS[task]:
            return False
        seen_queries.add(q.lower())
        task_counts[task] += 1
        rows.append(row)
        return True

    concepts_sorted = sorted(concepts, key=lambda c: c["concept_id"])
    by_domain_sorted = {
        d: [c for c in concepts_sorted if c["domain"] == d]
        for d in DOMAINS
    }
    interleaved: list[dict[str, Any]] = []
    for idx in range(max(len(v) for v in by_domain_sorted.values())):
        for d in DOMAINS:
            if idx < len(by_domain_sorted[d]):
                interleaved.append(by_domain_sorted[d][idx])

    # 1:1 coverage: one query for every catalog concept, then extra rounds until target.
    for round_idx in range(len(ONE_TO_ONE_BENCH_TEMPLATES)):
        if task_counts["one_to_one"] >= BENCHMARK_TASK_TARGETS["one_to_one"]:
            break
        for c_idx, c in enumerate(concepts_sorted):
            if task_counts["one_to_one"] >= BENCHMARK_TASK_TARGETS["one_to_one"]:
                break
            template = ONE_TO_ONE_BENCH_TEMPLATES[(c_idx + round_idx) % len(ONE_TO_ONE_BENCH_TEMPLATES)]
            query = template.format(zh=c["chinese_term"])
            negs = [t["concept_id"] for _, t in _confusable_pairs(c, by_term, limit=2)]
            try_add(
                _benchmark_row(
                    query,
                    [c["concept_id"]],
                    "one_to_one",
                    "heldout_template",
                    hard_negative_ids=negs,
                ),
                "one_to_one",
            )

    # Disambiguation: each concept's colloquial phrase in a domain context, with
    # its resolved confusable concept as the hard negative.
    for c_idx, c in enumerate(interleaved):
        if task_counts["disambiguation"] >= BENCHMARK_TASK_TARGETS["disambiguation"]:
            break
        pairs = _confusable_pairs(c, by_term, limit=2)
        if not pairs:
            continue
        phrases = [s for s in c.get("slang", []) if s.strip()] or [c["chinese_term"]]
        if not phrases:
            continue
        for p_idx, (_, neg) in enumerate(pairs):
            if task_counts["disambiguation"] >= BENCHMARK_TASK_TARGETS["disambiguation"]:
                break
            phrase = phrases[(c_idx + p_idx) % len(phrases)]
            template = DISAMBIGUATION_BENCH_TEMPLATES[(c_idx + p_idx) % len(DISAMBIGUATION_BENCH_TEMPLATES)]
            dom = None if neg["domain"] != c["domain"] else c["domain"]
            query = template.format(
                phrase=phrase,
                label=DOMAINS.get(c["domain"], {}).get("label", c["domain"]),
            )
            try_add(
                _benchmark_row(
                    query,
                    [c["concept_id"]],
                    "disambiguation",
                    "heldout_template",
                    domain=dom,
                    hard_negative_ids=[neg["concept_id"]],
                ),
                "disambiguation",
            )

    # One-to-many: vague symptom -> concept plus its resolved related concepts.
    design_domains = [d for d in DOMAINS if d in DESIGN_DOMAINS]
    design_interleaved: list[dict[str, Any]] = []
    for idx in range(max(len(by_domain_sorted[d]) for d in design_domains)):
        for d in design_domains:
            if idx < len(by_domain_sorted[d]):
                design_interleaved.append(by_domain_sorted[d][idx])
    design_concepts = design_interleaved
    for c_idx, c in enumerate(design_concepts):
        if task_counts["one_to_many"] >= BENCHMARK_TASK_TARGETS["one_to_many"]:
            break
        related = _resolve_related_ids(c, by_term, limit=4)
        if not related:
            continue
        phrases = [s for s in c.get("slang", []) if s.strip()] or [c["chinese_term"]]
        for p_idx, phrase in enumerate(phrases[:2]):
            if task_counts["one_to_many"] >= BENCHMARK_TASK_TARGETS["one_to_many"]:
                break
            template = ONE_TO_MANY_BENCH_TEMPLATES[(c_idx + p_idx) % len(ONE_TO_MANY_BENCH_TEMPLATES)]
            query = template.format(
                phrase=phrase,
                label=DOMAINS.get(c["domain"], {}).get("label", c["domain"]),
            )
            try_add(
                _benchmark_row(
                    query,
                    [c["concept_id"], *related],
                    "one_to_many",
                    "heldout_template",
                ),
                "one_to_many",
            )

    # Reverse search: desired-aesthetic phrases plus English search keywords.
    for c_idx, c in enumerate(design_concepts):
        if task_counts["reverse_search"] >= BENCHMARK_TASK_TARGETS["reverse_search"]:
            break
        related = _resolve_related_ids(c, by_term, limit=4)
        if not related:
            continue
        keywords = [k for k in c.get("search_keywords", []) if k.strip()]
        if not keywords:
            continue
        phrases = [s for s in c.get("slang", []) if s.strip()] or [c["chinese_term"]]
        for p_idx, phrase in enumerate(phrases[:2]):
            if task_counts["reverse_search"] >= BENCHMARK_TASK_TARGETS["reverse_search"]:
                break
            template = REVERSE_BENCH_TEMPLATES[(c_idx + p_idx) % len(REVERSE_BENCH_TEMPLATES)]
            query = template.format(
                kw=keywords[(c_idx + p_idx) % len(keywords)],
                phrase=phrase,
            )
            try_add(
                _benchmark_row(
                    query,
                    [c["concept_id"], *related],
                    "reverse_search",
                    "heldout_template",
                    mode="reverse",
                ),
                "reverse_search",
            )

    return rows


def _pick_hard_negatives(
    concept: dict[str, Any],
    by_term: dict[str, dict[str, Any]],
    by_domain: dict[str, list[dict[str, Any]]],
    rng: random.Random,
    k: int = 2,
) -> list[dict[str, Any]]:
    negs: list[dict[str, Any]] = []
    seen = {concept["concept_id"]}
    for cname in concept.get("confusable_terms", []):
        target = by_term.get(cname.lower())
        if target and target["concept_id"] not in seen:
            negs.append(target)
            seen.add(target["concept_id"])
    # Supplement with same-domain siblings (harder than random cross-domain negatives)
    siblings = [c for c in by_domain[concept["domain"]] if c["concept_id"] not in seen]
    rng.shuffle(siblings)
    for sib in siblings:
        if len(negs) >= k:
            break
        negs.append(sib)
        seen.add(sib["concept_id"])
    return negs[:k]


def _generate_candidate_pools(
    concepts: list[dict[str, Any]],
    by_term: dict[str, dict[str, Any]],
    by_domain: dict[str, list[dict[str, Any]]],
    rng: random.Random,
    unseen_queries: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    unseen = {row["query"].strip().lower() for row in UNSEEN_EVAL_BENCHMARK}
    if unseen_queries:
        unseen |= unseen_queries
    pools: dict[str, list[dict[str, Any]]] = {
        "zh_colloquial": [],
        "dev_slang": [],
        "design_description": [],
        "en_alias_abbr": [],
        "confusable_contrast": [],
    }

    def add(category: str, query: str, concept: dict[str, Any], mode: str = "resolve", domain_hint: str | None = None) -> None:
        q = query.strip()
        if not q or q.lower() in unseen:
            return
        hard_negs = _pick_hard_negatives(concept, by_term, by_domain, rng, k=3)
        pools[category].append(
            {
                "query": format_e5_query(q, domain=domain_hint, mode=mode),
                "raw_query": q,
                "positive": format_e5_passage(concept),
                "concept_id": concept["concept_id"],
                "canonical_term": concept["canonical_term"],
                "domain": concept["domain"],
                "category": category,
                "mode": mode,
                "hard_negatives": [format_e5_passage(n) for n in hard_negs],
                "hard_negative_ids": [n["concept_id"] for n in hard_negs],
            }
        )

    for c in concepts:
        zh = c["chinese_term"]
        en = c["canonical_term"]
        dom = c["domain"]
        is_design = dom in {"visual_design", "ui_ux"}

        # 1. zh_colloquial (中文口语 -> 英文标准术语)
        zh_templates = [
            f"{zh}在英文技术交流里一般叫什么？",
            f"我想跟团队讨论{zh}，专业英文术语是什么",
            f"关于{zh}的规范叫法",
            f"怎么用专业术语描述{zh}",
            f"工程师常说的{zh}对应什么概念",
            f"写英文 PR 或设计文档时，{zh}该怎么专业表达",
            f"在{DOMAINS[dom]['label']}语境下，{zh}的标准术语",
            f"向 AI 编程助手提需求时怎么准确说出{zh}",
            f"有没有一个专业词概括{zh}",
            f"中文说的{zh}对应的行业通用英文概念",
            f"用通俗的话说就是{zh}，工程上怎么称呼",
            f"需求里写了{zh}，英文术语应该写什么",
            f"帮我把{zh}翻译成行业标准英文说法",
            f"同事们口中的{zh}正式名称是什么",
            f"有没有标准英文词组来描述{zh}",
            f"在英文简历或项目复盘里，{zh}怎么表达",
            f"把中文概念{zh}映射到英文术语库",
            f"搜索{zh}相关资料应该用哪些英文关键词",
            f"跟海外团队同步时，{zh}对应的术语是",
            f"术语表里把{zh}收录成什么英文词",
        ]
        for t in zh_templates:
            add("zh_colloquial", t, c)
        for alias in c.get("aliases", []):
            if any("\u4e00" <= ch <= "\u9fff" for ch in alias):
                add("zh_colloquial", alias, c)
                add("zh_colloquial", f"{alias}对应的专业英文概念", c)
                add("zh_colloquial", f"想做{alias}，应该搜什么专业术语", c)
                add("zh_colloquial", f"同事说「{alias}」，标准英文说法是什么", c)
                add("zh_colloquial", f"把「{alias}」写进英文文档该用什么术语", c)

        # 2. dev_slang (开发者黑话 -> 标准概念)
        for sl in c.get("slang", []):
            cat = "design_description" if is_design else "dev_slang"
            add(cat, sl, c)
            if not is_design:
                add("dev_slang", f"程序员常说「{sl}」指的是什么专业概念", c)
                add("dev_slang", f"{sl}，专业点怎么表达", c)
                add("dev_slang", f"团队沟通里提到的「{sl}」对应哪个工程术语", c)
                add("dev_slang", f"把「{sl}」翻译成规范的软件工程/AI 术语", c)
                add("dev_slang", f"给 Codex 或 Claude Code 下指令时「{sl}」该用什么词", c)
                add("dev_slang", f"听到同事吐槽「{sl}」，这是哪个规范概念", c)
                add("dev_slang", f"评审记录里写「{sl}」，正式术语怎么说", c)
                add("dev_slang", f"用一个标准术语替换口语「{sl}」", c)
                add("dev_slang", f"「{sl}」对应的工程或架构术语", c)
                add("dev_slang", f"输入「{sl}」，知识库应该召回哪个概念", c)
                add("dev_slang", f"新人问「{sl}」是什么意思，用专业概念解释", c)
            else:
                add("design_description", f"做界面时遇到：{sl}", c)
                add("design_description", f"设计评审说「{sl}」该搜什么专业词", c)
                add("design_description", f"想实现这种效果：{sl}", c, mode="reverse")
                add("design_description", f"用户反馈「{sl}」，对应的 UI/UX 概念是什么", c)
                add("design_description", f"怎么把「{sl}」转化成设计师和 AI 听得懂的专业语言", c, mode="reverse")
                add("design_description", f"界面问题：{sl}，对应的设计概念叫什么", c)
                add("design_description", f"做设计时想解决「{sl}」，专业术语是什么", c)
                add("design_description", f"UX 评审里说「{sl}」，标准英文概念是哪个", c)
                add("design_description", f"把视觉症状「{sl}」翻译成设计术语", c)
                add("design_description", f"用户说「{sl}」，设计师应该搜什么概念", c)
                add("design_description", f"这种「{sl}」的界面问题属于哪个视觉或交互原则", c)
                add("design_description", f"想避免「{sl}」，应该学习哪个设计概念", c)

        # 3. design_description extra visual/UX reverse & symptom descriptions
        if is_design or dom == "frontend_architecture":
            for kw in c.get("search_keywords", []):
                add("design_description" if is_design else "en_alias_abbr", kw, c, mode="reverse" if is_design else "resolve")
            if is_design:
                add("design_description", f"想改善界面的{zh}，应该了解哪些设计概念", c)
                add("design_description", f"如何做出好的{zh}效果，用英文怎么搜参考图", c, mode="reverse")
                add("design_description", f"去 Dribbble 和 Awwwards 找{zh}灵感应该搜什么关键词", c, mode="reverse")

        # 4. en_alias_abbr (英文缩写、别名 -> 标准概念)
        add("en_alias_abbr", en, c)
        add("en_alias_abbr", f"Explain the concept of {en}", c)
        for alias in c.get("aliases", []):
            if not any("\u4e00" <= ch <= "\u9fff" for ch in alias):
                add("en_alias_abbr", alias, c)
                add("en_alias_abbr", f"What is {alias} in {DOMAINS[dom]['label']}?", c)
                add("en_alias_abbr", f"Canonical term for {alias}", c)
                add("en_alias_abbr", f"How do we call {alias} formally?", c)
                add("en_alias_abbr", f"Standard term for {alias}", c)
                add("en_alias_abbr", f"Define {alias} in plain English", c)
                add("en_alias_abbr", f"{alias} meaning in {DOMAINS[dom]['label']}", c)

        # 5. confusable_contrast (相似概念 Hard Negatives 边界对比)
        disamb = c.get("disambiguation", "").strip()
        confusables = c.get("confusable_terms", [])
        for conf in confusables[:2]:
            add("confusable_contrast", f"不是 {conf}，而是强调：{zh}", c, domain_hint=dom)
            add("confusable_contrast", f"区分 {en} 和 {conf}：{c['definition'][:110]}", c, domain_hint=dom)
            add("confusable_contrast", f"容易和 {conf} 搞混，但核心指 {zh} ({en})", c, domain_hint=dom)
            add("confusable_contrast", f"{en} vs {conf}：两者区别是什么", c, domain_hint=dom)
            add("confusable_contrast", f"辨析一下 {en} 与 {conf}", c, domain_hint=dom)
            add("confusable_contrast", f"同样容易混淆：{conf} 和 {en} 的边界在哪", c, domain_hint=dom)
        if disamb:
            add("confusable_contrast", disamb.split(";")[0], c, domain_hint=dom)
            add("confusable_contrast", f"边界辨析：{disamb}", c, domain_hint=dom)

    return pools


def build_datasets(
    concepts_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    total_train: int = 9600,
    seed: int = 42,
    external_queries_path: str | Path | None = None,
    extra_train_queries_path: str | Path | None = None,
    write_eval_benchmark: bool = True,
) -> dict[str, Any]:
    rng = random.Random(seed)
    concepts = load_concepts(concepts_dir, profile="verified")
    out = Path(output_dir) if output_dir else repo_root() / "data" / "training"
    out.mkdir(parents=True, exist_ok=True)

    by_term: dict[str, dict[str, Any]] = {}
    by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAINS}
    for c in concepts:
        by_term[c["canonical_term"].lower()] = c
        for a in c.get("aliases", []):
            by_term.setdefault(a.lower(), c)
        by_domain[c["domain"]].append(c)

    benchmark_rows = build_eval_benchmark(concepts, by_term)
    benchmark_query_set = {row["query"].strip().lower() for row in benchmark_rows}
    pools = _generate_candidate_pools(concepts, by_term, by_domain, rng, unseen_queries=benchmark_query_set)
    synthetic_query_set = {
        r["raw_query"].strip().lower()
        for rows in pools.values()
        for r in rows
    }

    # Deduplicate each pool by (raw_query, concept_id)
    for cat, rows in pools.items():
        seen: set[tuple[str, str]] = set()
        deduped = []
        for r in rows:
            key = (r["raw_query"].lower(), r["concept_id"])
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        rng.shuffle(deduped)
        pools[cat] = deduped

    # Deduplicate raw queries globally across categories so the same phrasing is
    # never assigned to two different positives or split across train and val.
    global_seen_queries: set[str] = set()
    for cat in sorted(pools):
        filtered = []
        for r in pools[cat]:
            key = r["raw_query"].strip().lower()
            if key in global_seen_queries:
                continue
            global_seen_queries.add(key)
            filtered.append(r)
        pools[cat] = filtered

    external_pool: list[dict[str, Any]] = []
    if external_queries_path:
        by_concept_id = {c["concept_id"]: c for c in concepts}
        external_seen: set[str] = set()
        external_rows = [
            json.loads(line)
            for line in Path(external_queries_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in external_rows:
            cid = str(row.get("concept_id", "")).strip()
            concept = by_concept_id.get(cid)
            if not concept:
                continue
            q = str(row.get("query") or row.get("raw_query") or "").strip()
            key = q.lower()
            if (
                not q
                or key in benchmark_query_set
                or key in synthetic_query_set
                or key in external_seen
            ):
                continue
            external_seen.add(key)
            hard_negs = _pick_hard_negatives(concept, by_term, by_domain, rng, k=3)
            external_pool.append(
                {
                    "query": format_e5_query(q, domain=None, mode="resolve"),
                    "raw_query": q,
                    "positive": format_e5_passage(concept),
                    "concept_id": cid,
                    "canonical_term": concept["canonical_term"],
                    "domain": concept["domain"],
                    "category": "stackoverflow_real",
                    "mode": "resolve",
                    "hard_negatives": [format_e5_passage(n) for n in hard_negs],
                    "hard_negative_ids": [n["concept_id"] for n in hard_negs],
                    "source": row.get("source", "stackexchange:stackoverflow"),
                    "source_url": row.get("link"),
                    "label_method": row.get("label_method", "rule_lexical_silver"),
                }
            )
    extra_train: list[dict[str, Any]] = []
    if extra_train_queries_path:
        by_concept_id = {c["concept_id"]: c for c in concepts}
        extra_seen: set[str] = set()
        extra_rows = [
            json.loads(line)
            for line in Path(extra_train_queries_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in extra_rows:
            cid = str(row.get("concept_id", "")).strip()
            concept = by_concept_id.get(cid)
            if not concept:
                continue
            q = str(row.get("query") or row.get("raw_query") or "").strip()
            key = q.lower()
            if (
                not q
                or key in benchmark_query_set
                or key in synthetic_query_set
                or key in extra_seen
            ):
                continue
            extra_seen.add(key)
            hard_negs = _pick_hard_negatives(concept, by_term, by_domain, rng, k=3)
            extra_train.append(
                {
                    "query": format_e5_query(q, domain=None, mode="resolve"),
                    "raw_query": q,
                    "positive": format_e5_passage(concept),
                    "concept_id": cid,
                    "canonical_term": concept["canonical_term"],
                    "domain": concept["domain"],
                    "category": "ai_vague_simulated",
                    "mode": "resolve",
                    "hard_negatives": [format_e5_passage(n) for n in hard_negs],
                    "hard_negative_ids": [n["concept_id"] for n in hard_negs],
                    "source": row.get("source", "ai_simulated"),
                    "source_url": None,
                    "label_method": "ai_seeded_ground_truth",
                }
            )
    rng.shuffle(external_pool)
    external_val: list[dict[str, Any]] = []
    external_train: list[dict[str, Any]] = []
    if external_pool:
        n_external_val = min(len(external_pool), max(1, int(round(len(external_pool) * 0.15))))
        external_val = external_pool[:n_external_val]
        external_train = external_pool[n_external_val:]

    # Split 85/15 per category before proportional sampling so val queries are unseen in train
    val_rows: list[dict[str, Any]] = []
    train_pools: dict[str, list[dict[str, Any]]] = {}
    for cat, rows in pools.items():
        n_val = max(10, int(len(rows) * 0.15))
        val_rows.extend(rows[:n_val])
        train_pools[cat] = rows[n_val:]

    # Exact target ratios: 35% / 25% / 20% / 10% / 10%
    target_ratios = {
        "zh_colloquial": 0.35,
        "dev_slang": 0.25,
        "design_description": 0.20,
        "en_alias_abbr": 0.10,
        "confusable_contrast": 0.10,
    }

    train_rows: list[dict[str, Any]] = []
    for cat, ratio in target_ratios.items():
        want = int(round(total_train * ratio))
        avail = train_pools[cat]
        if not avail:
            raise RuntimeError(f"Empty training pool for category {cat}")
        if len(avail) >= want:
            chosen = avail[:want]
        else:
            # Deterministic balanced oversampling when a pool has fewer unique templates
            chosen = list(avail)
            idx = 0
            while len(chosen) < want:
                chosen.append(avail[idx % len(avail)])
                idx += 1
        train_rows.extend(chosen)
    train_rows.extend(external_train)
    train_rows.extend(extra_train)
    val_rows.extend(external_val)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_raw = {r["raw_query"].strip().lower() for r in train_rows}
    val_raw = {r["raw_query"].strip().lower() for r in val_rows}
    leaked_benchmark = sorted(row["query"] for row in benchmark_rows if row["query"].strip().lower() in train_raw | val_raw)
    if leaked_benchmark:
        raise RuntimeError(f"Benchmark queries leaked into train/val: {leaked_benchmark[:5]}")
    overlap_train_val = train_raw & val_raw
    if overlap_train_val:
        raise RuntimeError(f"Train/val raw query overlap: {sorted(overlap_train_val)[:5]}")

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out / "train.jsonl", train_rows)
    write_jsonl(out / "val.jsonl", val_rows)
    if write_eval_benchmark:
        write_jsonl(out / "eval_benchmark.jsonl", benchmark_rows)

    cat_counts = Counter(r["category"] for r in train_rows)
    benchmark_task_counts = Counter(r["task"] for r in benchmark_rows)
    benchmark_source_counts = Counter(r.get("source", "legacy") for r in benchmark_rows)
    summary = {
        "concepts_count": len(concepts),
        "domains": dict(Counter(c["domain"] for c in concepts)),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "eval_benchmark_count": len(benchmark_rows) if write_eval_benchmark else 0,
        "benchmark_task_counts": dict(sorted(benchmark_task_counts.items())) if write_eval_benchmark else {},
        "benchmark_source_counts": dict(sorted(benchmark_source_counts.items())) if write_eval_benchmark else {},
        "train_unique_raw_queries": len(train_raw),
        "val_unique_raw_queries": len(val_raw),
        "external_train_count": len(external_train),
        "external_val_count": len(external_val),
        "external_concept_coverage": len({r["concept_id"] for r in external_train + external_val}),
        "extra_train_count": len(extra_train),
        "extra_train_concept_coverage": len({r["concept_id"] for r in extra_train}),
        "extra_train_category_counts": dict(sorted(Counter(r["category"] for r in extra_train).items())),
        "train_category_counts": dict(cat_counts),
        "train_category_ratios": {k: round(v / len(train_rows), 4) for k, v in sorted(cat_counts.items())},
        "hard_negative_coverage": round(sum(1 for r in train_rows if r["hard_negatives"]) / len(train_rows), 4),
    }
    (out / "dataset_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DevLex contrastive fine-tuning datasets.")
    parser.add_argument("--concepts-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--total-train", type=int, default=9600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--external-queries",
        default=None,
        help="Optional labeled external query JSONL, e.g. data/external/stackoverflow_labeled.jsonl",
    )
    parser.add_argument(
        "--extra-train-queries",
        default=None,
        help="Optional labeled queries appended entirely to train (e.g. Qwen4 AI vague queries).",
    )
    parser.add_argument(
        "--no-eval-benchmark",
        action="store_false",
        dest="write_eval_benchmark",
        help="Do not write eval_benchmark.jsonl (for v3 where the official eval set is separate).",
    )
    args = parser.parse_args()
    summary = build_datasets(
        args.concepts_dir,
        args.output_dir,
        total_train=args.total_train,
        seed=args.seed,
        external_queries_path=args.external_queries,
        extra_train_queries_path=args.extra_train_queries,
        write_eval_benchmark=args.write_eval_benchmark,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
