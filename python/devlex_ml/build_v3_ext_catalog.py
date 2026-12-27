"""Build the reproducible v3_ext catalog from v3 + human-label extensions.

The v3 baseline (3,000 concepts) stays untouched for benchmark reproducibility.
v3_ext adds high-frequency concepts and aliases proposed by the two DevLex-Real
human annotators, enabling in-taxonomy remapping of their annotations.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import DOMAINS, load_concepts, repo_root

PREFIX_TO_DOMAIN = {
    "ai": "ai_agent",
    "se": "software_engineering",
    "fe": "frontend_architecture",
    "visual": "visual_design",
    "ux": "ui_ux",
    "slang": "community_slang",
}

EXTENSION_ALIASES: dict[str, list[str]] = {
    "ux.wcag": ["WCAG 2.0", "WCAG 2.1", "WCAG guidelines", "wcag_2_0", "wcag_guidelines"],
    "ux.focus_state": ["focus_visible", "focus-visible", "focus visible", "focus indicator"],
    "fe.hooks": ["use_effect", "useEffect", "use effect", "React Hooks", "react hooks"],
    "fe.responsive_images": ["responsive_image", "responsive image"],
    "ai.context_window": ["token_limit", "token limit", "token limits", "max tokens"],
    "ai.tool_calling": [
        "function_calling",
        "function calling",
        "function_call",
        "function call",
    ],
    "ai.vector_database": ["chroma_db", "chroma db", "chromadb", "chroma"],
    "se.environment": ["environment_variables", "environment variables", "env vars"],
    "se.caching": ["cache"],
    "fe.git": [
        "git_reset",
        "git reset",
        "git_fetch",
        "git fetch",
        "git_rebase",
        "git rebase",
        "git_revert",
        "git revert",
        "git_checkout",
        "git checkout",
        "git_rm_cached",
        "git rm cached",
        "git_credential_helper",
        "git credential helper",
        "git_credential_caching",
        "git credential caching",
    ],
}

NEW_CONCEPTS: list[dict[str, Any]] = [
    {
        "concept_id": "se.http_caching",
        "canonical_term": "HTTP Caching",
        "chinese_term": "HTTP 缓存",
        "concept_type": "architecture_pattern",
        "aliases": ["http_cache", "http cache", "http_caching", "HTTP cache"],
        "definition": "Caching of HTTP responses according to cache-control directives, freshness, and validators.",
    },
    {
        "concept_id": "se.cache_control",
        "canonical_term": "Cache Control",
        "chinese_term": "缓存控制",
        "concept_type": "protocol_mechanism",
        "aliases": [
            "cache_control_headers",
            "http_cache_control",
            "cache control",
            "cache-control",
            "http cache control",
        ],
        "definition": "HTTP headers and directives that govern whether and how responses may be cached.",
    },
    {
        "concept_id": "ai.langchain",
        "canonical_term": "LangChain",
        "chinese_term": "LangChain 框架",
        "concept_type": "framework",
        "aliases": ["langchain framework", "lang chain"],
        "definition": "A framework for composing applications built on large language models, tools, prompts, and retrievers.",
    },
    {
        "concept_id": "se.browser_cache",
        "canonical_term": "Browser Cache",
        "chinese_term": "浏览器缓存",
        "concept_type": "browser_mechanism",
        "aliases": ["browser_caching", "browser caching"],
        "definition": "Client-side HTTP cache used by browsers to store and reuse web resources.",
    },
    {
        "concept_id": "se.cache_busting",
        "canonical_term": "Cache Busting",
        "chinese_term": "缓存失效刷新",
        "concept_type": "build_technique",
        "aliases": ["cache_busting", "cache busting", "cache-busting"],
        "definition": "A technique for forcing browsers or proxies to fetch a new version of a cached asset, often via file hashes or query strings.",
    },
    {
        "concept_id": "se.cache_invalidation",
        "canonical_term": "Cache Invalidation",
        "chinese_term": "缓存失效",
        "concept_type": "caching_mechanism",
        "aliases": ["cache_invalidation", "cache invalidation"],
        "definition": "The process of removing or updating cached data when the underlying source changes.",
    },
    {
        "concept_id": "se.lru_cache",
        "canonical_term": "LRU Cache",
        "chinese_term": "LRU 缓存",
        "concept_type": "data_structure",
        "aliases": ["lru_cache", "LRU caching", "lru caching", "least recently used cache"],
        "definition": "A cache that evicts the least recently used entries when capacity is exceeded.",
    },
    {
        "concept_id": "se.image_caching",
        "canonical_term": "Image Caching",
        "chinese_term": "图片缓存",
        "concept_type": "caching_mechanism",
        "aliases": ["image_cache", "image cache", "image caching"],
        "definition": "Caching of image assets or decoded images to reduce loading and processing cost.",
    },
    {
        "concept_id": "se.database_per_service",
        "canonical_term": "Database per Service",
        "chinese_term": "每服务独立数据库",
        "concept_type": "architecture_pattern",
        "aliases": ["database_per_service", "database per service"],
        "definition": "A microservice data ownership pattern in which each service owns and accesses its own database.",
    },
    {
        "concept_id": "se.private_method_testing",
        "canonical_term": "Private Method Testing",
        "chinese_term": "私有方法测试",
        "concept_type": "testing_practice",
        "aliases": ["private_method_testing", "testing private methods"],
        "definition": "Testing internal or private methods, typically via reflection, package-private access, or refactoring toward testable public behavior.",
    },
    {
        "concept_id": "se.in_memory_cache",
        "canonical_term": "In-Memory Cache",
        "chinese_term": "内存缓存",
        "concept_type": "caching_mechanism",
        "aliases": ["in_memory_cache", "in-memory caching", "in memory caching", "memory cache"],
        "definition": "A cache stored in application or process memory for low-latency data access.",
    },
    {
        "concept_id": "se.refactoring_tools",
        "canonical_term": "Refactoring Tools",
        "chinese_term": "重构工具",
        "concept_type": "developer_tool",
        "aliases": ["refactoring_tool", "refactoring tool", "refactoring tools"],
        "definition": "Software tools that automate behavior-preserving code transformations such as rename, extract, and inline.",
    },
    {
        "concept_id": "se.data_consistency",
        "canonical_term": "Data Consistency",
        "chinese_term": "数据一致性",
        "concept_type": "data_property",
        "aliases": ["data_consistency", "data consistency"],
        "definition": "Ensuring data remains valid and consistent across reads, writes, replicas, and services.",
    },
    {
        "concept_id": "ux.semantic_html",
        "canonical_term": "Semantic HTML",
        "chinese_term": "语义化 HTML",
        "concept_type": "accessibility_practice",
        "aliases": ["semantic_html", "semantic markup", "semantic html"],
        "definition": "Using HTML elements according to their meaning and structure to improve accessibility, maintainability, and machine readability.",
    },
    {
        "concept_id": "se.abstract_factory",
        "canonical_term": "Abstract Factory",
        "chinese_term": "抽象工厂模式",
        "concept_type": "design_pattern",
        "aliases": [
            "abstract_factory_pattern",
            "abstract factory pattern",
            "abstract factory",
            "abstract factory design pattern",
        ],
        "definition": "A creational design pattern that provides an interface for creating families of related objects without specifying concrete classes.",
    },
    {
        "concept_id": "se.ttl_cache",
        "canonical_term": "TTL Cache",
        "chinese_term": "TTL 缓存",
        "concept_type": "caching_mechanism",
        "aliases": ["ttl_cache", "ttl caching", "time-to-live cache"],
        "definition": "A cache whose entries expire after a configured time-to-live interval.",
    },
    {
        "concept_id": "se.redis",
        "canonical_term": "Redis",
        "chinese_term": "Redis 数据库",
        "concept_type": "data_store",
        "aliases": ["redis cache", "redis database", "redis"],
        "definition": "An in-memory key-value data store commonly used for caching, queues, and low-latency state.",
    },
    {
        "concept_id": "se.distributed_transaction",
        "canonical_term": "Distributed Transaction",
        "chinese_term": "分布式事务",
        "concept_type": "architecture_pattern",
        "aliases": ["distributed_transaction", "distributed transactions", "distributed transaction"],
        "definition": "A transaction spanning multiple services, databases, or resources that must preserve consistency guarantees, often via two-phase commit or sagas.",
    },
    {
        "concept_id": "se.cache_line",
        "canonical_term": "Cache Line",
        "chinese_term": "缓存行",
        "concept_type": "computer_architecture",
        "aliases": ["cache_line", "cacheline", "cache line"],
        "definition": "The fixed-size block transferred between memory and CPU cache.",
    },
    {
        "concept_id": "se.query_cache",
        "canonical_term": "Query Cache",
        "chinese_term": "查询缓存",
        "concept_type": "caching_mechanism",
        "aliases": ["query_cache", "query caching", "query cache"],
        "definition": "A cache storing results of repeated database or application queries.",
    },
    {
        "concept_id": "se.microservice_authentication",
        "canonical_term": "Microservice Authentication",
        "chinese_term": "微服务认证",
        "concept_type": "security_practice",
        "aliases": [
            "microservice_authentication",
            "microservice auth",
            "service-to-service authentication",
        ],
        "definition": "Verifying the identity of callers and services in a microservice architecture, including service-to-service authentication.",
    },
    {
        "concept_id": "se.disk_cache",
        "canonical_term": "Disk Cache",
        "chinese_term": "磁盘缓存",
        "concept_type": "caching_mechanism",
        "aliases": ["disk_cache", "disk caching", "file cache"],
        "definition": "Caching data on persistent disk storage to avoid repeated expensive reads or computations.",
    },
    {
        "concept_id": "se.shared_database",
        "canonical_term": "Shared Database",
        "chinese_term": "共享数据库",
        "concept_type": "architecture_pattern",
        "aliases": ["shared_database", "shared database pattern", "shared db"],
        "definition": "An integration or deployment pattern where multiple services or modules share the same database schema.",
    },
    {
        "concept_id": "se.microservice_versioning",
        "canonical_term": "Microservice Versioning",
        "chinese_term": "微服务版本管理",
        "concept_type": "engineering_practice",
        "aliases": ["microservice_versioning", "microservice versioning", "api versioning"],
        "definition": "Managing independent versions and compatibility of microservices and their APIs.",
    },
    {
        "concept_id": "visual.background_image",
        "canonical_term": "Background Image",
        "chinese_term": "背景图",
        "concept_type": "visual_element",
        "aliases": ["background_image", "background-image", "background image", "bg image"],
        "definition": "An image rendered behind the content of an element or page.",
    },
    {
        "concept_id": "visual.css_gradient",
        "canonical_term": "CSS Gradient",
        "chinese_term": "CSS 渐变",
        "concept_type": "visual_element",
        "aliases": ["css_gradient", "css gradients", "gradient background", "css gradient"],
        "definition": "A CSS-generated smooth transition between two or more colors used as a background or decorative fill.",
    },
    {
        "concept_id": "se.mockito",
        "canonical_term": "Mockito",
        "chinese_term": "Mockito 测试框架",
        "concept_type": "testing_tool",
        "aliases": ["mockito framework", "mockito"],
        "definition": "A Java mocking framework used to create test doubles and verify interactions in unit tests.",
    },
    {
        "concept_id": "se.stubbing",
        "canonical_term": "Stubbing",
        "chinese_term": "桩替换",
        "concept_type": "testing_practice",
        "aliases": ["stub method", "mockito_stubbing", "mockito stubbing", "stubbing"],
        "definition": "Configuring a test double to return specific responses or behaviors instead of executing real code.",
    },
]


def build_v3_ext_catalog(
    source_dir: str | Path | None = None,
    target_dir: str | Path | None = None,
) -> dict[str, Any]:
    root = repo_root()
    src = Path(source_dir) if source_dir else root / "data" / "concepts_v3"
    dst = Path(target_dir) if target_dir else root / "data" / "concepts_v3_ext"
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.json"))
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for path in files:
        rows = json.loads(path.read_text(encoding="utf-8"))
        by_domain[path.stem] = rows
    by_id = {str(c["concept_id"]): c for rows in by_domain.values() for c in rows}
    applied_aliases = 0
    for cid, extra_aliases in EXTENSION_ALIASES.items():
        concept = by_id.get(cid)
        if concept is None:
            raise ValueError(f"Alias target concept not found in v3: {cid}")
        existing = [str(x).strip() for x in concept.get("aliases") or []]
        seen = {x.lower() for x in existing}
        for alias in extra_aliases:
            if alias.strip().lower() not in seen:
                existing.append(alias.strip())
                seen.add(alias.strip().lower())
                applied_aliases += 1
        concept["aliases"] = existing
    added_concepts: list[str] = []
    for spec in NEW_CONCEPTS:
        cid = str(spec["concept_id"])
        if cid in by_id:
            raise ValueError(f"Extension concept already exists in v3: {cid}")
        prefix = cid.split(".", 1)[0]
        domain = PREFIX_TO_DOMAIN.get(prefix)
        if domain is None or domain not in DOMAINS:
            raise ValueError(f"Cannot infer domain for extension concept: {cid}")
        item: dict[str, Any] = {
            "concept_id": cid,
            "canonical_term": spec["canonical_term"],
            "chinese_term": spec["chinese_term"],
            "domain": domain,
            "priority": "P1",
            "concept_type": spec.get("concept_type", "extended_concept"),
            "register": "formal_standard",
            "aliases": spec.get("aliases", []),
            "slang": [],
            "slang_records": [],
            "definition": spec["definition"],
            "related_terms": [],
            "confusable_terms": [],
            "disambiguation": "",
            "search_keywords": spec.get("aliases", [])[:6],
            "source": ["DevLex-Real human annotation v3.1"],
            "status": "human_annotation_extension",
        }
        by_domain[domain].append(item)
        by_id[cid] = item
        added_concepts.append(cid)
    for domain, rows in by_domain.items():
        (dst / f"{domain}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    validated = load_concepts(dst)
    manifest = {
        "catalog_version": "v3_ext",
        "base_catalog": str(src),
        "target_catalog": str(dst),
        "base_concepts": len(validated) - len(added_concepts),
        "extension_concepts_added": len(added_concepts),
        "aliases_added": applied_aliases,
        "total_concepts": len(validated),
        "domains": dict(Counter(c["domain"] for c in validated)),
        "extension_ids": added_concepts,
        "rationale": "high-frequency out-of-taxonomy labels from DevLex-Real dual annotation",
    }
    manifest_path = root / "data" / "concepts_v3_ext_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    manifest = build_v3_ext_catalog()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
