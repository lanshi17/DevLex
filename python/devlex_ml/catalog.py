"""Load and validate the 6-domain DevLex concept catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DOMAINS: dict[str, dict[str, str]] = {
    "ai_agent": {"label": "AI / Agent Engineering", "priority": "P0"},
    "software_engineering": {"label": "Software Engineering", "priority": "P0"},
    "frontend_architecture": {"label": "Frontend / Architecture", "priority": "P0"},
    "visual_design": {"label": "Visual Design", "priority": "P1"},
    "ui_ux": {"label": "UI / UX Design", "priority": "P1"},
    "community_slang": {"label": "Developer Community Slang", "priority": "P1"},
}

MODEL_TIERS: dict[str, dict[str, str]] = {
    "budget": {
        "label": "Budget",
        "embedding": "Qwen/Qwen3-Embedding-0.6B",
        "adapter": "lanshi/devlex-qwen3-emb-0.6b-lora",
        "reranker": "Qwen/Qwen3-Reranker-0.6B",
    },
    "balanced": {
        "label": "Best value",
        "embedding": "Qwen/Qwen3-Embedding-4B",
        "adapter": "lanshi/devlex-qwen3-emb-4b-lora",
        "reranker": "Qwen/Qwen3-Reranker-0.6B",
    },
    "quality": {
        "label": "Highest quality (default)",
        "embedding": "nvidia/Nemotron-3-Embed-8B-BF16",
        "adapter": "lanshi/devlex-v3-nemotron-3-embed-8b-lora",
        "reranker": "Qwen/Qwen3-Reranker-0.6B",
    },
}
DEFAULT_MODEL_TIER = "quality"
DEFAULT_EMBEDDING_MODEL = MODEL_TIERS[DEFAULT_MODEL_TIER]["embedding"]
DEFAULT_RERANKER_MODEL = MODEL_TIERS[DEFAULT_MODEL_TIER]["reranker"]
DEFAULT_ADAPTER_REPO = MODEL_TIERS[DEFAULT_MODEL_TIER]["adapter"]

CATALOG_PROFILES: dict[str, str] = {
    "verified": "data/concepts",
    "v3": "data/concepts_v3",
    "v3_ext": "data/concepts_v3_ext",
}
DEFAULT_CATALOG_PROFILE = "v3"
DEFAULT_CONCEPTS_DIR = CATALOG_PROFILES[DEFAULT_CATALOG_PROFILE]

REGISTERS = {
    "formal_standard",
    "industry_common",
    "community_slang",
    "emerging_concept",
    "ephemeral_meme",
}

REQUIRED_FIELDS = (
    "concept_id",
    "canonical_term",
    "chinese_term",
    "domain",
    "concept_type",
    "aliases",
    "slang",
    "definition",
    "related_terms",
    "confusable_terms",
    "source",
    "status",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_concepts_dir(
    concepts_dir: str | Path | None = None,
    profile: str | None = None,
) -> Path:
    """Resolve a concept catalog directory.

    Explicit ``concepts_dir`` wins; ``profile`` selects the verified 300-entry
    catalog or the v3 3,000-entry candidate catalog.
    """
    if concepts_dir:
        return Path(concepts_dir)
    selected = profile or DEFAULT_CATALOG_PROFILE
    if selected not in CATALOG_PROFILES:
        raise ValueError(
            f"Unknown catalog profile {selected!r}; expected one of {sorted(CATALOG_PROFILES)}"
        )
    return repo_root() / CATALOG_PROFILES[selected]


def resolve_adapter_source(adapter: str | Path | None) -> str | None:
    """Normalize a local adapter path or preserve a Hugging Face repo id."""
    if adapter is None:
        return None
    raw = str(adapter).strip()
    if not raw:
        return None
    path = Path(raw)
    if path.exists():
        return str(path.resolve())
    return raw


def source_list(value: Any) -> list[str]:
    """Accept either a single provenance string or a list of source strings."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return []


def load_concepts(
    concepts_dir: str | Path | None = None,
    *,
    profile: str | None = None,
) -> list[dict[str, Any]]:
    directory = resolve_concepts_dir(concepts_dir, profile=profile)
    if not directory.is_dir():
        raise FileNotFoundError(f"Concepts directory not found: {directory}")

    concepts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in sorted(directory.glob("*.json")):
        items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError(f"{path} must contain a JSON list of concepts")
        for idx, item in enumerate(items):
            for field in REQUIRED_FIELDS:
                if field not in item:
                    raise ValueError(f"{path}[{idx}] missing required field {field!r}")
            cid = str(item["concept_id"]).strip()
            if not cid or cid in seen_ids:
                raise ValueError(f"Invalid or duplicate concept_id {cid!r} in {path}")
            seen_ids.add(cid)
            if item["domain"] not in DOMAINS:
                raise ValueError(f"{cid}: unknown domain {item['domain']!r}")
            reg = item.get("register", "formal_standard")
            if reg not in REGISTERS:
                raise ValueError(f"{cid}: unknown register {reg!r}")
            for rec in item.get("slang_records", []):
                if rec.get("register") not in REGISTERS:
                    raise ValueError(f"{cid}: unknown slang register {rec.get('register')!r}")
            concepts.append(item)
    return concepts


def detect_model_family(model_name_or_path: str) -> str:
    """Detect embedding model family (`qwen3`, `nemotron`, `bge`, or `e5`)."""
    low = str(model_name_or_path).lower()
    p = Path(model_name_or_path)
    if p.is_dir() and (p / "config.json").is_file():
        try:
            cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
            mtype = str(cfg.get("model_type", "")).lower()
            if "qwen" in mtype:
                return "qwen3"
            if "ministral" in mtype or "nemotron" in mtype:
                return "nemotron"
        except Exception:
            pass
    if "qwen" in low or "harrier" in low:
        return "qwen3"
    if "nemotron" in low or "ministral" in low:
        return "nemotron"
    if "bge" in low:
        return "bge"
    return "e5"


def format_passage_for_model(concept: dict[str, Any], family: str = "e5") -> str:
    """Format canonical concept passage for the target embedding model family."""
    domain_label = DOMAINS.get(concept["domain"], {}).get("label", concept["domain"])
    aliases = ", ".join(concept.get("aliases", []))
    slang = ", ".join(concept.get("slang", [])[:4])
    related = ", ".join(concept.get("related_terms", []))
    keywords = ", ".join(concept.get("search_keywords", []))
    parts = [
        f"{concept['canonical_term']} ({concept['chinese_term']})",
        f"Domain: {domain_label} | Type: {concept['concept_type']}",
        f"Definition: {concept['definition']}",
    ]
    if aliases:
        parts.append(f"Aliases: {aliases}")
    if slang:
        parts.append(f"Jargon: {slang}")
    if related:
        parts.append(f"Related: {related}")
    if keywords:
        parts.append(f"Search keywords: {keywords}")
    body = " | ".join(parts)
    if family in {"e5", "nemotron"}:
        return "passage: " + body
    return body


def format_query_for_model(
    query: str,
    domain: str | None = None,
    mode: str = "resolve",
    family: str = "e5",
) -> str:
    """Format user query with model-family-appropriate prompt / instruction."""
    q = query.strip()
    dom_label = DOMAINS[domain]["label"] if (domain and domain in DOMAINS) else None
    if family == "qwen3":
        if mode == "reverse":
            task = (
                "Given a desired visual aesthetic, user experience, or product capability, "
                "retrieve matching canonical design or engineering concepts and English search keywords"
            )
        else:
            task = (
                "Given developer jargon, colloquial Chinese/English expression, or a UI/UX symptom, "
                "retrieve the canonical engineering or design concept"
            )
        if dom_label:
            task += f" in the {dom_label} domain"
        return f"Instruct: {task}\nQuery:{q}"
    if family == "bge":
        if mode == "reverse":
            return f"Reverse terminology search ({dom_label or 'all domains'}): {q}"
        return f"[{dom_label}] {q}" if dom_label else q
    if family == "nemotron":
        return f"query: {q}"
    # Default: multilingual-e5
    if mode == "reverse":
        prefix = f"reverse terminology search ({dom_label}): " if dom_label else "reverse terminology search: "
        return f"query: {prefix}{q}"
    if dom_label:
        return f"query: [{dom_label}] {q}"
    return f"query: {q}"


def format_e5_passage(concept: dict[str, Any]) -> str:
    """Canonical passage text for multilingual-e5-small embedding."""
    return format_passage_for_model(concept, family="e5")


def format_e5_query(query: str, domain: str | None = None, mode: str = "resolve") -> str:
    """Format a user query with E5 query prefix and optional domain/mode hint."""
    return format_query_for_model(query, domain=domain, mode=mode, family="e5")
