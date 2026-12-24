"""Collect external terminology datasets for DevLex from public open channels.

Channels:
  - Wikidata (CC0-1.0): entity search, labels, aliases, descriptions, sitelinks.
  - Wikipedia (CC BY-SA 4.0): intro extracts for matched en/zh articles.
  - Wiktionary (CC BY-SA 4.0): exact-title dictionary extracts (en/zh).
  - MDN Web Docs Glossary (CC-BY-SA 2.5): definitions for matched web terms.
  - do-community/developer-glossary (MIT): parsed term markdown entries.
  - setube/github-chinese glossary (MIT): en/zh GitHub terminology pairs.
  - microsoft/Microsoft-AI-Decision-Framework glossary (MIT): AI term definitions.
  - Stack Exchange API / Stack Overflow (CC BY-SA 4.0): real developer question titles.

All rows are written as JSONL with source, URL, license, and provenance fields.
This script intentionally does not mutate `data/concepts/` or `data/training/`:
external rows are candidates for review and later controlled merging.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import io
import json
import re
import subprocess
import tarfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from devlex_ml.catalog import load_concepts, repo_root

USER_AGENT = "DevLexExternalDataCollector/0.2 (+https://github.com/lanshi17/DevLex)"
REQUEST_PAUSE_SECONDS = 0.05
WD_API = "https://www.wikidata.org/w/api.php"
GITHUB_API = "https://api.github.com"
STACKEXCHANGE_API = "https://api.stackexchange.com/2.3"

MDN_EXTRA_SLUGS: dict[str, list[str]] = {
    "fe.accessibility": ["accessibility"],
    "fe.lazy_loading": ["lazy_load"],
    "fe.pwa": ["progressive_web_apps"],
    "fe.responsive_design": ["responsive_web_design"],
    "fe.state_machines": ["state_machine"],
    "visual.grid_system": ["grid"],
}

TAG_DOMAINS: dict[str, list[str]] = {
    "machine-learning": ["ai_agent"],
    "nlp": ["ai_agent"],
    "large-language-model": ["ai_agent"],
    "langchain": ["ai_agent"],
    "openai-api": ["ai_agent"],
    "python": ["software_engineering"],
    "git": ["software_engineering"],
    "unit-testing": ["software_engineering"],
    "continuous-integration": ["software_engineering"],
    "microservices": ["software_engineering"],
    "design-patterns": ["software_engineering"],
    "architecture": ["software_engineering"],
    "refactoring": ["software_engineering"],
    "code-review": ["software_engineering"],
    "caching": ["software_engineering"],
    "javascript": ["frontend_architecture"],
    "typescript": ["frontend_architecture"],
    "reactjs": ["frontend_architecture"],
    "html": ["frontend_architecture"],
    "web-components": ["frontend_architecture"],
    "performance": ["frontend_architecture"],
    "css": ["frontend_architecture", "visual_design"],
    "flexbox": ["visual_design"],
    "css-grid": ["visual_design"],
    "accessibility": ["frontend_architecture", "ui_ux"],
    "wcag": ["ui_ux"],
    "ux": ["ui_ux"],
    "ui": ["ui_ux"],
    "user-experience": ["ui_ux"],
    "design-system": ["ui_ux", "frontend_architecture"],
}

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ai_agent": (
        "artificial intelligence",
        "machine learning",
        "language model",
        "neural",
        "deep learning",
        "computing",
        "computer",
        "software",
        "algorithm",
        "data",
        "agent",
        "prompt",
        "retrieval",
        "embedding",
        "vector",
        "llm",
        "transformer",
        "inference",
        "token",
        "chatbot",
        "generative",
        "人工智能",
        "机器学习",
        "大语言模型",
        "神经网络",
        "深度学习",
        "计算机",
        "软件",
        "编程",
        "算法",
        "数据",
        "模型",
        "智能体",
        "检索",
        "向量",
        "嵌入",
    ),
    "software_engineering": (
        "software",
        "programming",
        "computer",
        "computing",
        "source code",
        "code",
        "development",
        "architecture",
        "algorithm",
        "data structure",
        "testing",
        "version control",
        "application",
        "operating system",
        "compiler",
        "database",
        "distributed",
        "network",
        "security",
        "api",
        "git",
        "repository",
        "deployment",
        "refactor",
        "methodology",
        "计算机",
        "软件",
        "编程",
        "算法",
        "数据结构",
        "测试",
        "版本控制",
        "架构",
        "数据库",
        "网络",
        "安全",
        "开发",
        "程序",
        "系统",
    ),
    "frontend_architecture": (
        "web",
        "html",
        "css",
        "javascript",
        "typescript",
        "browser",
        "frontend",
        "front-end",
        "user interface",
        "software",
        "computing",
        "internet",
        "programming",
        "application",
        "page",
        "dom",
        "component",
        "accessibility",
        "responsive",
        "http",
        "网页",
        "前端",
        "浏览器",
        "样式",
        "编程",
        "开发",
        "组件",
        "无障碍",
        "响应式",
    ),
    "visual_design": (
        "design",
        "visual",
        "art",
        "graphic",
        "typography",
        "color",
        "colour",
        "aesthetic",
        "style",
        "branding",
        "logo",
        "layout",
        "illustration",
        "icon",
        "motion",
        "animation",
        "photograph",
        "font",
        "typeface",
        "设计",
        "视觉",
        "艺术",
        "图形",
        "排版",
        "色彩",
        "颜色",
        "字体",
        "插画",
        "图标",
        "动画",
        "品牌",
        "标志",
        "布局",
    ),
    "ui_ux": (
        "user interface",
        "user experience",
        "usability",
        "interaction",
        "design",
        "accessibility",
        "human-computer",
        "human–computer",
        "user",
        "website",
        "web",
        "application",
        "navigation",
        "onboarding",
        "用户界面",
        "用户体验",
        "可用性",
        "交互",
        "设计",
        "无障碍",
        "导航",
        "界面",
    ),
    "community_slang": (
        "slang",
        "jargon",
        "idiom",
        "software",
        "programming",
        "internet",
        "meme",
        "culture",
        "developer",
        "computing",
        "term",
        "phrase",
        "expression",
        "俚语",
        "行话",
        "黑话",
        "网络用语",
        "开发",
        "程序员",
        "软件",
    ),
}


class FetchError(RuntimeError):
    pass


def _request(url: str, *, timeout: int = 30, retries: int = 4) -> bytes:
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json,text/markdown,text/plain,*/*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in {429, 500, 502, 503, 504} and attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            body = exc.read()[:300].decode("utf-8", errors="replace")
            raise FetchError(f"HTTP {exc.code} for {url}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            try:
                proc = subprocess.run(
                    ["curl", "-fsSL", "--max-time", str(timeout), "-A", USER_AGENT, url],
                    capture_output=True,
                    timeout=timeout + 10,
                    check=False,
                )
                if proc.returncode == 0:
                    return proc.stdout
            except (OSError, subprocess.SubprocessError):
                pass
            raise FetchError(f"network error for {url}: {exc}") from exc
    raise FetchError(f"exhausted retries for {url}")


def fetch_json(url: str, params: dict[str, Any] | None = None, *, timeout: int = 30) -> Any:
    if params:
        clean = {k: v for k, v in params.items() if v is not None}
        url = f"{url}?{urllib.parse.urlencode(clean)}"
    raw = _request(url, timeout=timeout)
    return json.loads(raw.decode("utf-8"))


def fetch_text(url: str, *, timeout: int = 30) -> str:
    return _request(url, timeout=timeout).decode("utf-8", errors="replace")


def norm_key(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    return re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)


def _contains_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _chunks(items: Iterable[Any], size: int) -> list[list[Any]]:
    seq = list(items)
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def _clean_markdown(text: str) -> str:
    text = re.sub(
        r"\{\{[^{}]*\}\}",
        lambda m: (
            re.findall(r'"([^"]*)"', m.group(0))[-1]
            if re.findall(r'"([^"]*)"', m.group(0))
            else ""
        ),
        text,
    )
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[*_]{1,2}", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) != 3:
        return {}, text
    fields: dict[str, str] = {}
    for line in parts[1].splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip().strip("'\"")
    return fields, parts[2].lstrip()


def first_markdown_paragraph(body: str) -> str:
    for block in re.split(r"\n\s*\n", body):
        block = block.strip()
        if not block or block.startswith(("#", "```", ">", "- ", "* ", "|")):
            continue
        clean = _clean_markdown(block)
        if clean:
            return clean[:1500]
    return ""


def build_concept_term_index(concepts: list[dict[str, Any]]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for c in concepts:
        for term in [c["canonical_term"], c["chinese_term"], *c.get("aliases", [])]:
            for variant in re.split(r"\s*/\s*|\s*,\s*", str(term)):
                key = norm_key(variant)
                if key:
                    index[key].add(c["concept_id"])
    return index


def match_concept_ids(terms: Iterable[str], index: dict[str, set[str]]) -> list[str]:
    found: set[str] = set()
    for term in terms:
        for variant in re.split(r"\s*/\s*|\s*,\s*", str(term)):
            found.update(index.get(norm_key(variant), set()))
    return sorted(found)


def _wikidata_search_one(term: str, language: str) -> list[dict[str, Any]]:
    time.sleep(0.02)
    try:
        data = fetch_json(
            WD_API,
            {
                "action": "wbsearchentities",
                "search": term,
                "language": language,
                "uselang": language,
                "type": "item",
                "limit": 5,
                "format": "json",
            },
            timeout=25,
        )
        results = data.get("search", [])
    except FetchError:
        results = []
    return results


def _pick_wikidata_match(
    term: str,
    language: str,
    domain: str,
    cache: dict[tuple[str, str], list[dict[str, Any]]],
) -> tuple[dict[str, Any], str, str] | None:
    target = norm_key(term)
    if not target:
        return None
    bad_description_terms = (
        "scientific article",
        "scholarly article",
        "academic paper",
        "research paper",
        "article published",
        "eastercon",
        "taxon",
        "species",
        "genus",
        "municipality",
        "city",
        "river",
        "mountain",
        "airport",
        "given name",
        "family name",
        "surname",
        "album",
        "song",
        "film",
    )
    for result in cache.get((term.strip().lower(), language), []):
        description = str(result.get("description", "")).lower()
        if not description or not any(k in description for k in DOMAIN_KEYWORDS[domain]):
            continue
        if any(bad in description for bad in bad_description_terms):
            continue
        if norm_key(result.get("label", "")) == target:
            return result, term, "label_exact"
    return None


def collect_wikidata(concepts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    concept_terms: dict[str, list[tuple[str, str]]] = {}
    query_set: set[tuple[str, str]] = set()
    for c in concepts:
        english_terms = [c["canonical_term"]]
        english_terms.extend(p.strip() for p in re.split(r"\s*/\s*", c["canonical_term"]) if p.strip())
        terms: list[tuple[str, str]] = []
        seen: set[str] = set()
        for term in english_terms:
            k = term.lower()
            if k not in seen:
                seen.add(k)
                terms.append((term, "en"))
            if len(terms) >= 3:
                break
        if c["chinese_term"].strip() and c["chinese_term"].lower() not in seen:
            terms.append((c["chinese_term"].strip(), "zh"))
        concept_terms[c["concept_id"]] = terms
        for term, lang in terms:
            query_set.add((term.strip().lower(), lang))

    search_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    queries = sorted(query_set)
    print(f"[wikidata] searching {len(queries)} unique term/language queries...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(_wikidata_search_one, term, lang): (term, lang)
            for term, lang in queries
        }
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            key = futures[future]
            try:
                search_cache[key] = future.result()
            except Exception:
                search_cache[key] = []
            if done % 100 == 0 or done == len(queries):
                print(f"[wikidata] search progress {done}/{len(queries)}", flush=True)

    matches: dict[str, dict[str, Any]] = {}
    for c in concepts:
        picked = None
        for term, lang in concept_terms[c["concept_id"]]:
            picked = _pick_wikidata_match(term, lang, c["domain"], search_cache)
            if picked:
                break
        if picked:
            result, used_term, match_type = picked
            matches[c["concept_id"]] = {
                "concept_id": c["concept_id"],
                "wikidata_id": result["id"],
                "matched_term": used_term,
                "match_type": match_type,
                "search_label": result.get("label", ""),
                "search_description": result.get("description", ""),
            }

    qid_to_concept_ids: dict[str, list[str]] = defaultdict(list)
    for cid, match in matches.items():
        qid_to_concept_ids[match["wikidata_id"]].append(cid)
    rows: list[dict[str, Any]] = []
    print(f"[wikidata] fetching entities for {len(qid_to_concept_ids)} matched QIDs", flush=True)
    for batch in _chunks(sorted(qid_to_concept_ids), 50):
        time.sleep(REQUEST_PAUSE_SECONDS)
        data = fetch_json(
            WD_API,
            {
                "action": "wbgetentities",
                "ids": "|".join(batch),
                "props": "labels|aliases|descriptions|sitelinks",
                "languages": "en|zh",
                "sitefilter": "enwiki|zhwiki",
                "format": "json",
            },
            timeout=40,
        )
        entities = data.get("entities", {})
        for qid in batch:
            entity = entities.get(qid) or {}
            labels = {
                lang: item["value"]
                for lang, item in (entity.get("labels") or {}).items()
                if isinstance(item, dict) and item.get("value")
            }
            aliases = {
                lang: [a["value"] for a in items if isinstance(a, dict) and a.get("value")]
                for lang, items in (entity.get("aliases") or {}).items()
                if isinstance(items, list)
            }
            descriptions = {
                lang: item["value"]
                for lang, item in (entity.get("descriptions") or {}).items()
                if isinstance(item, dict) and item.get("value")
            }
            sitelinks: dict[str, dict[str, str]] = {}
            for site in ("enwiki", "zhwiki"):
                link = (entity.get("sitelinks") or {}).get(site)
                if isinstance(link, dict) and link.get("title"):
                    sitelinks[site] = {
                        "title": link["title"],
                        "url": f"https://{site.removesuffix('wiki')}.wikipedia.org/wiki/{urllib.parse.quote(link['title'].replace(' ', '_'))}",
                    }
            for cid in qid_to_concept_ids[qid]:
                match = matches[cid]
                rows.append(
                    {
                        "concept_id": cid,
                        "wikidata_id": qid,
                        "url": f"https://www.wikidata.org/wiki/{qid}",
                        "matched_term": match["matched_term"],
                        "match_type": match["match_type"],
                        "labels": labels,
                        "aliases": aliases,
                        "descriptions": descriptions,
                        "sitelinks": sitelinks,
                        "source": "wikidata",
                        "license": "CC0-1.0",
                    }
                )
    return sorted(rows, key=lambda r: r["concept_id"])


def _wiki_rightsinfo(lang: str, project: str) -> tuple[str, str]:
    data = fetch_json(
        f"https://{lang}.{project}.org/w/api.php",
        {"action": "query", "meta": "siteinfo", "siprop": "rightsinfo", "format": "json"},
        timeout=25,
    )
    info = data.get("query", {}).get("rightsinfo", {})
    return str(info.get("text", "CC BY-SA")), str(info.get("url", ""))


def _wiki_extracts(lang: str, project: str, titles: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    base = f"https://{lang}.{project}.org/w/api.php"
    for batch in _chunks(sorted(dict.fromkeys(titles)), 20):
        time.sleep(REQUEST_PAUSE_SECONDS)
        try:
            data = fetch_json(
                base,
                {
                    "action": "query",
                    "prop": "extracts|info",
                    "inprop": "url",
                    "explaintext": "1",
                    "exintro": "1",
                    "exlimit": "max",
                    "redirects": "1",
                    "titles": "|".join(batch),
                    "format": "json",
                },
                timeout=35,
            )
        except FetchError:
            continue
        query = data.get("query", {})
        normalized = {x["from"]: x["to"] for x in query.get("normalized", [])}
        redirects = {x["from"]: x["to"] for x in query.get("redirects", [])}
        pages_by_title = {
            page.get("title", ""): page
            for page in (query.get("pages") or {}).values()
            if isinstance(page, dict)
        }
        for original in batch:
            title = original
            for _ in range(3):
                title = normalized.get(title, title)
                title = redirects.get(title, title)
            page = pages_by_title.get(title)
            if not page or page.get("missing") is not None:
                continue
            extract = re.sub(r"\s+", " ", page.get("extract", "")).strip()
            if not extract:
                continue
            out[original] = {
                "page_id": page.get("pageid"),
                "title": page.get("title", original),
                "url": page.get("fullurl")
                or f"https://{lang}.{project}.org/wiki/{urllib.parse.quote(page.get('title', original).replace(' ', '_'))}",
                "extract": extract[:1500],
            }
    return out


def collect_wikipedia(concepts: list[dict[str, Any]], wikidata_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_lang: dict[str, list[tuple[str, str]]] = {"en": [], "zh": []}
    for row in wikidata_rows:
        for site, lang in (("enwiki", "en"), ("zhwiki", "zh")):
            link = row.get("sitelinks", {}).get(site)
            if link and link.get("title"):
                by_lang[lang].append((row["concept_id"], link["title"]))
    rows: list[dict[str, Any]] = []
    licenses: dict[str, dict[str, str]] = {}
    for lang, pairs in by_lang.items():
        if not pairs:
            continue
        rights_text, rights_url = _wiki_rightsinfo(lang, "wikipedia")
        licenses[lang] = {"license": rights_text, "license_url": rights_url}
        extracts = _wiki_extracts(lang, "wikipedia", [title for _, title in pairs])
        for concept_id, title in pairs:
            item = extracts.get(title)
            if not item:
                continue
            rows.append(
                {
                    "concept_id": concept_id,
                    "language": lang,
                    "title": item["title"],
                    "page_id": item["page_id"],
                    "url": item["url"],
                    "extract": item["extract"],
                    "source": f"wikipedia:{lang}",
                    "license": rights_text,
                    "license_url": rights_url,
                }
            )
    return sorted(rows, key=lambda r: (r["concept_id"], r["language"])), licenses


def collect_wiktionary(concepts: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    term_concepts: dict[str, set[str]] = defaultdict(set)
    en_terms: set[str] = set()
    zh_terms: set[str] = set()
    for c in concepts:
        for term in [c["canonical_term"], *[a for a in c.get("aliases", []) if not _contains_cjk(a) and len(a) <= 60]]:
            for part in re.split(r"\s*/\s*", term):
                part = part.strip()
                if part and "|" not in part and len(part) <= 80:
                    en_terms.add(part)
                    term_concepts[norm_key(part)].add(c["concept_id"])
        if c["chinese_term"].strip() and "|" not in c["chinese_term"]:
            zh_terms.add(c["chinese_term"].strip())
            term_concepts[norm_key(c["chinese_term"])].add(c["concept_id"])

    rows: list[dict[str, Any]] = []
    licenses: dict[str, dict[str, str]] = {}
    for lang, project, terms in (("en", "wiktionary", en_terms), ("zh", "wiktionary", zh_terms)):
        rights_text, rights_url = _wiki_rightsinfo(lang, project)
        licenses[lang] = {"license": rights_text, "license_url": rights_url}
        for batch in _chunks(sorted(terms), 50):
            time.sleep(REQUEST_PAUSE_SECONDS)
            try:
                data = fetch_json(
                    f"https://{lang}.{project}.org/w/api.php",
                    {
                        "action": "query",
                        "prop": "extracts",
                        "explaintext": "1",
                        "exlimit": "max",
                        "redirects": "1",
                        "titles": "|".join(batch),
                        "format": "json",
                    },
                    timeout=35,
                )
            except FetchError:
                continue
            query = data.get("query", {})
            normalized = {x["from"]: x["to"] for x in query.get("normalized", [])}
            redirects = {x["from"]: x["to"] for x in query.get("redirects", [])}
            pages_by_title = {
                page.get("title", ""): page
                for page in (query.get("pages") or {}).values()
                if isinstance(page, dict)
            }
            for requested in batch:
                page_title = requested
                for _ in range(3):
                    page_title = normalized.get(page_title, page_title)
                    page_title = redirects.get(page_title, page_title)
                page = pages_by_title.get(page_title)
                if not page or page.get("missing") is not None:
                    continue
                extract = re.sub(r"\s+", " ", page.get("extract", "")).strip()
                if not extract:
                    continue
                concept_ids = term_concepts.get(norm_key(requested), set()) | term_concepts.get(norm_key(page_title), set())
                rows.append(
                    {
                        "term": requested,
                        "page_title": page.get("title", page_title),
                        "language": lang,
                        "matched_concept_ids": sorted(concept_ids),
                        "url": f"https://{lang}.{project}.org/wiki/{urllib.parse.quote(page.get('title', page_title).replace(' ', '_'))}",
                        "extract": extract[:1200],
                        "source": f"wiktionary:{lang}",
                        "license": rights_text,
                        "license_url": rights_url,
                    }
                )
    deduped = {}
    for row in rows:
        key = (row["language"], row["term"])
        deduped.setdefault(key, row)
    return sorted(deduped.values(), key=lambda r: (r["language"], r["term"])), licenses


def collect_mdn(concepts: list[dict[str, Any]], term_index: dict[str, set[str]]) -> tuple[list[dict[str, Any]], int]:
    html = fetch_text("https://developer.mozilla.org/en-US/docs/Glossary", timeout=30)
    slug_set = {
        match.group(1).lower()
        for match in re.finditer(r"/en-US/docs/Glossary/([A-Za-z0-9_-]+)", html)
    }
    slug_norm: dict[str, list[str]] = defaultdict(list)
    for slug in slug_set:
        slug_norm[norm_key(slug)].append(slug)
    matched: dict[str, list[str]] = {}
    for c in concepts:
        terms = [c["canonical_term"], *[a for a in c.get("aliases", []) if not _contains_cjk(a)]]
        slugs: set[str] = set()
        for term in terms:
            for part in re.split(r"\s*/\s*|\s+or\s+|\s*,\s*", term):
                for slug in slug_norm.get(norm_key(part), []):
                    slugs.add(slug)
        for slug in MDN_EXTRA_SLUGS.get(c["concept_id"], []):
            if slug in slug_set:
                slugs.add(slug)
        if slugs:
            matched[c["concept_id"]] = sorted(slugs)

    slug_concepts: dict[str, list[str]] = defaultdict(list)
    for cid, slugs in matched.items():
        for slug in slugs:
            slug_concepts[slug].append(cid)
    rows: list[dict[str, Any]] = []
    for slug in sorted(slug_concepts):
        raw_url = f"https://raw.githubusercontent.com/mdn/content/main/files/en-us/glossary/{slug}/index.md"
        try:
            text = fetch_text(raw_url, timeout=25)
        except FetchError:
            continue
        fields, body = parse_frontmatter(text)
        term = fields.get("title") or slug.replace("_", " ")
        definition = first_markdown_paragraph(body)
        if not definition:
            continue
        rows.append(
            {
                "slug": slug,
                "term": term,
                "matched_concept_ids": sorted(slug_concepts[slug]),
                "term_index_matches": match_concept_ids([term, slug], term_index),
                "definition": definition,
                "url": f"https://developer.mozilla.org/en-US/docs/Glossary/{slug}",
                "source": "mdn-glossary",
                "license": "CC-BY-SA-2.5",
                "license_url": "https://github.com/mdn/content/blob/main/LICENSE.md",
                "raw_url": raw_url,
            }
        )
    return rows, len(slug_set)


def _fetch_do_community(term_index: dict[str, set[str]]) -> tuple[list[dict[str, Any]], int]:
    archive = _request("https://codeload.github.com/do-community/developer-glossary/tar.gz/refs/heads/main", timeout=40)
    tar = tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz")
    rows: list[dict[str, Any]] = []
    for member in tar.getmembers():
        if not member.isfile() or "/content/terms/" not in member.name or not member.name.endswith(".md"):
            continue
        extracted = tar.extractfile(member)
        if extracted is None:
            continue
        text = extracted.read().decode("utf-8", errors="replace")
        name = member.name.rsplit("/", 1)[-1]
        fields, body = parse_frontmatter(text)
        term = fields.get("title") or name.removesuffix(".md").replace("-", " ").title()
        aliases: list[str] = []
        raw_synonyms = fields.get("synonyms", "")
        if raw_synonyms:
            try:
                parsed = json.loads(raw_synonyms)
                if isinstance(parsed, list):
                    aliases.extend(str(x) for x in parsed if x)
            except json.JSONDecodeError:
                aliases.extend(x.strip().strip("'\"") for x in raw_synonyms.split(",") if x.strip())
        abbreviation = fields.get("abbreviation", "")
        if abbreviation:
            aliases.append(abbreviation)
        definition_body = body.split("## Example", 1)[0]
        definition = first_markdown_paragraph(definition_body)
        if not term or not definition:
            continue
        repo_path = member.name.split("/", 1)[1]
        url = f"https://github.com/do-community/developer-glossary/blob/main/{repo_path}"
        rows.append(
            {
                "term": term,
                "aliases": sorted(dict.fromkeys(aliases)),
                "definition": definition,
                "matched_concept_ids": match_concept_ids([term, *aliases], term_index),
                "url": url,
                "source": "github:do-community/developer-glossary",
                "license": "MIT",
                "raw_url": f"https://raw.githubusercontent.com/do-community/developer-glossary/main/{repo_path}",
            }
        )
    return sorted(rows, key=lambda r: r["term"].lower()), len(rows)


def _fetch_setube(term_index: dict[str, set[str]]) -> list[dict[str, Any]]:
    url = "https://raw.githubusercontent.com/setube/github-chinese/main/docs/GLOSSARY.md"
    text = fetch_text(url, timeout=30)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        en_cell, zh_cell = cells[0], cells[1]
        note = cells[2] if len(cells) > 2 else ""
        if not en_cell or en_cell in {"英文", "原文"}:
            continue
        if not re.search(r"[\u4e00-\u9fff]", zh_cell) or not re.search(r"[A-Za-z]", en_cell):
            continue
        variants_en = [p.strip() for p in re.split(r"\s*/\s*", en_cell) if p.strip()]
        variants_zh = [p.strip() for p in re.split(r"\s*/\s*", zh_cell) if p.strip()]
        if not variants_en or not variants_zh:
            continue
        key = (en_cell, zh_cell, note)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "term": variants_en[0],
                "term_zh": variants_zh[0],
                "variants_en": variants_en,
                "variants_zh": variants_zh,
                "note": note,
                "matched_concept_ids": match_concept_ids(variants_en, term_index),
                "url": "https://github.com/setube/github-chinese/blob/main/docs/GLOSSARY.md",
                "source": "github:setube/github-chinese",
                "license": "MIT",
                "raw_url": url,
            }
        )
    return rows


def _fetch_microsoft_glossary(term_index: dict[str, set[str]]) -> list[dict[str, Any]]:
    url = "https://raw.githubusercontent.com/microsoft/Microsoft-AI-Decision-Framework/main/docs/glossary.md"
    text = fetch_text(url, timeout=30)
    _, body = parse_frontmatter(text)
    lines = body.splitlines()
    rows: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        match = re.match(r"^\*\*(.+?)\*\*\s*(.*)$", line)
        if not match:
            i += 1
            continue
        term = _clean_markdown(match.group(1))
        def_lines = [match.group(2).strip()] if match.group(2).strip() else []
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if nxt.startswith("##") or re.match(r"^\*\*(.+?)\*\*", nxt):
                break
            if not nxt:
                if def_lines:
                    break
                i += 1
                continue
            def_lines.append(nxt)
            i += 1
        definition = _clean_markdown(" ".join(def_lines))[:1500]
        if term and definition:
            rows.append(
                {
                    "term": term,
                    "definition": definition,
                    "matched_concept_ids": match_concept_ids([term], term_index),
                    "url": "https://github.com/microsoft/Microsoft-AI-Decision-Framework/blob/main/docs/glossary.md",
                    "source": "github:microsoft/Microsoft-AI-Decision-Framework",
                    "license": "MIT",
                    "raw_url": url,
                }
            )
    return rows


def collect_github_glossaries(term_index: dict[str, set[str]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    do_rows, _ = _fetch_do_community(term_index)
    rows.extend(do_rows)
    counts["do-community/developer-glossary"] = len(do_rows)
    setube_rows = _fetch_setube(term_index)
    rows.extend(setube_rows)
    counts["setube/github-chinese"] = len(setube_rows)
    ms_rows = _fetch_microsoft_glossary(term_index)
    rows.extend(ms_rows)
    counts["microsoft/Microsoft-AI-Decision-Framework"] = len(ms_rows)
    return rows, counts


def collect_stackoverflow() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_question: dict[int, dict[str, Any]] = {}
    requests_used = 0
    skipped_tags: list[str] = []
    quota_remaining = None
    for tag, domains in sorted(TAG_DOMAINS.items()):
        time.sleep(0.1)
        try:
            data = fetch_json(
                f"{STACKEXCHANGE_API}/questions",
                {
                    "site": "stackoverflow",
                    "tagged": tag,
                    "order": "desc",
                    "sort": "votes",
                    "pagesize": 100,
                    "page": 1,
                },
                timeout=30,
            )
        except FetchError:
            skipped_tags.append(tag)
            continue
        requests_used += 1
        quota_remaining = data.get("quota_remaining", quota_remaining)
        for item in data.get("items", []):
            qid = int(item["question_id"])
            existing = by_question.get(qid)
            if existing:
                existing["tags"] = sorted(set(existing["tags"]) | set(item.get("tags", [])))
                existing["domains"] = sorted(set(existing["domains"]) | set(domains))
                continue
            by_question[qid] = {
                "question_id": qid,
                "query": item.get("title", ""),
                "title": item.get("title", ""),
                "tags": list(item.get("tags", [])),
                "domains": list(domains),
                "score": item.get("score"),
                "answer_count": item.get("answer_count"),
                "is_answered": item.get("is_answered"),
                "view_count": item.get("view_count"),
                "creation_date": item.get("creation_date"),
                "link": item.get("link"),
                "content_license": item.get("content_license"),
                "source": "stackexchange:stackoverflow",
                "license": item.get("content_license") or "CC BY-SA 4.0",
            }
        if data.get("backoff"):
            time.sleep(float(data["backoff"]) + 0.1)
    meta = {
        "input_tag_count": len(TAG_DOMAINS),
        "requests_used": requests_used,
        "skipped_tags": skipped_tags,
        "quota_remaining": quota_remaining,
    }
    return sorted(by_question.values(), key=lambda r: (-(r.get("score") or 0), r["question_id"])), meta


def build_alias_candidates(
    concepts: list[dict[str, Any]],
    wikidata_rows: list[dict[str, Any]],
    glossary_rows: list[dict[str, Any]],
    mdn_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    existing: dict[str, set[str]] = defaultdict(set)
    for c in concepts:
        for term in [c["canonical_term"], c["chinese_term"], *c.get("aliases", [])]:
            k = norm_key(term)
            if k:
                existing[c["concept_id"]].add(k)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(concept_id: str, term: str, language: str, source: str, url: str, license_name: str) -> None:
        k = norm_key(term)
        if not k or k in existing.get(concept_id, set()):
            return
        key = (concept_id, k, source)
        if key in seen:
            return
        seen.add(key)
        rows.append(
            {
                "concept_id": concept_id,
                "term": term.strip(),
                "language": language,
                "source": source,
                "url": url,
                "license": license_name,
            }
        )

    for row in wikidata_rows:
        for lang, values in row.get("aliases", {}).items():
            for term in values:
                add(row["concept_id"], term, lang, "wikidata", row["url"], "CC0-1.0")
    for row in glossary_rows:
        for cid in row.get("matched_concept_ids", []):
            add(cid, row["term"], "en", row["source"], row["url"], row["license"])
            for variant in row.get("variants_en", []):
                add(cid, variant, "en", row["source"], row["url"], row["license"])
            if row.get("term_zh"):
                add(cid, row["term_zh"], "zh", row["source"], row["url"], row["license"])
            for variant in row.get("variants_zh", []):
                add(cid, variant, "zh", row["source"], row["url"], row["license"])
    for row in mdn_rows:
        for cid in sorted(set(row.get("matched_concept_ids", [])) | set(row.get("term_index_matches", []))):
            add(cid, row["term"], "en", row["source"], row["url"], row["license"])
    return sorted(rows, key=lambda r: (r["concept_id"], r["source"], r["term"]))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _licenses_from_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        lang = str(row.get("language", ""))
        if lang and lang not in out:
            out[lang] = {
                "license": str(row.get("license", "")),
                "license_url": str(row.get("license_url", "")),
            }
    return out


def collect_all(
    concepts_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    skip_sources: set[str] | None = None,
) -> dict[str, Any]:
    skip = skip_sources or set()
    concepts = load_concepts(concepts_dir, profile="verified")
    out = Path(output_dir) if output_dir else repo_root() / "data" / "external"
    out.mkdir(parents=True, exist_ok=True)
    term_index = build_concept_term_index(concepts)
    old_manifest: dict[str, Any] = {}
    if (out / "manifest.json").is_file():
        try:
            old_manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            old_manifest = {}
    old_sources = {s.get("name"): s for s in old_manifest.get("sources", []) if isinstance(s, dict)}

    if "wikidata" in skip:
        wikidata_rows = read_jsonl(out / "wikidata_concepts.jsonl")
    else:
        wikidata_rows = collect_wikidata(concepts)
        write_jsonl(out / "wikidata_concepts.jsonl", wikidata_rows)

    if "wikipedia" in skip:
        wikipedia_rows = read_jsonl(out / "wikipedia_concepts.jsonl")
        wikipedia_licenses = _licenses_from_rows(wikipedia_rows)
    else:
        wikipedia_rows, wikipedia_licenses = collect_wikipedia(concepts, wikidata_rows)
        write_jsonl(out / "wikipedia_concepts.jsonl", wikipedia_rows)

    if "wiktionary" in skip:
        wiktionary_rows = read_jsonl(out / "wiktionary_entries.jsonl")
        wiktionary_licenses = _licenses_from_rows(wiktionary_rows)
    else:
        wiktionary_rows, wiktionary_licenses = collect_wiktionary(concepts)
        write_jsonl(out / "wiktionary_entries.jsonl", wiktionary_rows)

    if "mdn" in skip:
        mdn_rows = read_jsonl(out / "mdn_glossary.jsonl")
        mdn_slug_count = int(old_sources.get("mdn-glossary", {}).get("slug_count", 615))
    else:
        mdn_rows, mdn_slug_count = collect_mdn(concepts, term_index)
        write_jsonl(out / "mdn_glossary.jsonl", mdn_rows)

    if "github" in skip:
        glossary_rows = read_jsonl(out / "github_glossaries.jsonl")
        glossary_counts = Counter(str(r.get("source", "")).removeprefix("github:") for r in glossary_rows)
        glossary_counts = dict(glossary_counts)
    else:
        glossary_rows, glossary_counts = collect_github_glossaries(term_index)
        write_jsonl(out / "github_glossaries.jsonl", glossary_rows)

    if "stackoverflow" in skip:
        stackoverflow_rows = read_jsonl(out / "stackoverflow_queries.jsonl")
        old_so = old_sources.get("stackoverflow", {})
        stackoverflow_meta = {
            k: old_so[k]
            for k in ("input_tag_count", "requests_used", "skipped_tags", "quota_remaining")
            if k in old_so
        }
    else:
        stackoverflow_rows, stackoverflow_meta = collect_stackoverflow()
        write_jsonl(out / "stackoverflow_queries.jsonl", stackoverflow_rows)

    alias_rows = build_alias_candidates(concepts, wikidata_rows, glossary_rows, mdn_rows)
    write_jsonl(out / "alias_candidates.jsonl", alias_rows)

    sources = [
        {
            "name": "wikidata",
            "file": "wikidata_concepts.jsonl",
            "rows": len(wikidata_rows),
            "url": "https://www.wikidata.org/w/api.php",
            "license": "CC0-1.0",
            "notes": "High-precision exact Wikidata label matches for canonical/slash-part/zh terms with domain-keyword description filtering; batch entity details include en/zh labels, aliases, descriptions, sitelinks.",
        },
        {
            "name": "wikipedia",
            "file": "wikipedia_concepts.jsonl",
            "rows": len(wikipedia_rows),
            "url": "https://www.wikipedia.org/",
            "license": wikipedia_licenses,
            "notes": "Intro extracts for Wikidata-matched en/zh articles.",
        },
        {
            "name": "wiktionary",
            "file": "wiktionary_entries.jsonl",
            "rows": len(wiktionary_rows),
            "url": "https://www.wiktionary.org/",
            "license": wiktionary_licenses,
            "notes": "Exact-title dictionary extracts; matched_concept_ids populated by normalized term overlap.",
        },
        {
            "name": "mdn-glossary",
            "file": "mdn_glossary.jsonl",
            "rows": len(mdn_rows),
            "url": "https://developer.mozilla.org/en-US/docs/Glossary",
            "license": "CC-BY-SA-2.5",
            "notes": f"Matched via normalized term/alias equality plus curated slug mappings; {mdn_slug_count} glossary slugs scanned.",
            "slug_count": mdn_slug_count,
        },
        {
            "name": "github-glossaries",
            "file": "github_glossaries.jsonl",
            "rows": len(glossary_rows),
            "url": {
                "do-community/developer-glossary": "https://github.com/do-community/developer-glossary",
                "setube/github-chinese": "https://github.com/setube/github-chinese",
                "microsoft/Microsoft-AI-Decision-Framework": "https://github.com/microsoft/Microsoft-AI-Decision-Framework",
            },
            "license": "MIT",
            "repo_row_counts": glossary_counts,
            "notes": "Markdown glossaries parsed into term/definition/translation rows with source URLs.",
        },
        {
            "name": "stackoverflow",
            "file": "stackoverflow_queries.jsonl",
            "rows": len(stackoverflow_rows),
            "url": "https://api.stackexchange.com/2.3/questions",
            "license": "CC BY-SA 4.0 (per item content_license)",
            "notes": "Real developer question titles from selected Stack Overflow tags; domains are weak tag-based hints, not canonical concept labels.",
            **stackoverflow_meta,
        },
        {
            "name": "alias_candidates",
            "file": "alias_candidates.jsonl",
            "rows": len(alias_rows),
            "url": "derived from wikidata, github-glossaries, mdn-glossary",
            "license": "mixed (see per-row license)",
            "notes": "Unreviewed alias/translation candidates mapped by exact normalized term match; requires curation before merging into data/concepts.",
        },
    ]
    manifest = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "collector": "python/devlex_ml/collect_external_data.py",
        "concept_count": len(concepts),
        "sources": sources,
        "license_notice": "External rows retain their upstream licenses and source URLs; review before redistribution or merging. No real query logs are fabricated; Stack Overflow rows are genuine public questions.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect external DevLex terminology datasets from open channels.")
    parser.add_argument("--concepts-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--skip",
        default="",
        help="Comma-separated sources to reuse from existing output files: wikidata,wikipedia,wiktionary,mdn,github,stackoverflow",
    )
    args = parser.parse_args()
    skip = {part.strip().lower() for part in args.skip.split(",") if part.strip()}
    manifest = collect_all(args.concepts_dir, args.output_dir, skip_sources=skip)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
