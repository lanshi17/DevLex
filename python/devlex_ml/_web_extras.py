"""Extra parsers for open AI/LLM and UX glossary sources (web extraction)."""
from __future__ import annotations
import json, re
from pathlib import Path
from typing import Any, Iterable

from devlex_ml.extract_web_concepts import clean_markdown, domain_by_keywords, first_sentence_or_paragraph


def parse_ai_llm_bilingual(src: Path) -> Iterable[dict[str, Any]]:
    base = src / "ai-llm-glossary" / "docs"
    if not base.is_dir(): return
    for path in sorted(base.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        sections = re.split(r"^###\s+(.+?)\s*$", text, flags=re.M)
        for i in range(1, len(sections), 2):
            heading = clean_markdown(sections[i]); body = sections[i + 1] if i + 1 < len(sections) else ""
            en_m = re.search(r"\*\*英文\*\*[:：]\s*([^|\n]+)", body)
            english = clean_markdown(en_m.group(1)) if en_m else heading
            english = re.split(r"\s*\|\s*", english)[0].strip()
            zh = re.sub(r"[（(].*?[)）]", "", heading).strip()
            alias_vals = re.findall(r"\(([^()]+)\)", english)
            english = re.sub(r"\s*[（(].*?[)）]", "", english).strip()
            lines = body.splitlines(); start_idx = 0
            for j, line in enumerate(lines):
                if "**英文**" in line or "**类别**" in line: start_idx = j + 1
            para = []
            for line in lines[start_idx:]:
                line = line.strip()
                if not line:
                    if para: break
                    continue
                if line.startswith("#"): break
                para.append(line)
            definition = clean_markdown(" ".join(para))
            if not definition: continue
            aliases = [a.strip() for a in alias_vals if a.strip() and a.strip().lower() != english.lower()]
            yield {"canonical_term": english or zh, "chinese_term": zh, "domain": "ai_agent",
                   "concept_type": f"ai_term:{path.stem}", "definition": definition[:1000], "aliases": aliases,
                   "source": "web:JingHao-Leon ai-llm-glossary (bilingual)",
                   "source_url": f"https://github.com/JingHao-Leon/ai-llm-glossary/blob/main/docs/{path.name}",
                   "license": "MIT", "language": "zh-en"}


def parse_ai_glossary(src: Path) -> Iterable[dict[str, Any]]:
    base = src / "ai-glossary" / "content" / "terms"
    if not base.is_dir(): return
    for path in sorted(base.glob("*.md")):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        title_m = re.search(r'^title:\s*["\']?(.+?)["\']?\s*$', raw, re.M)
        title = title_m.group(1).strip() if title_m else path.stem.replace("-", " ").title()
        body = raw
        if body.startswith("---\n"):
            parts = body.split("---", 2)
            if len(parts) == 3: body = parts[2]
        m = re.search(r"#\s*Brief Definition\s*(.*?)(?:\n#\s|\Z)", body, re.S | re.I)
        definition = clean_markdown(m.group(1)) if m else first_sentence_or_paragraph(body, 800)
        if len(definition) < 15: continue
        yield {"canonical_term": title, "chinese_term": "", "domain": "ai_agent",
               "concept_type": "machine_learning_term", "definition": definition[:900],
               "aliases": [path.stem.replace("-", " ")],
               "source": "web:AdamSomers ai-glossary",
               "source_url": f"https://github.com/AdamSomers/ai-glossary/blob/main/content/terms/{path.name}",
               "license": "MIT", "language": "en"}


def parse_gen_ai_glossary(src: Path) -> Iterable[dict[str, Any]]:
    path = src / "gen-ai-glossary" / "data" / "terms.json"
    if not path.is_file(): return
    try: items = json.loads(path.read_text(encoding="utf-8"))
    except Exception: return
    for it in items:
        if not isinstance(it, dict): continue
        term = str(it.get("term") or "").strip(); definition = str(it.get("definition") or "").strip()
        if not term or len(definition) < 15: continue
        yield {"canonical_term": term, "chinese_term": "", "domain": "ai_agent",
               "concept_type": f"generative_ai:{it.get('category','general')}",
               "definition": definition[:1000],
               "aliases": [str(a) for a in it.get("aliases", []) if str(a).strip()],
               "source": "web:Danielskry gen-ai-glossary",
               "source_url": "https://github.com/Danielskry/gen-ai-glossary",
               "license": "see repository LICENSE", "language": "en"}


def parse_syp_ux(src: Path) -> Iterable[dict[str, Any]]:
    import html as _html
    path = src / "webpages" / "syp.vn_en_article_ux-glossary.html"
    if not path.is_file(): return
    raw = path.read_text(encoding="utf-8", errors="ignore")
    def strip_tags(x: str) -> str:
        return _html.unescape(re.sub(r"<[^>]+>", " ", x)).strip()
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", raw, flags=re.S | re.I):
        cells = [strip_tags(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S | re.I)]
        if len(cells) < 2 or cells[0].lower() == "term": continue
        term_raw = clean_markdown(cells[0]); definition = clean_markdown(cells[1])
        if not term_raw or len(definition) < 12: continue
        alias = ""; term = term_raw
        am = re.match(r"^([^()]+?)\s*\(([^()]+)\)$", term_raw)
        if am: term = am.group(1).strip(); alias = am.group(2).strip()
        yield {"canonical_term": term, "chinese_term": "",
               "domain": domain_by_keywords(term, definition, "ui_ux"),
               "concept_type": "ux_term", "definition": definition[:900],
               "aliases": [alias] if alias else [],
               "source": "web:SYPVN UX Glossary", "source_url": "https://syp.vn/en/article/ux-glossary",
               "license": "web article; attribute source; reword definitions before publication", "language": "en"}


def _parse_html_li(path: Path) -> list[str]:
    from html.parser import HTMLParser
    import html as _html
    class LiParser(HTMLParser):
        def __init__(self):
            super().__init__(); self.depth = 0; self.buf: list[str] = []; self.items: list[str] = []
        def handle_starttag(self, tag, attrs):
            if tag == "li": self.depth += 1; self.buf = []
        def handle_endtag(self, tag):
            if tag == "li" and self.depth > 0:
                self.depth -= 1
                text = " ".join("".join(self.buf).split())
                if text: self.items.append(_html.unescape(text))
        def handle_data(self, data):
            if self.depth: self.buf.append(data)
    p = LiParser(); p.feed(path.read_text(encoding="utf-8", errors="ignore"))
    return p.items


def parse_system_design(src: Path) -> Iterable[dict[str, Any]]:
    path = src / "system-design-vibecoding" / "resources" / "glossary.md"
    if not path.is_file(): return
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^\*\*(.+?):\*\*\s*(.+)$", line.strip())
        if not m:
            continue
        term = clean_markdown(m.group(1)); definition = clean_markdown(m.group(2))
        # absorb wrapped continuation lines
        j = i + 1
        while j < len(lines) and lines[j].strip() and not lines[j].lstrip().startswith(("**", "#", "-")):
            definition += " " + clean_markdown(lines[j]); j += 1
        if len(definition) < 10: continue
        yield {"canonical_term": term, "chinese_term": "",
               "domain": domain_by_keywords(term, definition, "software_engineering"),
               "concept_type": "system_design_term", "definition": definition[:1000],
               "aliases": [], "source": "web:nimin1 system-design-vibecoding glossary",
               "source_url": "https://github.com/nimin1/system-design-vibecoding/blob/main/resources/glossary.md",
               "license": "see repository LICENSE", "language": "en"}


def parse_howto_programmer(src: Path) -> Iterable[dict[str, Any]]:
    path = src / "HowToBeAProgrammer" / "en" / "GLOSSARY.md"
    if not path.is_file(): return
    text = path.read_text(encoding="utf-8", errors="ignore")
    parts = re.split(r"^###\s+(.+?)\s*$", text, flags=re.M)
    for i in range(1, len(parts), 2):
        term = clean_markdown(parts[i]); body = parts[i + 1] if i + 1 < len(parts) else ""
        para = []
        for line in body.splitlines():
            line = line.strip()
            if not line:
                if para: break
                continue
            para.append(line)
        definition = clean_markdown(" ".join(para))
        if len(definition) < 10: continue
        yield {"canonical_term": term, "chinese_term": "",
               "domain": domain_by_keywords(term, definition, "software_engineering"),
               "concept_type": "software_craft_term", "definition": definition[:900],
               "aliases": [],
               "source": "web:braydie HowToBeAProgrammer glossary",
               "source_url": "https://github.com/braydie/HowToBeAProgrammer/blob/master/en/GLOSSARY.md",
               "license": "CC-BY-SA? see repository LICENSE", "language": "en"}


def parse_software_craft(src: Path) -> Iterable[dict[str, Any]]:
    base = src / "software-craft-glossary" / "terms"
    if not base.is_dir(): return
    for path in sorted(base.glob("*/*.md")):
        folder = path.parent.name
        domain = {
            "ux": "ui_ux", "graphics": "visual_design", "game-craft": "ui_ux",
            "product-and-evolution": "ui_ux", "systems": "software_engineering",
            "resilience": "software_engineering", "logic-and-measurement": "software_engineering",
        }.get(folder, domain_by_keywords(path.stem, folder, "software_engineering"))
        text = path.read_text(encoding="utf-8", errors="ignore")
        parts = re.split(r"^###\s+(.+?)\s*$", text, flags=re.M)
        for i in range(1, len(parts), 2):
            term = clean_markdown(parts[i]); body = parts[i + 1] if i + 1 < len(parts) else ""
            m = re.search(r"\*\*Meaning\.\*\*\s*(.+?)(?=\n\*\*|\n###|\Z)", body, re.S)
            definition = clean_markdown(m.group(1)) if m else ""
            if len(definition) < 10: continue
            yield {"canonical_term": term, "chinese_term": "", "domain": domain,
                   "concept_type": f"software_craft:{folder}", "definition": definition[:900],
                   "aliases": [],
                   "source": "web:Learnmore-smart software-craft-glossary",
                   "source_url": f"https://github.com/Learnmore-smart/software-craft-glossary/blob/main/terms/{folder}/{path.name}",
                   "license": "see repository LICENSE", "language": "en"}


def parse_warpech_ui(src: Path) -> Iterable[dict[str, Any]]:
    path = src / "webpages" / "warpech_ui_patterns.md"
    if not path.is_file(): return
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"^\d+\.\s+([^.]+?)\.\s+(.+)$", line.strip())
        if not m: continue
        term = clean_markdown(m.group(1)); definition = clean_markdown(m.group(2))
        if len(definition) < 8: continue
        yield {"canonical_term": term, "chinese_term": "", "domain": "ui_ux",
               "concept_type": "ui_pattern", "definition": definition[:900],
               "aliases": [],
               "source": "web:warpech UI patterns list",
               "source_url": "https://gist.github.com/warpech/4b2933b519c0d93aac8a2fe0448b1b3e",
               "license": "gist; attribute source", "language": "en"}


def parse_dev_slang(src: Path) -> Iterable[dict[str, Any]]:
    specs = [
        ("webpages/devto_slang.html", "web:DEV Community Dev's Slang", "https://dev.to/cryptosandy/devs-slang-the-essential-glossary-for-newbies-part-1-4d1b"),
        ("webpages/fively_slang.html", "web:Fively Coding Slang", "https://fively.dev/expertise/coding-slang"),
    ]
    for rel, source, url in specs:
        path = src / rel
        if not path.is_file(): continue
        for item in _parse_html_li(path):
            if len(item) < 12: continue
            m = re.split(r"\s+[-–—]\s+", item, maxsplit=1)
            if len(m) != 2: continue
            term = clean_markdown(m[0]); definition = clean_markdown(m[1])
            term = re.sub(r"[^\w\s+#./()'-]", "", term).strip()
            if not term or len(definition) < 6: continue
            if term.lower() in {"variable", "function", "syntax", "backend", "frontend"}:
                domain = "frontend_architecture"
            else:
                domain = "community_slang"
            yield {"canonical_term": term, "chinese_term": "", "domain": domain,
                   "concept_type": "developer_slang", "definition": definition[:600],
                   "aliases": [], "source": source, "source_url": url,
                   "license": "web article; attribute source; reword definitions before publication", "language": "en"}


def parse_jargon_file(src: Path) -> Iterable[dict[str, Any]]:
    path = src / "webpages" / "jargon_raw.json"
    if not path.is_file(): return
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return
    if not isinstance(data, dict): return
    for term, obj in data.items():
        if not isinstance(obj, dict): continue
        defs = obj.get("definitions") or []
        if not isinstance(defs, list) or not defs: continue
        definition = clean_markdown(" ".join(str(x) for x in defs[:2]))
        if len(definition) < 10: continue
        raw_term = clean_markdown(str(term))
        if not raw_term: continue
        yield {"canonical_term": raw_term, "chinese_term": "",
               "domain": "community_slang",
               "concept_type": "hacker_jargon", "definition": definition[:900],
               "aliases": [],
               "source": "web:Jargon File (jinpark JSON gist, derived from ESR's Jargon File)",
               "source_url": "https://gist.github.com/jinpark/9b527583585ad6118529",
               "license": "Jargon File derivative; attribute source; rewrite definitions before publication",
               "language": "en"}


def _parse_wiki_html(path: Path, page_title: str, default_domain: str) -> Iterable[dict[str, Any]]:
    import html as _html
    if not path.is_file(): return
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        raw_html = data.get("parse", {}).get("text", "")
    except Exception:
        return
    # remove styles/scripts/sup refs and templates
    raw_html = re.sub(r"<(style|script)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    raw_html = re.sub(r"<sup[^>]*>.*?</sup>", " ", raw_html, flags=re.S | re.I)
    pairs = re.findall(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", raw_html, flags=re.S | re.I)
    for dt_raw, dd_raw in pairs:
        dt = _html.unescape(re.sub(r"<[^>]+>", " ", dt_raw))
        dd = _html.unescape(re.sub(r"<[^>]+>", " ", dd_raw))
        term = clean_markdown(dt)
        # remove leading alphabetic range noise, parenthetical abbreviations kept in aliases
        if not term: continue
        alias = ""
        am = re.match(r"^(.*?)\s*\(([^()]{1,20})\)\s*$", term)
        if am:
            term = am.group(1).strip(); alias = am.group(2).strip()
        definition = clean_markdown(dd)
        if len(term) < 2 or len(definition) < 10: continue
        yield {"canonical_term": term, "chinese_term": "",
               "domain": domain_by_keywords(term, definition, default_domain),
               "concept_type": "wikipedia_glossary_term", "definition": definition[:1000],
               "aliases": [alias] if alias else [],
               "source": f"web:Wikipedia {page_title}",
               "source_url": f"https://en.wikipedia.org/wiki/{page_title.replace(' ', '_')}",
               "license": "CC-BY-SA-4.0", "language": "en"}


def parse_wikipedia_ai(src: Path) -> Iterable[dict[str, Any]]:
    yield from _parse_wiki_html(src / "webpages" / "wiki_Glossary_of_artificial_intelligence.json", "Glossary of artificial intelligence", "ai_agent")


def parse_wikipedia_cs(src: Path) -> Iterable[dict[str, Any]]:
    yield from _parse_wiki_html(src / "webpages" / "wiki_Glossary_of_computer_science.json", "Glossary of computer science", "software_engineering")


def parse_ai_glossary2(src: Path) -> Iterable[dict[str, Any]]:
    import yaml
    base = src / "ai-glossary-2" / "data" / "terms"
    if not base.is_dir(): return
    for path in sorted(base.glob("*.yml")):
        try:
            d = yaml.safe_load(path.read_text(encoding="utf-8", errors="ignore")) or {}
        except Exception:
            continue
        if not isinstance(d, dict): continue
        term = str(d.get("term") or "").strip()
        definition = str(d.get("short_def") or d.get("long_def") or "").strip()
        if not term or len(definition) < 10: continue
        yield {"canonical_term": term, "chinese_term": "", "domain": "ai_agent",
               "concept_type": f"ai_glossary:{(d.get('categories') or ['general'])[0] if isinstance(d.get('categories'), list) and d.get('categories') else 'general'}",
               "definition": definition[:900],
               "aliases": [str(a) for a in (d.get("aliases") or []) if str(a).strip()],
               "source": "web:ShaileshRawat1403 ai-glossary",
               "source_url": f"https://github.com/ShaileshRawat1403/ai-glossary/blob/main/data/terms/{path.name}",
               "license": "MIT", "language": "en"}
