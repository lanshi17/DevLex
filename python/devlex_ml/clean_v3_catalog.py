"""Deterministic quality cleaning for the DevLex v3 concept catalog.

Scans ``data/concepts_v3/`` (or a user-provided catalog directory) and:
  1. removes Persian/Arabic/other non-CJK-Latin residue from aliases, slang and
     search keywords (plus punctuation-only / sentence-fragment aliases);
  2. applies curated domain-translation fixes, e.g. ``Widow / Orphan`` ->
     ``孤行/寡行`` and ``Scale`` -> ``比例/尺度``;
  3. replaces the 360 visual-design ``template_fallback`` slang records with a
     deterministic, provenance-preserving colloquial set;
  4. resolves ``related_terms`` / ``confusable_terms`` against the catalog and
     keeps only same-domain, lexically plausible reciprocal edges.

The output remains schema-valid under ``devlex_ml.catalog.load_concepts``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devlex_ml.catalog import load_concepts

INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202f\u2060-\u206f\ufeff]")
SENTENCE_ALIAS_RE = re.compile(r"[。！？，；、]")
PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)

# Curated fixes for known Google-Translate / literal-translation errors.
TERM_TRANSLATION_FIXES: dict[str, str] = {
    "visual.widow_orphan": "孤行/寡行",
    "visual.scale": "比例/尺度",
    "fe.advance_measure": "字宽推进量",
    "se.composition": "构图/构成",
    "visual.swiss_grid_editorial_layout": "瑞士网格编辑排版",
    "visual.editorial_fashion_layout": "时尚编辑排版",
    "visual.editorial_magazine_cover": "杂志封面编辑排版",
}

DEFINITION_FIXES: dict[str, str] = {
    "se.composition": (
        "Arrangement of elements within a frame so the viewer's eye knows where to enter, "
        "pause, and leave. A weak composition explains why a conventionally pretty image "
        "can still look confusing."
    ),
}

# Curated repairs for merged/truncated Wikipedia glossary paragraphs where the
# extracted term, Chinese translation, and definition were misaligned.
MERGED_ENTRY_FIXES: dict[str, dict[str, str]] = {
    "se.bit_rate_r_also_bitrate_in_telecommunications_and_computing_the_": {
        "canonical_term": "Bit Rate",
        "chinese_term": "比特率",
        "definition": "In telecommunications and computing, the number of bits conveyed or processed per unit of time.",
    },
    "se.conditional_also_conditional_statement_conditional_expression_an": {
        "canonical_term": "Conditional (Programming)",
        "chinese_term": "条件语句",
        "definition": "A programming construct that performs different computations or actions depending on whether a programmer-specified boolean condition evaluates to true or false.",
    },
    "se.executable_also_executable_code_executable_file_executable_progr": {
        "canonical_term": "Executable",
        "chinese_term": "可执行文件",
        "definition": "A file or program that causes a computer to perform indicated tasks according to encoded instructions.",
    },
    "se.instruction_cycle_also_fetchdecodeexecute_cycle_or_simply_fetch_": {
        "canonical_term": "Instruction Cycle",
        "chinese_term": "指令周期",
        "definition": "The process by which a central processing unit fetches, decodes, and executes instructions, repeating until shutdown.",
    },
    "se.integrated_development_environment_ide_a_software_application_th": {
        "canonical_term": "Integrated Development Environment (IDE)",
        "chinese_term": "集成开发环境",
        "definition": "A software application providing comprehensive facilities for software development, typically a source-code editor, build automation, and debugger.",
    },
    "se.modem_portmanteau_of_modulator_demodulator_a_hardware_device_tha": {
        "canonical_term": "Modem",
        "chinese_term": "调制解调器",
        "definition": "A hardware device that converts data into a format suitable for transmission over a communication medium and demodulates received signals.",
    },
    "se.round_off_error_also_rounding_error_the_difference_between_the_r": {
        "canonical_term": "Round-off Error",
        "chinese_term": "舍入误差",
        "definition": "The difference between a result produced with exact arithmetic and the result of using finite-precision arithmetic.",
    },
    "se.virtual_machine_vm_an_emulation_of_a_computer_system_virtual_mac": {
        "canonical_term": "Virtual Machine (VM)",
        "chinese_term": "虚拟机",
        "definition": "An emulation of a computer system that provides the functionality of a physical computer.",
    },
    "se.binary_search_algorithm_also_simply_binary_search_half_interval_": {
        "canonical_term": "Binary Search",
        "chinese_term": "二分查找",
        "definition": "A search algorithm that finds the position of a target value within a sorted array.",
    },
    "se.for_loop_also_for_loop_a_control_flow_statement_for_specifying_i": {
        "canonical_term": "For Loop",
        "chinese_term": "for 循环",
        "definition": "A control-flow statement for specifying iteration, allowing code to be executed repeatedly.",
    },
    "se.waveform_audio_file_format_also_wave_or_wav_due_to_its_filename_": {
        "canonical_term": "Waveform Audio File Format (WAV)",
        "chinese_term": "波形音频文件格式",
        "definition": "An audio file format standard developed by Microsoft and IBM for storing audio bitstreams on PCs.",
    },
    "se.closure_also_lexical_closure_or_function_closure_a_technique_for": {
        "canonical_term": "Closure (Computer Programming)",
        "chinese_term": "闭包",
        "definition": "A technique for implementing lexically scoped name binding in a language with first-class functions.",
    },
    "se.quicksort_also_partition_exchange_sort_an_efficient_sorting_algo": {
        "canonical_term": "Quicksort",
        "chinese_term": "快速排序",
        "definition": "An efficient sorting algorithm for placing elements of an array in order using partition-exchange.",
    },
    "se.computational_neuroscience_also_theoretical_neuroscience_or_math": {
        "canonical_term": "Computational Neuroscience",
        "chinese_term": "计算神经科学",
        "definition": "A branch of neuroscience that uses mathematical models, theoretical analysis, and abstraction to understand the nervous system.",
    },
    "se.merge_sort_also_mergesort_an_efficient_general_purpose_compariso": {
        "canonical_term": "Merge Sort",
        "chinese_term": "归并排序",
        "definition": "An efficient, general-purpose, comparison-based sorting algorithm that produces a stable sort.",
    },
    "se.linear_search_also_sequential_search_a_method_for_finding_an_ele": {
        "canonical_term": "Linear Search",
        "chinese_term": "线性搜索",
        "definition": "A search method that checks each element of a list sequentially until a match is found or the list is exhausted.",
    },
    "se.internet_bot_also_web_robot_robot_or_simply_bot_a_software_appli": {
        "canonical_term": "Internet Bot",
        "chinese_term": "互联网机器人",
        "definition": "A software application that runs automated tasks (scripts) over the Internet.",
    },
    "se.radix_also_base_in_digital_numeral_systems_the_number_of_unique_": {
        "canonical_term": "Radix",
        "chinese_term": "基数",
        "definition": "In positional numeral systems, the number of unique digits including zero used to represent numbers.",
    },
    "se.computational_science_also_scientific_computing_and_scientific_c": {
        "canonical_term": "Computational Science",
        "chinese_term": "计算科学",
        "definition": "An interdisciplinary field that uses advanced computing capabilities to understand and solve complex scientific problems.",
    },
    "se.domain_name_system_dns_a_hierarchical_and_decentralized_naming_s": {
        "canonical_term": "Domain Name System (DNS)",
        "chinese_term": "域名系统",
        "definition": "A hierarchical and decentralized naming system for computers, services, or other resources connected to the Internet or a private network.",
    },
    "se.computer_network_also_data_network_a_digital_telecommunications_": {
        "canonical_term": "Computer Network",
        "chinese_term": "计算机网络",
        "definition": "A digital telecommunications network that allows nodes to share resources.",
    },
    "se.input_output_i_o_also_informally_io_or_io_the_communication_betw": {
        "canonical_term": "Input/Output (I/O)",
        "chinese_term": "输入/输出",
        "definition": "The communication between an information processing system such as a computer and the outside world.",
    },
    "se.cyberbullying_also_cyberharassment_or_online_bullying_a_form_of_": {
        "canonical_term": "Cyberbullying",
        "chinese_term": "网络欺凌",
        "definition": "A form of bullying or harassment using electronic means.",
    },
}


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = INVISIBLE_RE.sub("", text)
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _is_han_or_latin_or_symbol(ch: str) -> bool:
    if ch.isspace() or ch.isdigit():
        return True
    cat = unicodedata.category(ch)
    if cat.startswith(("P", "S", "Z", "M")):
        return True
    name = unicodedata.name(ch, "")
    return name.startswith(("CJK ", "LATIN ", "FULLWIDTH ")) or cat.startswith("N")


def is_allowed_script(text: str) -> bool:
    return bool(text) and all(_is_han_or_latin_or_symbol(ch) for ch in text)


def has_word_content(text: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9\u4e00-\u9fff]", text))


def clean_term_list(
    values: list[Any],
    *,
    max_len: int,
    reject_sentence_punct: bool,
    fallback: str | None = None,
) -> tuple[list[str], dict[str, int]]:
    kept: list[str] = []
    seen: set[str] = set()
    stats = {"foreign": 0, "punctuation_only": 0, "too_long": 0, "sentence_like": 0, "duplicate": 0}
    for raw in values or []:
        text = normalize_text(raw)
        if not text:
            continue
        if not has_word_content(text) or PUNCT_ONLY_RE.match(text) or not is_allowed_script(text):
            stats["foreign" if not is_allowed_script(text) else "punctuation_only"] += 1
            continue
        if len(text) > max_len:
            stats["too_long"] += 1
            continue
        if reject_sentence_punct and SENTENCE_ALIAS_RE.search(text):
            stats["sentence_like"] += 1
            continue
        key = text.lower()
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        kept.append(text)
    if not kept and fallback:
        fb = normalize_text(fallback)
        if fb:
            kept.append(fb)
    return kept, stats


def _concept_index(concepts: list[dict[str, Any]]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for c in concepts:
        cid = str(c["concept_id"])
        keys = [cid, c.get("canonical_term"), c.get("chinese_term"), *(c.get("aliases") or [])]
        for key in keys:
            nk = normalize_text(key).lower()
            if nk:
                index.setdefault(nk, set()).add(cid)
    return index


def _relation_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    text_a = " ".join(
        [
            str(a.get("canonical_term", "")),
            str(a.get("chinese_term", "")),
            *(str(x) for x in a.get("aliases") or []),
            str(a.get("definition", "")),
        ]
    ).lower()
    text_b = " ".join(
        [
            str(b.get("canonical_term", "")),
            str(b.get("chinese_term", "")),
            *(str(x) for x in b.get("aliases") or []),
            str(b.get("definition", "")),
        ]
    ).lower()
    token_re = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")
    ta = set(token_re.findall(text_a))
    tb = set(token_re.findall(text_b))
    jaccard = len(ta & tb) / max(1, len(ta | tb)) if ta and tb else 0.0
    seq = SequenceMatcher(
        None, str(a.get("canonical_term", "")).lower(), str(b.get("canonical_term", "")).lower()
    ).ratio()
    return max(jaccard, seq)


def _generate_fallback_slang(chinese_term: str, canonical_term: str) -> list[str]:
    zh = normalize_text(chinese_term) or normalize_text(canonical_term)
    if not zh:
        return []
    candidates = [
        f"想要那种{zh}的感觉",
        f"整个画面偏{zh}风",
        f"这版做得挺{zh}",
    ]
    out: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _clean_relation_edges(
    concepts: list[dict[str, Any]],
    field: str,
    *,
    similarity_threshold: float,
    max_per_node: int,
    index: dict[str, set[str]],
) -> tuple[dict[str, list[str]], dict[str, int]]:
    by_id = {str(c["concept_id"]): c for c in concepts}
    domain_by_id = {str(c["concept_id"]): str(c["domain"]) for c in concepts}
    stats = {
        "refs_before": 0,
        "unresolved_removed": 0,
        "cross_domain_removed": 0,
        "lower_similarity_removed": 0,
        "selected_edges": 0,
        "truncated": 0,
    }
    candidate_edges: dict[str, set[tuple[str, str]]] = {}
    for c in concepts:
        src = str(c["concept_id"])
        src_dom = str(c["domain"])
        for raw in c.get(field) or []:
            stats["refs_before"] += 1
            ref = normalize_text(raw)
            if not ref:
                stats["unresolved_removed"] += 1
                continue
            direct_id = ref if ref in by_id else None
            matches = [direct_id] if direct_id else sorted(index.get(ref.lower(), set()))
            if not matches:
                stats["unresolved_removed"] += 1
                continue
            same_domain = [
                cid for cid in matches if cid != src and domain_by_id.get(cid) == src_dom
            ]
            if not same_domain:
                if any(cid != src for cid in matches):
                    stats["cross_domain_removed"] += 1
                else:
                    stats["unresolved_removed"] += 1
                continue
            target = same_domain[0]
            if len(same_domain) > 1:
                target = max(
                    same_domain,
                    key=lambda cid: _relation_similarity(by_id[src], by_id[cid]),
                )
            key = tuple(sorted((src, target)))
            candidate_edges.setdefault(key[0], set()).add(key)
            candidate_edges.setdefault(key[1], set()).add(key)

    selected_by_node: dict[str, list[tuple[float, str]]] = {cid: [] for cid in by_id}
    seen_edges: set[tuple[str, str]] = set()
    for edge_set in candidate_edges.values():
        for edge in edge_set:
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            a_id, b_id = edge
            a, b = by_id[a_id], by_id[b_id]
            if domain_by_id[a_id] != domain_by_id[b_id]:
                stats["cross_domain_removed"] += 1
                continue
            score = _relation_similarity(a, b)
            if score < similarity_threshold:
                stats["lower_similarity_removed"] += 1
                continue
            selected_by_node[a_id].append((score, b_id))
            selected_by_node[b_id].append((score, a_id))
            stats["selected_edges"] += 1

    cleaned: dict[str, list[str]] = {}
    for cid, pairs in selected_by_node.items():
        unique: dict[str, float] = {}
        for score, nid in pairs:
            unique[nid] = max(unique.get(nid, 0.0), score)
        ordered = sorted(unique.items(), key=lambda item: (-item[1], item[0]))
        if len(ordered) > max_per_node:
            stats["truncated"] += len(ordered) - max_per_node
        cleaned[cid] = [by_id[nid]["canonical_term"] for nid, _ in ordered[:max_per_node]]
    return cleaned, stats


def clean_catalog(
    concepts: list[dict[str, Any]],
    *,
    similarity_threshold: float = 0.05,
    max_related: int = 8,
    max_confusable: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return a cleaned deep copy of ``concepts`` plus a summary report."""
    cleaned_in = json.loads(json.dumps(concepts, ensure_ascii=False))
    report: dict[str, Any] = {
        "total_concepts": len(cleaned_in),
        "translation_fixes": {},
        "merged_entry_fixes": [],
        "definition_fixes": [],
        "aliases": {"removed": 0, "removed_by_reason": {}},
        "slang": {"removed": 0, "removed_by_reason": {}},
        "search_keywords": {"removed": 0, "removed_by_reason": {}},
        "template_fallback_slang_filled": 0,
        "relations": {},
    }

    def _merge_reason(bucket: dict[str, int], stats: dict[str, int]) -> int:
        removed = 0
        for key, val in stats.items():
            if val:
                bucket[key] = bucket.get(key, 0) + val
                removed += val
        return removed

    # 1. Apply curated translation / definition fixes.
    for c in cleaned_in:
        cid = str(c["concept_id"])
        merged_fix = MERGED_ENTRY_FIXES.get(cid)
        if merged_fix:
            c["canonical_term"] = merged_fix["canonical_term"]
            c["chinese_term"] = merged_fix["chinese_term"]
            c["definition"] = merged_fix["definition"]
            report["merged_entry_fixes"].append(cid)
        new_zh = TERM_TRANSLATION_FIXES.get(cid)
        if new_zh:
            old_zh = normalize_text(c.get("chinese_term"))
            c["chinese_term"] = new_zh
            report["translation_fixes"][cid] = {"old": old_zh, "new": new_zh}
            if old_zh:
                for field in ("aliases", "search_keywords"):
                    vals = list(c.get(field) or [])
                    replaced = [new_zh if normalize_text(v) == old_zh else v for v in vals]
                    if new_zh not in [normalize_text(v) for v in replaced]:
                        replaced.append(new_zh)
                    c[field] = replaced
                for rec in c.get("slang_records") or []:
                    if normalize_text(rec.get("expr")) == old_zh:
                        rec["expr"] = new_zh
        if cid in DEFINITION_FIXES:
            c["definition"] = DEFINITION_FIXES[cid]
            report["definition_fixes"].append(cid)

    # 2. Normalize and clean aliases / slang / search keywords.
    for c in cleaned_in:
        c["canonical_term"] = normalize_text(c.get("canonical_term"))
        c["chinese_term"] = normalize_text(c.get("chinese_term"))
        c["definition"] = normalize_text(c.get("definition"))
        fallback_terms = [c["chinese_term"], c["canonical_term"]]
        aliases, a_stats = clean_term_list(
            list(c.get("aliases") or []),
            max_len=80,
            reject_sentence_punct=True,
            fallback=next((x for x in fallback_terms if x), None),
        )
        c["aliases"] = aliases
        report["aliases"]["removed"] += _merge_reason(report["aliases"]["removed_by_reason"], a_stats)

        slang, s_stats = clean_term_list(
            list(c.get("slang") or []),
            max_len=120,
            reject_sentence_punct=False,
        )
        c["slang"] = slang
        report["slang"]["removed"] += _merge_reason(report["slang"]["removed_by_reason"], s_stats)

        keywords, k_stats = clean_term_list(
            list(c.get("search_keywords") or []),
            max_len=100,
            reject_sentence_punct=True,
            fallback=c["canonical_term"],
        )
        c["search_keywords"] = keywords
        report["search_keywords"]["removed"] += _merge_reason(
            report["search_keywords"]["removed_by_reason"], k_stats
        )

        # Keep slang_records aligned with cleaned slang values, preserving provenance.
        old_records = [r for r in (c.get("slang_records") or []) if isinstance(r, dict)]
        rec_by_expr = {normalize_text(r.get("expr")).lower(): r for r in old_records}
        dropped_all = c.get("slang_source") == "template_fallback" or any(
            "fallback" in str(r.get("source", "")).lower() for r in old_records
        )
        if dropped_all and c.get("domain") == "visual_design":
            generated = _generate_fallback_slang(c["chinese_term"], c["canonical_term"])
            c["slang"] = generated
            c["slang_records"] = [
                {
                    "expr": expr,
                    "register": "community_slang",
                    "source": "DevLex v4 deterministic visual slang (rule-based)",
                    "recorded_at": "2026-12",
                }
                for expr in generated
            ]
            c["slang_source"] = "deterministic_rule_v4"
            report["template_fallback_slang_filled"] += 1
        else:
            new_records: list[dict[str, Any]] = []
            seen_expr: set[str] = set()
            for expr in c["slang"]:
                key = expr.lower()
                if key in seen_expr:
                    continue
                seen_expr.add(key)
                rec = rec_by_expr.get(key)
                if rec is None:
                    rec = {
                        "expr": expr,
                        "register": "community_slang",
                        "source": c.get("slang_source")
                        or ("DevLex Curated" if c.get("status") == "verified" else "Web-extracted candidate"),
                        "recorded_at": "2026-12",
                    }
                else:
                    rec = {**rec, "expr": expr}
                new_records.append(rec)
            c["slang_records"] = new_records

    # 3. Resolve and clean taxonomy relation lists against the cleaned catalog.
    index = _concept_index(cleaned_in)
    for field, max_n in (("related_terms", max_related), ("confusable_terms", max_confusable)):
        cleaned_edges, rel_stats = _clean_relation_edges(
            cleaned_in,
            field,
            similarity_threshold=similarity_threshold,
            max_per_node=max_n,
            index=index,
        )
        for c in cleaned_in:
            c[field] = cleaned_edges.get(str(c["concept_id"]), [])
        report["relations"][field] = {
            **rel_stats,
            "refs_after": sum(len(c.get(field) or []) for c in cleaned_in),
        }

    # 4. Final cleanup of relation terms (they now refer to canonical terms, may
    # contain punctuation from canonical names).
    for c in cleaned_in:
        for field in ("related_terms", "confusable_terms"):
            terms: list[str] = []
            seen_terms: set[str] = set()
            for raw in c.get(field) or []:
                term = normalize_text(raw)
                key = term.lower()
                if term and key not in seen_terms:
                    seen_terms.add(key)
                    terms.append(term)
            c[field] = terms
    return cleaned_in, report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-dir", default="data/concepts_v3")
    parser.add_argument("--similarity-threshold", type=float, default=0.05)
    parser.add_argument("--max-related", type=int, default=8)
    parser.add_argument("--max-confusable", type=int, default=6)
    parser.add_argument("--report", default=None, help="Optional JSON path for the cleaning report.")
    parser.add_argument("--dry-run", action="store_true", help="Scan and report without writing files.")
    args = parser.parse_args(argv)

    base = Path(args.catalog_dir)
    files = sorted(base.glob("*.json"))
    if not files:
        raise SystemExit(f"No catalog JSON files found under {base}")
    all_concepts: list[dict[str, Any]] = []
    files_by_domain: dict[str, tuple[Path, list[dict[str, Any]]]] = {}
    for path in files:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"{path} must contain a JSON list")
        all_concepts.extend(rows)
        files_by_domain[path.stem] = (path, rows)

    cleaned, report = clean_catalog(
        all_concepts,
        similarity_threshold=args.similarity_threshold,
        max_related=args.max_related,
        max_confusable=args.max_confusable,
    )
    report["dry_run"] = bool(args.dry_run)

    if not args.dry_run:
        cleaned_by_domain = {str(c["domain"]): [] for c in cleaned}
        for c in cleaned:
            cleaned_by_domain[str(c["domain"])].append(c)
        for domain, (path, _rows) in files_by_domain.items():
            rows_out = cleaned_by_domain.get(domain, [])
            path.write_text(json.dumps(rows_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # Validate the written catalog with the canonical loader.
        load_concepts(base)

    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        Path(args.report).write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
