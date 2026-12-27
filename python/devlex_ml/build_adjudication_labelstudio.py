"""Build local Label Studio adjudication JSON for DevLex-Real-v5.

Reads the 188-row v5 adjudication queue and emits:
- `labelstudio_adjudication_tasks.json` (Label Studio import payload)
- `labelstudio_adjudication_config.xml` (labeling interface)
- `labelstudio_adjudication_project.json` (project metadata + manifest)

This script is local-only; it does not contact or mutate the Label Studio
platform. Upload remains an explicit operator action.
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

from devlex_ml.catalog import repo_root

DEFAULT_PROJECT_TITLE = "DevLex-Real-v5 术语双标仲裁 v1（188 条）"

ADJUDICATION_LABEL_CONFIG = """<View>
  <Header value="DevLex-Real-v5 术语双标仲裁 v1（188 条）" />
  <Header value="仲裁说明：对比标注 A/B 的原始 concept_id 与映射后 catalog 结果；选择最终裁决，并填写最终期望概念（DevLex v3_ext 3,028 概念库的 concept_id 或 canonical_term，多个用英文逗号或换行分隔）。" />
  <Text name="meta" value="$meta" />
  <Header value="查询文本" />
  <Text name="query" value="$query" />

  <Header value="标注 A" />
  <Text name="a_task_domain_conf" value="$a_task_domain_conf" />
  <Text name="a_raw_ids" value="$a_raw_ids" />
  <Text name="a_mapped_ids" value="$a_mapped_ids" />
  <Text name="a_unresolved" value="$a_unresolved" />
  <Text name="a_aliases" value="$a_aliases" />
  <Text name="a_notes" value="$a_notes" />

  <Header value="标注 B" />
  <Text name="b_task_domain_conf" value="$b_task_domain_conf" />
  <Text name="b_raw_ids" value="$b_raw_ids" />
  <Text name="b_mapped_ids" value="$b_mapped_ids" />
  <Text name="b_unresolved" value="$b_unresolved" />
  <Text name="b_aliases" value="$b_aliases" />
  <Text name="b_notes" value="$b_notes" />

  <Header value="1. 仲裁决定（单选）" />
  <Choices name="decision" toName="query" choice="single" required="true">
    <Choice value="use_a" />
    <Choice value="use_b" />
    <Choice value="merge_a_b" />
    <Choice value="replace_with_new" />
    <Choice value="catalog_gap" />
  </Choices>

  <Header value="2. 最终期望概念（必填）" />
  <TextArea name="expected_ids" toName="query" required="true" rows="3"
    placeholder="例如: se.http_caching, se.cache_control" />

  <Header value="3. 任务类型（单选）" />
  <Choices name="task" toName="query" choice="single" required="true">
    <Choice value="one_to_one" />
    <Choice value="one_to_many" />
    <Choice value="n_to_one" />
    <Choice value="disambiguation" />
    <Choice value="reverse_search" />
  </Choices>

  <Header value="4. 领域（单选）" />
  <Choices name="domain" toName="query" choice="single" required="true">
    <Choice value="ai_agent" />
    <Choice value="software_engineering" />
    <Choice value="frontend_architecture" />
    <Choice value="visual_design" />
    <Choice value="ui_ux" />
    <Choice value="community_slang" />
    <Choice value="multiple" />
    <Choice value="unknown" />
  </Choices>

  <Header value="5. 置信度" />
  <Choices name="confidence" toName="query" choice="single" required="true">
    <Choice value="high" />
    <Choice value="medium" />
    <Choice value="low" />
  </Choices>

  <Header value="6. 仲裁理由 / 备注" />
  <TextArea name="notes" toName="query" required="false" rows="3" />
</View>
"""


def _join_list(values: Any) -> str:
    if isinstance(values, list):
        return ", ".join(str(x) for x in values if str(x).strip())
    return str(values or "")


def build_adjudication_data(row: dict[str, Any]) -> dict[str, str]:
    domains = row.get("source_domains") or []
    domains_text = ", ".join(str(x) for x in domains) if isinstance(domains, list) else str(domains)
    meta = (
        f"query_id: {row.get('query_id', '')} | merge_status: {row.get('merge_status', '')} | "
        f"reason: {row.get('adjudication_reason', '')} | domains: {domains_text} | "
        f"source: {row.get('source', '')} | license: {row.get('license', '')} | "
        f"link: {row.get('link', '')}"
    )
    a_task_conf = (
        f"task={row.get('task_a', '')} | domain={row.get('domain_a', '')} | "
        f"confidence={row.get('confidence_a', '')}"
    )
    b_task_conf = (
        f"task={row.get('task_b', '')} | domain={row.get('domain_b', '')} | "
        f"confidence={row.get('confidence_b', '')}"
    )
    return {
        "query_id": str(row.get("query_id", "")),
        "query": str(row.get("query", "")),
        "source": str(row.get("source", "")),
        "license": str(row.get("license", "")),
        "link": str(row.get("link", "")),
        "meta": meta,
        "a_task_domain_conf": a_task_conf,
        "a_raw_ids": _join_list(row.get("raw_ids_a")),
        "a_mapped_ids": _join_list(row.get("mapped_ids_a")),
        "a_unresolved": _join_list(row.get("unresolved_a")),
        "a_aliases": _join_list(row.get("aliases_a")),
        "a_notes": str(row.get("notes_a", "")),
        "b_task_domain_conf": b_task_conf,
        "b_raw_ids": _join_list(row.get("raw_ids_b")),
        "b_mapped_ids": _join_list(row.get("mapped_ids_b")),
        "b_unresolved": _join_list(row.get("unresolved_b")),
        "b_aliases": _join_list(row.get("aliases_b")),
        "b_notes": str(row.get("notes_b", "")),
    }


def build_labelstudio_adjudication(
    queue_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    project_title: str = DEFAULT_PROJECT_TITLE,
) -> dict[str, Any]:
    root = repo_root()
    queue_file = (
        Path(queue_path)
        if queue_path
        else root / "data" / "eval_v5" / "devlex_real_v5_adjudication_queue.jsonl"
    )
    out = Path(out_dir) if out_dir else root / "data" / "eval_v5"
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in queue_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = [{"data": build_adjudication_data(row)} for row in rows]
    breakdown = Counter(str(row.get("adjudication_reason", "")) for row in rows)
    tasks_path = out / "labelstudio_adjudication_tasks.json"
    config_path = out / "labelstudio_adjudication_config.xml"
    project_path = out / "labelstudio_adjudication_project.json"
    tasks_path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    config_path.write_text(ADJUDICATION_LABEL_CONFIG, encoding="utf-8")
    project = {
        "title": project_title,
        "description": (
            "DevLex-Real-v5 third-round terminology adjudication: resolve 79 both-mapped "
            "conflicts and review 109 single-annotator-mapped rows; source query provenance "
            "and dual annotation evidence are retained in each task."
        ),
        "label_config": ADJUDICATION_LABEL_CONFIG,
        "expert_instruction": (
            "先阅读查询与 A/B 原始/映射标签，再选择 decision 并填写最终 expected_ids。"
            "优先保留 v3_ext catalog 内可检索的 concept_id；如均不准确可填写新 canonical term "
            "并选择 catalog_gap 或 replace_with_new。"
        ),
        "show_instruction": True,
        "show_skip_button": True,
        "enable_empty_annotation": False,
        "maximum_annotations": 1,
        "sampling": "Sequential sampling",
        "task_count": len(tasks),
        "task_file": tasks_path.name,
        "config_file": config_path.name,
        "source_queue": str(queue_file),
        "adjudication_breakdown": dict(breakdown),
        "upload_status": "not_uploaded_local_json_only",
    }
    project_path.write_text(
        json.dumps(project, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "task_count": len(tasks),
        "adjudication_breakdown": dict(breakdown),
        "tasks_file": str(tasks_path),
        "config_file": str(config_path),
        "project_file": str(project_path),
        "upload_status": "not_uploaded_local_json_only",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--project-title", default=DEFAULT_PROJECT_TITLE)
    args = parser.parse_args(argv)
    manifest = build_labelstudio_adjudication(
        queue_path=args.queue,
        out_dir=args.out_dir,
        project_title=args.project_title,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
