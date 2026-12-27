"""Upload the DevLex-Real dual-annotation template to a Label Studio instance."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PROJECT_TITLE = "DevLex-Real 术语双标盲标 v1（500 条）"

LABEL_CONFIG = """<View>
  <Header value="DevLex-Real 真实开发者查询 — 受控术语双标标注 v1" />
  <Header value="标注说明：阅读查询，选择任务类型与领域，并填写最匹配的 DevLex 3,000 概念库 concept_id（多个用英文逗号或换行分隔）。可用 concept_id 或 canonical_term。" />
  <Text name="meta" value="$meta" />
  <Header value="查询文本" />
  <Text name="query" value="$query" />

  <Header value="1. 任务类型（单选）" />
  <Choices name="task" toName="query" choice="single" required="true">
    <Choice value="one_to_one" />
    <Choice value="one_to_many" />
    <Choice value="n_to_one" />
    <Choice value="disambiguation" />
    <Choice value="reverse_search" />
  </Choices>

  <Header value="2. 领域（单选）" />
  <Choices name="domain" toName="query" choice="single">
    <Choice value="ai_agent" />
    <Choice value="software_engineering" />
    <Choice value="frontend_architecture" />
    <Choice value="visual_design" />
    <Choice value="ui_ux" />
    <Choice value="community_slang" />
    <Choice value="multiple" />
    <Choice value="unknown" />
  </Choices>

  <Header value="3. 期望概念（必填）：concept_id 或 canonical_term，多个用逗号/换行分隔" />
  <TextArea name="expected_ids" toName="query" required="true" rows="3"
    placeholder="例如: ai.context_engineering, visual.whitespace" />

  <Header value="4. 可接受别名/同义表达（可选）" />
  <TextArea name="accepted_aliases" toName="query" required="false" rows="2" />

  <Header value="5. 置信度" />
  <Choices name="confidence" toName="query" choice="single" required="true">
    <Choice value="high" />
    <Choice value="medium" />
    <Choice value="low" />
  </Choices>

  <Header value="6. 备注（消歧理由、边界情况、无法映射原因等）" />
  <TextArea name="notes" toName="query" required="false" rows="3" />
</View>
"""


def build_task_payload(rows: list[dict[str, Any]]) -> list[dict[str, dict[str, str]]]:
    tasks: list[dict[str, dict[str, str]]] = []
    for row in rows:
        domains = row.get("domains") or row.get("domain") or []
        if isinstance(domains, list):
            domains_text = ", ".join(str(x) for x in domains)
        else:
            domains_text = str(domains)
        meta = (
            f"query_id: {row.get('query_id', '')} | question_id: {row.get('question_id', '')} | "
            f"source: {row.get('source', '')} | license: {row.get('license', '')} | "
            f"domains: {domains_text} | link: {row.get('link', '')}"
        )
        tasks.append(
            {
                "data": {
                    "query_id": str(row.get("query_id", "")),
                    "question_id": str(row.get("question_id", "")),
                    "query": str(row.get("query", "")),
                    "source": str(row.get("source", "")),
                    "license": str(row.get("license", "")),
                    "link": str(row.get("link", "")),
                    "domains": domains_text,
                    "meta": meta,
                }
            }
        )
    return tasks


def _request(
    method: str,
    base_url: str,
    path: str,
    token: str,
    payload: Any | None = None,
    timeout: int = 120,
) -> Any:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Token {token}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=body,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:2000]
        raise RuntimeError(f"{method} {path} failed HTTP {exc.code}: {detail}") from exc


def upload_devlex_real(
    *,
    base_url: str,
    token: str,
    tasks_file: str | Path,
    project_title: str = DEFAULT_PROJECT_TITLE,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in Path(tasks_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = build_task_payload(rows)
    if not tasks:
        raise ValueError("No tasks found in template file")

    projects = _request("GET", base_url, "/api/projects?page_size=1000", token)
    existing = None
    for item in projects.get("results") or []:
        if str(item.get("title")) == project_title:
            existing = item
            break
    project: dict[str, Any]
    if existing is not None and reuse_existing:
        project = existing
        created = False
    else:
        project_payload: dict[str, Any] = {
            "title": project_title,
            "description": (
                "DevLex-Real dual blind annotation v1: 500 real Stack Overflow question titles, "
                "CC BY-SA provenance retained; annotate task type, domain, expected DevLex concept "
                "IDs, confidence and notes. Two independent annotators required for Cohen's kappa."
            ),
            "label_config": LABEL_CONFIG,
            "expert_instruction": (
                "请根据查询文本填写 expect_ids（DevLex 3,000 概念库的 concept_id 或 canonical_term），"
                "并选择 task/domain/confidence。双人独立盲标，不要参考他人结果。"
            ),
            "show_instruction": True,
            "show_skip_button": True,
            "enable_empty_annotation": False,
            "maximum_annotations": 2,
            "overlap_cohort_percentage": 100,
            "sampling": "Sequential sampling",
        }
        try:
            project = _request("POST", base_url, "/api/projects/", token, project_payload)
        except RuntimeError:
            # Older Label Studio versions may reject some optional overlap fields.
            minimal = {
                "title": project_title,
                "description": project_payload["description"],
                "label_config": LABEL_CONFIG,
                "expert_instruction": project_payload["expert_instruction"],
                "show_instruction": True,
            }
            project = _request("POST", base_url, "/api/projects/", token, minimal)
        created = True
        # Best-effort ensure dual-annotation overlap settings after creation.
        try:
            _request(
                "PATCH",
                base_url,
                f"/api/projects/{project['id']}",
                token,
                {
                    "maximum_annotations": 2,
                    "overlap_cohort_percentage": 100,
                    "show_overlap_first": False,
                },
            )
        except RuntimeError:
            pass

    project_id = int(project["id"])
    current = _request("GET", base_url, f"/api/projects/{project_id}", token)
    task_count = int(current.get("task_number") or 0)
    import_result: Any = None
    if task_count == 0:
        # Label Studio accepts a JSON list of task objects with {"data": {...}}.
        import_result = _request(
            "POST",
            base_url,
            f"/api/projects/{project_id}/import",
            token,
            tasks,
        )
        current = _request("GET", base_url, f"/api/projects/{project_id}", token)
        task_count = int(current.get("task_number") or 0)
    manifest = {
        "base_url": base_url,
        "project_id": project_id,
        "project_title": current.get("title", project_title),
        "created": created,
        "imported_now": import_result is not None,
        "task_count": task_count,
        "finished_task_number": int(current.get("finished_task_number") or 0),
        "total_annotations_number": int(current.get("total_annotations_number") or 0),
        "maximum_annotations": current.get("maximum_annotations"),
        "overlap_cohort_percentage": current.get("overlap_cohort_percentage"),
        "project_url": f"{base_url.rstrip('/')}/projects/{project_id}",
    }
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("LABEL_STUDIO_BASE_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--token", default=os.environ.get("LABEL_STUDIO_TOKEN", ""))
    parser.add_argument(
        "--tasks-file",
        default=str(ROOT / "data" / "eval_v4" / "devlex_real_annotation_template.jsonl"),
    )
    parser.add_argument("--project-title", default=DEFAULT_PROJECT_TITLE)
    parser.add_argument("--no-reuse", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    rows = [
        json.loads(line)
        for line in Path(args.tasks_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = build_task_payload(rows)
    if args.dry_run:
        print(json.dumps({"tasks": len(tasks), "sample": tasks[0]}, ensure_ascii=False, indent=2))
        return
    token = args.token
    if not token:
        raise SystemExit("Set --token or LABEL_STUDIO_TOKEN")
    manifest = upload_devlex_real(
        base_url=args.base_url,
        token=token,
        tasks_file=args.tasks_file,
        project_title=args.project_title,
        reuse_existing=not args.no_reuse,
    )
    out = Path(args.output) if args.output else ROOT / "data" / "eval_v4" / "labelstudio_upload_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
