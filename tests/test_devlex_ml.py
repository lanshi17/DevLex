"""Unit and integration tests for DevLex Python ML, SQLite FTS5 + Dense hybrid
retriever, MCP `resolve_term` server, and PEFT checkpoint compatibility.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch
import yaml

from devlex_ml.build_dataset import build_datasets  # noqa: E402
from devlex_ml.collect_external_data import (  # noqa: E402
    build_concept_term_index,
    first_markdown_paragraph,
    match_concept_ids,
    norm_key,
    parse_frontmatter,
)
from devlex_ml.eval_encoder import bootstrap_ci  # noqa: E402
from devlex_ml.eval_retriever import evaluate_retriever  # noqa: E402
from devlex_ml.label_stackoverflow import label_queries  # noqa: E402
from devlex_ml.catalog import (  # noqa: E402
    CATALOG_PROFILES,
    DEFAULT_ADAPTER_REPO,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_CATALOG_PROFILE,
    DEFAULT_MODEL_TIER,
    DEFAULT_RERANKER_MODEL,
    DOMAINS,
    MODEL_TIERS,
    detect_model_family,
    format_passage_for_model,
    format_query_for_model,
    load_concepts,
    resolve_concepts_dir,
)
from devlex_ml.index_sqlite import build_sqlite_index  # noqa: E402
from devlex_ml.mcp_server import DevLexMCPServer  # noqa: E402
from devlex_ml.reranker import Qwen3Reranker  # noqa: E402
from devlex_ml.retriever import DevLexRetriever  # noqa: E402
from devlex_ml.train_encoder import default_lora_target_modules, pooling_for_family  # noqa: E402


class DevLexMLTests(unittest.TestCase):
    def test_catalog_covers_six_domains_and_schema(self) -> None:
        concepts = load_concepts()
        self.assertEqual(DEFAULT_CATALOG_PROFILE, "v3")
        self.assertEqual(set(CATALOG_PROFILES), {"verified", "v3"})
        self.assertEqual(resolve_concepts_dir(), ROOT / "data" / "concepts_v3")
        self.assertEqual(len(concepts), 3000)
        present = {c["domain"] for c in concepts}
        self.assertEqual(present, set(DOMAINS.keys()))
        self.assertEqual(
            {d: sum(1 for c in concepts if c["domain"] == d) for d in DOMAINS},
            {d: 500 for d in DOMAINS},
        )
        status_counts = {
            s: sum(1 for c in concepts if c.get("status") == s)
            for s in ("verified", "web_extracted_candidate")
        }
        self.assertEqual(status_counts, {"verified": 300, "web_extracted_candidate": 2700})
        self.assertTrue(all(str(c.get("chinese_term") or "").strip() for c in concepts))
        ids = {c["concept_id"] for c in concepts}
        for must_have in (
            "ai.vibe_coding",
            "ai.context_engineering",
            "ai.harness_engineering",
            "se.technical_debt",
            "se.legacy_code",
            "fe.component_composition",
            "visual.glassmorphism",
            "visual.hierarchy",
            "visual.whitespace",
            "ux.affordance",
            "ux.progressive_disclosure",
            "slang.rubber_duck_debugging",
        ):
            self.assertIn(must_have, ids)
        verified = load_concepts(profile="verified")
        self.assertEqual(len(verified), 300)
        self.assertEqual(
            {d: sum(1 for c in verified if c["domain"] == d) for d in DOMAINS},
            {d: 50 for d in DOMAINS},
        )

    def test_model_tiers_and_default_stack(self) -> None:
        self.assertEqual(set(MODEL_TIERS), {"budget", "balanced", "quality"})
        self.assertEqual(DEFAULT_MODEL_TIER, "quality")
        self.assertEqual(DEFAULT_EMBEDDING_MODEL, "nvidia/Nemotron-3-Embed-8B-BF16")
        self.assertEqual(DEFAULT_RERANKER_MODEL, "Qwen/Qwen3-Reranker-0.6B")
        self.assertEqual(DEFAULT_ADAPTER_REPO, "lanshi/devlex-v3-nemotron-3-embed-8b-lora")
        self.assertEqual(MODEL_TIERS["budget"]["embedding"], "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(MODEL_TIERS["quality"]["reranker"], "Qwen/Qwen3-Reranker-0.6B")
        self.assertEqual(MODEL_TIERS["budget"]["adapter"], "lanshi/devlex-qwen3-emb-0.6b-lora")
        self.assertEqual(MODEL_TIERS["balanced"]["adapter"], "lanshi/devlex-qwen3-emb-4b-lora")
        self.assertEqual(MODEL_TIERS["quality"]["adapter"], "lanshi/devlex-v3-nemotron-3-embed-8b-lora")
        self.assertEqual(detect_model_family("nvidia/Nemotron-3-Embed-8B-BF16"), "nemotron")
        self.assertTrue(
            format_passage_for_model(
                {
                    "canonical_term": "Glassmorphism",
                    "chinese_term": "玻璃拟态",
                    "domain": "visual_design",
                    "concept_type": "visual_style",
                    "definition": "Frosted translucent surfaces.",
                },
                family="nemotron",
            ).startswith("passage: ")
        )
        self.assertEqual(format_query_for_model("毛玻璃效果", family="nemotron"), "query: 毛玻璃效果")
        self.assertEqual(pooling_for_family("nemotron"), "mean")
        self.assertEqual(
            default_lora_target_modules("nemotron"),
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.assertEqual(default_lora_target_modules("e5"), ["query", "key", "value", "dense"])
        tier_configs = {
            "budget": ROOT / "cluster" / "qwen3_embedding_0.6b.yaml",
            "balanced": ROOT / "cluster" / "qwen3_embedding_4b_gpu3.yaml",
            "quality": ROOT / "cluster" / "nemotron_3_embed_8b_gpu3.yaml",
        }
        for tier, path in tier_configs.items():
            self.assertTrue(path.is_file(), path)
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            expected = MODEL_TIERS[tier]["embedding"].rsplit("/", 1)[-1].lower()
            actual = cfg["model"]["name_or_path"].rsplit("/", 1)[-1].lower()
            if tier == "budget":
                self.assertIn("qwen3-embedding-0.6b", cfg["model"]["name_or_path"].lower())
            else:
                self.assertEqual(actual, expected, tier)

    def test_extra_train_queries_append_to_train(self) -> None:
        extra_path = ROOT / "data" / "external" / "ai_vague_queries_300.jsonl"
        self.assertTrue(extra_path.is_file())
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            tmp_path = Path(tmp)
            extra = tmp_path / "extra.jsonl"
            extra.write_text("\n".join(extra_path.read_text(encoding="utf-8").splitlines()[:5]) + "\n", encoding="utf-8")
            out = tmp_path / "out"
            summary = build_datasets(output_dir=out, total_train=200, seed=7, extra_train_queries_path=extra, write_eval_benchmark=False)
            self.assertEqual(summary["train_count"], 205)
            self.assertEqual(summary["extra_train_count"], 5)
            self.assertEqual(summary["extra_train_category_counts"], {"ai_vague_simulated": 5})
            self.assertFalse((out / "eval_benchmark.jsonl").exists())

    def test_dataset_ratios_and_hard_negatives(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            summary = build_datasets(output_dir=tmp, total_train=200, seed=7)
            self.assertEqual(summary["train_count"], 200)
            self.assertGreaterEqual(summary["eval_benchmark_count"], 300)
            self.assertGreaterEqual(min(summary["benchmark_task_counts"].values()), 50)
            self.assertEqual(sum(summary["benchmark_task_counts"].values()), summary["eval_benchmark_count"])
            ratios = summary["train_category_ratios"]
            self.assertAlmostEqual(ratios["zh_colloquial"], 0.35, places=2)
            self.assertAlmostEqual(ratios["dev_slang"], 0.25, places=2)
            self.assertAlmostEqual(ratios["design_description"], 0.20, places=2)
            self.assertAlmostEqual(ratios["en_alias_abbr"], 0.10, places=2)
            self.assertAlmostEqual(ratios["confusable_contrast"], 0.10, places=2)
            self.assertEqual(summary["hard_negative_coverage"], 1.0)
            self.assertEqual(summary["train_unique_raw_queries"], 200)

    def test_committed_benchmark_is_stratified_and_valid(self) -> None:
        bench_path = ROOT / "data" / "training" / "eval_benchmark.jsonl"
        rows = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        concept_ids = {c["concept_id"] for c in load_concepts(profile="verified")}
        self.assertGreaterEqual(len(rows), 300)
        self.assertEqual(len(rows), len({r["query"] for r in rows}))
        task_counts = {
            t: sum(1 for r in rows if r["task"] == t)
            for t in ("one_to_one", "disambiguation", "one_to_many", "reverse_search")
        }
        self.assertTrue(all(count >= 50 for count in task_counts.values()), task_counts)
        for row in rows:
            self.assertTrue(set(row["expected_ids"]) <= concept_ids, row["query"])
            self.assertTrue(set(row.get("hard_negative_ids", [])) <= concept_ids, row["query"])
            self.assertIn(row.get("source"), {"curated", "heldout_template"})
        one_to_one_covered = {cid for r in rows if r["task"] == "one_to_one" for cid in r["expected_ids"]}
        self.assertEqual(one_to_one_covered, concept_ids)

    def test_bootstrap_ci_is_deterministic_and_bounded(self) -> None:
        scores = [
            {"r1": 1.0, "ndcg5": 1.0},
            {"r1": 0.0, "ndcg5": 0.5},
            {"r1": 1.0, "ndcg5": 0.8},
            {"r1": 1.0, "ndcg5": 0.9},
        ]
        first = bootstrap_ci(scores, n_resamples=400, seed=9)
        second = bootstrap_ci(scores, n_resamples=400, seed=9)
        self.assertEqual(first, second)
        self.assertEqual(bootstrap_ci([]), {})
        for stats in first.values():
            self.assertLessEqual(stats["ci95_low"], stats["mean"])
            self.assertGreaterEqual(stats["ci95_high"], stats["mean"])

    def test_external_collector_parsers_and_manifest(self) -> None:
        fields, body = parse_frontmatter("---\ntitle: Middleware\nslug: Glossary/Middleware\n---\n\nMiddleware connects components.\n")
        self.assertEqual(fields["title"], "Middleware")
        self.assertEqual(first_markdown_paragraph(body), "Middleware connects components.")
        self.assertEqual(norm_key("AI-Assisted Programming"), "aiassistedprogramming")
        concepts = load_concepts(profile="verified")
        index = build_concept_term_index(concepts)
        self.assertIn("fe.accessibility", match_concept_ids(["Web Accessibility"], index))
        manifest_path = ROOT / "data" / "external" / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["concept_count"], len(concepts))
        sources = {s["name"]: s for s in manifest["sources"]}
        self.assertTrue(
            {"wikidata", "wikipedia", "wiktionary", "mdn-glossary", "github-glossaries", "stackoverflow", "alias_candidates"}
            <= set(sources)
        )
        for name, source in sources.items():
            path = ROOT / "data" / "external" / source["file"]
            self.assertTrue(path.is_file(), name)
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), source["rows"], name)

    def test_stackoverflow_labeler_and_training_integration(self) -> None:
        concepts = load_concepts(profile="verified")
        sample_queries = [
            {
                "question_id": 1,
                "query": "How to mock void methods with Mockito",
                "title": "How to mock void methods with Mockito",
                "tags": ["java", "unit-testing", "mockito"],
                "domains": ["software_engineering"],
                "link": "https://stackoverflow.com/questions/1",
                "license": "CC BY-SA 4.0",
            }
        ]
        labeled, candidates, summary = label_queries(sample_queries, concepts)
        self.assertEqual(labeled[0]["concept_id"], "se.mocking")
        self.assertEqual(summary["status_counts"]["auto_labeled"], 1)
        self.assertEqual(candidates[0]["label_status"], "auto_labeled")

        labeled_path = ROOT / "data" / "external" / "stackoverflow_labeled.jsonl"
        self.assertTrue(labeled_path.is_file())
        rows = [json.loads(line) for line in labeled_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 100)
        picked = []
        seen = set()
        for row in rows:
            if row["concept_id"] in seen:
                continue
            seen.add(row["concept_id"])
            picked.append(row)
            if len(picked) >= 12:
                break
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            ext_path = Path(tmp) / "external.jsonl"
            ext_path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in picked) + "\n",
                encoding="utf-8",
            )
            summary = build_datasets(output_dir=tmp, total_train=120, seed=13, external_queries_path=ext_path)
            self.assertEqual(summary["external_train_count"] + summary["external_val_count"], len(picked))
            self.assertGreater(summary["external_train_count"], 0)
            self.assertGreater(summary["external_val_count"], 0)
            self.assertEqual(summary["train_category_counts"]["stackoverflow_real"], summary["external_train_count"])
            train_rows = [
                json.loads(line)
                for line in (Path(tmp) / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            external_rows = [r for r in train_rows if r["category"] == "stackoverflow_real"]
            self.assertEqual(len(external_rows), summary["external_train_count"])
            self.assertTrue(all(r["source"] == "stackexchange:stackoverflow" for r in external_rows))

    def test_sqlite_fts5_and_mcp_resolve_term(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            db = Path(tmp) / "test.sqlite"
            build_sqlite_index(db_path=db, base_model=None)
            ret = DevLexRetriever(db, enable_dense=False)
            try:
                srv = DevLexMCPServer(ret)
                init_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                self.assertEqual(init_resp["result"]["serverInfo"]["name"], "devlex")

                tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                self.assertEqual(tools_resp["result"]["tools"][0]["name"], "resolve_term")

                call_resp = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "resolve_term", "arguments": {"query": "毛玻璃效果", "top_k": 3}},
                    }
                )
                payload = call_resp["result"]["structuredContent"]
                self.assertEqual(payload["results"][0]["concept_id"], "visual.glassmorphism")
                self.assertEqual(payload["catalog_concepts"], 3000)

                rev_resp = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "resolve_term",
                            "arguments": {
                                "query": "我想让页面有那种苹果官网一样的高级、干净、通透的感觉",
                                "mode": "reverse",
                                "top_k": 5,
                            },
                        },
                    }
                )
                rev_payload = rev_resp["result"]["structuredContent"]
                self.assertIn("suggested_search_keywords", rev_payload)
                self.assertGreater(len(rev_payload["suggested_search_keywords"]["general_english"]), 0)
            finally:
                ret.close()

    def test_hybrid_sqlite_index_if_present(self) -> None:
        db = ROOT / "artifacts" / "devlex.sqlite"
        if not db.is_file():
            self.skipTest("artifacts/devlex.sqlite not built yet")
        ret = DevLexRetriever(db, enable_dense=True)
        try:
            res = ret.resolve("这个页面看起来很土，不够高级", domain="visual_design", top_k=5)
            ids = {r["concept_id"] for r in res["results"]}
            self.assertGreaterEqual(
                len(ids.intersection({"visual.hierarchy", "visual.typography", "visual.whitespace", "visual.consistency", "visual.low_fidelity_anti"})),
                3,
                f"Expected >=3 visual concepts, got {ids}",
            )
            res2 = ret.resolve("给 AI 喂上下文", top_k=3)
            self.assertEqual(res2["results"][0]["concept_id"], "ai.context_engineering")
        finally:
            ret.close()

    def test_optional_cross_encoder_reranker_reorders_candidates(self) -> None:
        class ReverseReranker:
            model_name = "fake-cross-encoder"

            def score(self, query: str, passages: list[str]) -> list[float]:
                return [float(i) for i in range(len(passages))]

        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            db = Path(tmp) / "rerank.sqlite"
            build_sqlite_index(
                db_path=db,
                concepts_dir=ROOT / "data" / "concepts",
                base_model=None,
            )
            baseline_ret = DevLexRetriever(db, enable_dense=False, candidate_k=10)
            try:
                baseline = baseline_ret.resolve("页面 布局 卡片 效果", top_k=10)["results"]
            finally:
                baseline_ret.close()
            self.assertGreater(len(baseline), 2)

            reranked_ret = DevLexRetriever(
                db,
                enable_dense=False,
                reranker=ReverseReranker(),
                candidate_k=10,
            )
            try:
                payload = reranked_ret.resolve("页面 布局 卡片 效果", top_k=3)
            finally:
                reranked_ret.close()
            self.assertEqual(payload["reranker"], "fake-cross-encoder")
            expected = [r["concept_id"] for r in reversed(baseline)][:3]
            actual = [r["concept_id"] for r in payload["results"]]
            self.assertEqual(actual, expected)
            self.assertTrue(all(r["signals"]["rerank_score"] is not None for r in payload["results"]))

    def test_retriever_benchmark_evaluation_smoke(self) -> None:
        rows = [
            json.loads(line)
            for line in (ROOT / "data" / "training" / "eval_benchmark.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[:5]
            if line.strip()
        ]
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            db = Path(tmp) / "retriever_eval.sqlite"
            build_sqlite_index(
                db_path=db,
                concepts_dir=ROOT / "data" / "concepts",
                base_model=None,
            )
            ret = DevLexRetriever(db, enable_dense=False)
            try:
                report = evaluate_retriever(ret, rows, top_k=5)
            finally:
                ret.close()
        self.assertEqual(report["benchmark_count"], len(rows))
        self.assertIn("r1", report["benchmark_overall"])
        self.assertIn("benchmark_by_task", report)
        self.assertIn("benchmark_ci95", report)
        self.assertIn("benchmark_by_task_ci95", report)
        for stats in report["benchmark_ci95"].values():
            self.assertLessEqual(stats["ci95_low"], stats["mean"])
            self.assertGreaterEqual(stats["ci95_high"], stats["mean"])

    def test_qwen3_reranker_yes_no_probability_scoring(self) -> None:
        class FakeTokenizer:
            pad_token_id = 0
            eos_token_id = 0

            def encode(self, text: str, **kwargs) -> list[int]:
                return [3, 4] if "long" in text else [4]

        class FakeCausalModel:
            def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                batch, width = input_ids.shape
                logits = torch.zeros(batch, width, 16)
                logits[0, -1, 5] = 2.0
                logits[0, -1, 6] = 0.0
                logits[1, -1, 5] = 0.0
                logits[1, -1, 6] = 2.0
                return SimpleNamespace(logits=logits)

        reranker = object.__new__(Qwen3Reranker)
        reranker.model_name = "fake-qwen3-reranker"
        reranker.instruct = "retrieve relevant concepts"
        reranker.max_length = 128
        reranker.device = torch.device("cpu")
        reranker.tokenizer = FakeTokenizer()
        reranker.model = FakeCausalModel()
        reranker.prefix_ids = [1]
        reranker.suffix_ids = [2]
        reranker.true_id = 5
        reranker.false_id = 6

        scores = reranker.score("query", ["short passage", "long passage"])
        self.assertAlmostEqual(scores[0], 0.880797, places=5)
        self.assertAlmostEqual(scores[1], 0.119203, places=5)
        self.assertEqual(reranker.score("query", []), [])

    def test_cluster_sbatch_syntax_is_valid(self) -> None:
        sbatch = ROOT / "cluster" / "job.sbatch"
        self.assertTrue(sbatch.is_file())
        proc = subprocess.run(["bash", "-n", str(sbatch)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
