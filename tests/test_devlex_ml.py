"""Unit and integration tests for DevLex Python ML, SQLite FTS5 + Dense hybrid
retriever, MCP `resolve_term` server, and PEFT checkpoint compatibility.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))

import torch
import yaml

from devlex_ml.build_dataset import build_datasets  # noqa: E402
from devlex_ml.agent_ab_eval import evaluate_agent_ab  # noqa: E402
from devlex_ml.build_devlex_real import (  # noqa: E402
    build_seed,
    cohen_kappa,
    compute_annotation_agreement,
    merge_annotations,
    read_jsonl,
)
from devlex_ml.collect_external_data import (  # noqa: E402
    build_concept_term_index,
    first_markdown_paragraph,
    match_concept_ids,
    norm_key,
    parse_frontmatter,
)
from devlex_ml.distill_teacher_scores import (  # noqa: E402
    build_teacher_cache_rows,
    fuse_teacher_scores,
)
from devlex_ml.clean_v3_catalog import clean_catalog  # noqa: E402
from devlex_ml.eval_encoder import (  # noqa: E402
    bootstrap_ci,
    classify_seen_split,
    compute_cardinality_metrics,
    compute_geometry_drift,
    evaluate_model,
    truncate_and_normalize,
)
from devlex_ml.eval_e3 import build_strategy_configs, build_sweep_configs  # noqa: E402
from devlex_ml.eval_llm_baseline import (  # noqa: E402
    build_messages,
    build_concept_lookup,
    evaluate_llm_baseline,
    extract_prediction_strings,
    map_predictions,
)
from devlex_ml.eval_retriever import evaluate_retriever  # noqa: E402
from devlex_ml.export_onnx_mrl import DevLexOnnxEncoder, export_onnx_encoder  # noqa: E402
from devlex_ml.label_stackoverflow import label_queries  # noqa: E402
from devlex_ml.upload_devlex_real_to_labelstudio import (  # noqa: E402
    DEFAULT_PROJECT_TITLE,
    LABEL_CONFIG,
    build_task_payload,
)
from devlex_ml.import_devlex_real_annotations import (  # noqa: E402
    build_label_resolver,
    parse_labelstudio_export,
    write_annotation_splits,
)
from devlex_ml.prepare_v5_benchmark import prepare_v5_benchmark  # noqa: E402
from devlex_ml.run_v5_mock_baseline import (  # noqa: E402
    build_mock_responses,
    expected_baseline_metrics,
)
from devlex_ml.build_adjudication_labelstudio import (  # noqa: E402
    ADJUDICATION_LABEL_CONFIG,
    build_labelstudio_adjudication,
)
from mock_openai_server import MockOpenAIServer  # noqa: E402
from devlex_ml.multi_concept import ORCPConfig, build_concept_graph, select_multi_concepts  # noqa: E402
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
from devlex_ml.index_sqlite import build_sqlite_index, pack_int8, unpack_int8  # noqa: E402
from devlex_ml.mcp_server import DevLexMCPServer  # noqa: E402
from devlex_ml.reranker import Qwen3Reranker  # noqa: E402
from devlex_ml.retriever import DevLexRetriever  # noqa: E402
from devlex_ml.train_encoder import (  # noqa: E402
    ContrastiveTripletDataset,
    contrastive_infonce_loss,
    default_lora_target_modules,
    geometry_preservation_loss,
    listwise_distillation_loss,
    load_teacher_score_cache,
    make_collate_fn,
    pooling_for_family,
    resolve_mrl_specs,
    run_training,
    slice_and_normalize,
)


class DevLexMLTests(unittest.TestCase):
    def test_catalog_covers_six_domains_and_schema(self) -> None:
        concepts = load_concepts()
        self.assertEqual(DEFAULT_CATALOG_PROFILE, "v3")
        self.assertEqual(set(CATALOG_PROFILES), {"verified", "v3", "v3_ext"})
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
        v3_ext = load_concepts(profile="v3_ext")
        self.assertEqual(len(v3_ext), 3028)
        ext_ids = {c["concept_id"] for c in v3_ext if c.get("status") == "human_annotation_extension"}
        self.assertEqual(len(ext_ids), 28)
        self.assertIn("se.http_caching", ext_ids)
        self.assertIn("ai.langchain", ext_ids)
        # Base v3 remains untouched and reproducible.
        self.assertEqual(len(load_concepts(profile="v3")), 3000)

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

    def test_orcp_surfaces_orthogonal_facet_and_preserves_top1(self) -> None:
        # Composite 2-facet query: 0.78 * e0 + 0.62 * e1 (normalized)
        q = torch.tensor([0.78, 0.62, 0.0, 0.0], dtype=torch.float32)
        q = q / torch.linalg.norm(q)
        # c0: primary facet e0
        # c1: near-duplicate of c0 along e0 (slightly tilts toward e2) -> Top-K picks it second!
        # c2: confusable of c0 along e0 + tiny e1
        # c3: orthogonal complementary facet e1 (related to c0) -> ORCP should pick it second!
        c0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
        c1 = torch.tensor([0.95, 0.0, 0.31, 0.0])
        c1 = c1 / torch.linalg.norm(c1)
        c2 = torch.tensor([0.92, 0.0, 0.0, 0.39])
        c2 = c2 / torch.linalg.norm(c2)
        c3 = torch.tensor([0.0, 1.0, 0.0, 0.0])
        c_embs = torch.stack([c0, c1, c2, c3])
        cids = ["c.primary", "c.near_dup", "c.confusable", "c.second_facet"]
        priors = torch.matmul(c_embs, q).tolist()

        rel_adj = {"c.primary": {"c.second_facet"}, "c.second_facet": {"c.primary"}}
        conf_adj = {"c.primary": {"c.confusable"}, "c.confusable": {"c.primary"}}

        topk_res = select_multi_concepts(
            q, cids, c_embs, priors, top_k=3, config=ORCPConfig(strategy="topk")
        )
        orcp_res = select_multi_concepts(
            q,
            cids,
            c_embs,
            priors,
            top_k=3,
            related_adj=rel_adj,
            confusable_adj=conf_adj,
            config=ORCPConfig(strategy="residual", alpha=0.80, beta=0.35, stop_ratio=0.55),
        )
        # Top-1 is strictly preserved
        self.assertEqual(topk_res["selected"][0]["concept_id"], "c.primary")
        self.assertEqual(orcp_res["selected"][0]["concept_id"], "c.primary")
        # Plain Top-K gets trapped by near-duplicate/confusable on axis e0
        self.assertNotEqual(topk_res["selected"][1]["concept_id"], "c.second_facet")
        # ORCP projects out e0 and surfaces the orthogonal complementary facet second
        self.assertEqual(orcp_res["selected"][1]["concept_id"], "c.second_facet")
        self.assertEqual(orcp_res["intent_cardinality"], "1:N")
        self.assertGreaterEqual(orcp_res["primary_count"], 2)
        # Suppressed confusable is surfaced as disambiguation warning
        warn_ids = {w["concept_id"] for w in orcp_res["suppressed_confusables"]}
        self.assertIn("c.confusable", warn_ids)

        # Sharp 1:1 query aligned purely with e0 should be detected as 1:1
        q_single = torch.tensor([1.0, 0.0, 0.0, 0.0])
        priors_single = torch.matmul(c_embs, q_single).tolist()
        single_res = select_multi_concepts(
            q_single,
            cids,
            c_embs,
            priors_single,
            top_k=3,
            related_adj=rel_adj,
            confusable_adj=conf_adj,
            config=ORCPConfig(strategy="residual", alpha=0.80, beta=0.35, stop_ratio=0.55),
        )
        self.assertEqual(single_res["selected"][0]["concept_id"], "c.primary")
        self.assertEqual(single_res["intent_cardinality"], "1:1")
        self.assertEqual(single_res["primary_count"], 1)

    def test_build_concept_graph_resolves_verified_relations(self) -> None:
        concepts = load_concepts(profile="verified")
        rel_adj, conf_adj = build_concept_graph(concepts)
        self.assertEqual(len(rel_adj), 300)
        self.assertGreater(sum(len(v) for v in rel_adj.values()), 100)
        self.assertGreater(sum(len(v) for v in conf_adj.values()), 50)
        # Symmetry check
        for u, nbrs in conf_adj.items():
            for v in nbrs:
                self.assertIn(u, conf_adj[v])

    def test_cam_loss_masks_false_hard_negatives_and_applies_confusable_margin(self) -> None:
        torch.manual_seed(0)
        q = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), dim=-1)
        p = q.clone()
        # Hard neg 0 (owned by query 0) is a genuine confusable near q0
        # Hard neg 1 (owned by query 1) happens to be concept "c0" (false negative for query 0!)
        n = torch.nn.functional.normalize(
            torch.tensor([[0.8, 0.6, 0.0], [1.0, 0.0, 0.0]]), dim=-1
        )
        cids = ["c0", "c1"]
        hn_cids = ["c_conf", "c0"]
        owners = [0, 1]

        loss_no_margin = contrastive_infonce_loss(
            q,
            p,
            n,
            cids,
            temperature=0.1,
            hard_neg_weight=1.5,
            hard_neg_concept_ids=hn_cids,
            hard_neg_owner_idx=owners,
            hard_neg_is_confusable=[False, False],
            loss_mode="cam",
            confusable_margin=0.0,
            sibling_margin=0.0,
        )
        loss_conf_margin = contrastive_infonce_loss(
            q,
            p,
            n,
            cids,
            temperature=0.1,
            hard_neg_weight=1.5,
            hard_neg_concept_ids=hn_cids,
            hard_neg_owner_idx=owners,
            hard_neg_is_confusable=[True, False],
            loss_mode="cam",
            confusable_margin=0.15,
            sibling_margin=0.0,
        )
        # Adding confusable margin on query 0's close hard negative strictly increases loss
        self.assertGreater(float(loss_conf_margin.item()), float(loss_no_margin.item()))

        # Compare false-negative masking: in standard mode, hard neg 1 (=c0) penalizes query 0;
        # in CAM mode it is masked out so loss is significantly lower when margins=0.
        loss_standard = contrastive_infonce_loss(q, p, n, cids, temperature=0.1, hard_neg_weight=1.5, loss_mode="standard")
        self.assertLess(float(loss_no_margin.item()), float(loss_standard.item()))

    def test_geometry_preservation_loss_zero_at_anchor_and_backprops(self) -> None:
        base = torch.nn.functional.normalize(
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), dim=-1
        )
        cids = ["c0", "c1", "c2"]
        zero_loss, stats0 = geometry_preservation_loss(base.clone(), base, cids, anchor_weight=0.25, rel_weight=0.25)
        self.assertAlmostEqual(float(zero_loss.item()), 0.0, places=5)
        self.assertAlmostEqual(stats0["anchor_drift"], 0.0, places=5)
        self.assertAlmostEqual(stats0["rel_kl"], 0.0, places=5)

        drifted = torch.nn.functional.normalize(
            torch.tensor([[0.7, 0.7, 0.0], [0.2, 0.9, 0.3], [0.1, 0.2, 0.95]]), dim=-1
        ).requires_grad_(True)
        loss, stats = geometry_preservation_loss(drifted, base, cids, anchor_weight=0.25, rel_weight=0.25)
        self.assertGreater(float(loss.item()), 0.0)
        self.assertGreater(stats["anchor_drift"], 0.0)
        self.assertGreater(stats["rel_kl"], 0.0)
        loss.backward()
        self.assertIsNotNone(drifted.grad)
        self.assertGreater(float(drifted.grad.abs().sum().item()), 0.0)

    def test_eval_encoder_seen_unseen_drift_and_mrl_truncation(self) -> None:
        embs = torch.tensor([[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
        trunc = truncate_and_normalize(embs, 2)
        self.assertEqual(tuple(trunc.shape), (2, 2))
        self.assertAlmostEqual(float(torch.linalg.norm(trunc[0]).item()), 1.0, places=5)

        base = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=-1)
        ft = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.6, 0.8]]), dim=-1)
        drift = compute_geometry_drift(base, ft, ["c_seen", "c_unseen"], seen_concept_ids={"c_seen"})
        self.assertAlmostEqual(drift["seen_mean_drift"], 0.0, places=5)
        self.assertGreater(drift["unseen_mean_drift"], 0.15)
        self.assertEqual(classify_seen_split(["c_seen"], {"c_seen"}), "seen")
        self.assertEqual(classify_seen_split(["c_unseen"], {"c_seen"}), "unseen")
        self.assertEqual(classify_seen_split(["c_seen", "c_unseen"], {"c_seen"}), "mixed")

        card = compute_cardinality_metrics([(True, True), (False, False), (True, False), (False, True)])
        assert card is not None
        self.assertAlmostEqual(card["f1"], 0.5, places=4)

        # Tiny deterministic fake encoder to test evaluate_model end-to-end with seen/unseen + ORCP
        class TinyTokenizer:
            def __call__(self, texts, **kwargs):
                ids = [[1 + (sum(ord(ch) for ch in t) % 7), 2] for t in texts]
                return {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.ones((len(texts), 2), dtype=torch.long),
                }

        class TinyEncoder(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(16, 8)
                torch.manual_seed(42)
                torch.nn.init.normal_(self.emb.weight)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))

        concepts = load_concepts(profile="verified")[:4]
        concepts[0]["status"] = "verified"
        concepts[1]["status"] = "web_extracted_candidate"
        concepts[2]["status"] = "web_extracted_candidate"
        concepts[3]["status"] = "web_extracted_candidate"
        bench = [
            {"query": "q_seen", "expected_ids": [concepts[0]["concept_id"]], "task": "one_to_one"},
            {
                "query": "q_unseen_multi",
                "expected_ids": [concepts[1]["concept_id"], concepts[2]["concept_id"]],
                "task": "one_to_many",
            },
        ]
        res = evaluate_model(
            TinyEncoder(),
            TinyTokenizer(),
            concepts,
            bench,
            [],
            torch.device("cpu"),
            orcp_config=ORCPConfig(strategy="residual"),
            eval_dim=4,
        )
        self.assertEqual(res["eval_dim"], 4)
        self.assertEqual(res["multi_concept_strategy"], "residual")
        self.assertEqual(res["seen_split_counts"], {"seen": 1, "unseen": 1})
        self.assertIn("seen", res["benchmark_by_seen_split"])
        self.assertIn("unseen", res["benchmark_by_seen_split"])
        self.assertIsNotNone(res["cardinality_metrics"])
        self.assertIsNotNone(res["selection_latency_ms_p50"])
        self.assertIsNotNone(res["selection_latency_ms_p95"])
        self.assertTrue(res["orcp_use_graph"])

        staged = build_strategy_configs(
            ["topk", "mmr", "residual_no_graph", "residual"],
            alpha=0.7,
            stop_ratio=0.5,
        )
        self.assertEqual(set(staged), {"topk", "mmr", "residual_no_graph", "residual"})
        self.assertFalse(staged["residual_no_graph"].use_graph)
        self.assertTrue(staged["residual"].use_graph)
        self.assertEqual(staged["residual"].alpha, 0.7)
        self.assertEqual(staged["mmr"].stop_ratio, 0.5)
        sweep = build_sweep_configs(stop_ratios=[0.2, 0.4], alphas=[0.55, 0.8], betas=[0.6])
        self.assertEqual(len(sweep), 4)
        self.assertIn("residual_stop0.4_alpha0.8_beta0.6", sweep)
        self.assertAlmostEqual(sweep["residual_stop0.4_alpha0.8_beta0.6"].stop_ratio, 0.4)

    def test_v4_cluster_configs_are_valid(self) -> None:
        v4_configs = [
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_cam_gpu3.yaml",
            ROOT / "cluster" / "nemotron_3_embed_8b_v4_cam_gpu3.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_gpcra_gpu3.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_gpcra_anchor_only_gpu1.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_gpcra_rel_only_gpu1.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_gpcra_mild_005_gpu1.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_gpcra_mild_010_gpu1.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_cam_listkd_no_mrl_gpu1.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_cam_mrl_listkd_gpu1.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_gpcra_listkd_no_mrl_gpu1.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_cam_mrl_no_kd_gpu1.yaml",
            ROOT / "cluster" / "nemotron_3_embed_8b_v4_gpcra_gpu3.yaml",
            ROOT / "cluster" / "nemotron_3_embed_8b_v4_frozen_base_gpu3.yaml",
            ROOT / "cluster" / "qwen3_embedding_0.6b_v4_mrl_listkd_gpu3.yaml",
        ]
        for path in v4_configs:
            self.assertTrue(path.is_file(), path)
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertIn(cfg["training"]["loss_mode"], {"cam", "gp_cra"})
            self.assertIn(cfg["training"]["passage_mode"], {"shared_lora", "frozen_base"})
            self.assertEqual(cfg["dataset"]["concepts_dir"], "data/concepts")

        sbatch_v4 = ROOT / "cluster" / "devlex_v4_experiment_template.sbatch"
        self.assertTrue(sbatch_v4.is_file())
        proc = subprocess.run(["bash", "-n", str(sbatch_v4)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        teacher_cfg = yaml.safe_load(
            (ROOT / "cluster" / "teacher_scores_v4_gpu3.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(teacher_cfg["dataset"]["task"], "teacher_score_cache")
        self.assertEqual(teacher_cfg["resources"]["partition"], "GPU3")
        sbatch_teacher = ROOT / "cluster" / "devlex_v4_teacher_cache.sbatch"
        self.assertTrue(sbatch_teacher.is_file())
        proc = subprocess.run(["bash", "-n", str(sbatch_teacher)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        e3_cfg = yaml.safe_load((ROOT / "cluster" / "eval_e3_v4_gpu3.yaml").read_text(encoding="utf-8"))
        self.assertEqual(e3_cfg["dataset"]["task"], "eval_e3_orcp")
        self.assertEqual(e3_cfg["resources"]["partition"], "GPU3")
        sbatch_e3 = ROOT / "cluster" / "devlex_v4_e3_eval.sbatch"
        self.assertTrue(sbatch_e3.is_file())
        proc = subprocess.run(["bash", "-n", str(sbatch_e3)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        sbatch_sweep = ROOT / "cluster" / "devlex_v4_e3_sweep.sbatch"
        self.assertTrue(sbatch_sweep.is_file())
        proc = subprocess.run(["bash", "-n", str(sbatch_sweep)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        sweep_qwen_cfg = yaml.safe_load(
            (ROOT / "cluster" / "eval_e3_sweep_qwen_v4_gpu1.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(sweep_qwen_cfg["dataset"]["task"], "eval_e3_sweep")
        self.assertEqual(sweep_qwen_cfg["resources"]["partition"], "GPU1")
        sbatch_sweep_qwen = ROOT / "cluster" / "devlex_v4_e3_sweep_qwen_gpu1.sbatch"
        self.assertTrue(sbatch_sweep_qwen.is_file())
        proc = subprocess.run(["bash", "-n", str(sbatch_sweep_qwen)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_distill_teacher_score_fusion_and_cache_builder(self) -> None:
        fused_dense = fuse_teacher_scores([0.9, 0.5, 0.1], None)
        self.assertGreater(fused_dense[0], fused_dense[1])
        self.assertGreater(fused_dense[1], fused_dense[2])

        # Reranker reverses candidate 1 and 2 with stronger weight (0.6)
        fused_both = fuse_teacher_scores([0.9, 0.5, 0.45], [0.95, 0.10, 0.80], dense_weight=0.4)
        self.assertGreater(fused_both[0], fused_both[2])
        self.assertGreater(fused_both[2], fused_both[1])

        concepts = load_concepts(profile="verified")[:5]
        cids = [c["concept_id"] for c in concepts]
        train_rows = [
            {
                "query": "query: test q0",
                "raw_query": "test q0",
                "concept_id": cids[0],
                "hard_negative_ids": [cids[1]],
            },
            {
                "query": "query: test q1",
                "raw_query": "test q1",
                "concept_id": cids[2],
                "hard_negative_ids": [cids[3]],
            },
        ]
        q_embs = torch.nn.functional.normalize(torch.eye(5)[:2], dim=-1)
        p_embs = torch.nn.functional.normalize(torch.eye(5), dim=-1)

        class FakeReranker:
            def score(self, query: str, passages: list[str], batch_size: int = 8) -> list[float]:
                return [1.0 - 0.1 * i for i in range(len(passages))]

        rows = build_teacher_cache_rows(
            train_rows,
            concepts,
            q_embs,
            p_embs,
            top_m=4,
            reranker=FakeReranker(),
            dense_weight=0.4,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["candidate_ids"][0], cids[0])
        self.assertIn(cids[1], rows[0]["candidate_ids"])
        self.assertEqual(len(rows[0]["candidate_ids"]), 4)
        self.assertEqual(len(rows[0]["teacher_scores"]), 4)
        self.assertIn("rerank_scores", rows[0])

    def test_mrl_listkd_loss_and_deduplicated_collate(self) -> None:
        specs = resolve_mrl_specs(1024, [128, 256, 512, 1024], [0.15, 0.25, 0.25, 0.35])
        self.assertEqual([d for d, _ in specs], [128, 256, 512, 1024])
        self.assertAlmostEqual(sum(w for _, w in specs), 1.0, places=5)

        q = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), dim=-1)
        # Candidate pool (B=2, M=3, D=4) with requires_grad
        cands = torch.nn.functional.normalize(
            torch.tensor(
                [
                    [[0.9, 0.1, 0.0, 0.0], [0.2, 0.9, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                    [[0.1, 0.9, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                ]
            ),
            dim=-1,
        ).requires_grad_(True)
        t_scores = torch.tensor([[2.0, 0.0, -1.0], [2.0, -0.5, -1.5]])
        cand_mask = torch.ones((2, 3), dtype=torch.bool)
        pos_slot = torch.tensor([0, 0], dtype=torch.long)

        total_mrl = torch.tensor(0.0)
        for dim, w in resolve_mrl_specs(4, [2, 4], [0.4, 0.6]):
            q_d = slice_and_normalize(q, dim)
            c_d = slice_and_normalize(cands, dim)
            kd_loss, stats = listwise_distillation_loss(q_d, c_d, t_scores, cand_mask, pos_slot)
            self.assertGreaterEqual(stats["distill_kl"], 0.0)
            self.assertGreaterEqual(stats["distill_margin_mse"], 0.0)
            total_mrl = total_mrl + w * kd_loss
        total_mrl.backward()
        self.assertIsNotNone(cands.grad)
        self.assertGreater(float(cands.grad.abs().sum().item()), 0.0)

        # Verify deduplicated batch collate with teacher score cache
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            tmp_path = Path(tmp)
            train_path = tmp_path / "train.jsonl"
            cache_path = tmp_path / "teacher.jsonl"
            train_items = [
                {
                    "query": "query: q0",
                    "raw_query": "q0",
                    "positive": "passage: C0",
                    "concept_id": "c0",
                    "domain": "ai_agent",
                    "category": "zh_colloquial",
                    "hard_negatives": ["passage: C1"],
                    "hard_negative_ids": ["c1"],
                },
                {
                    "query": "query: q1",
                    "raw_query": "q1",
                    "positive": "passage: C1",
                    "concept_id": "c1",
                    "domain": "ai_agent",
                    "category": "zh_colloquial",
                    "hard_negatives": ["passage: C2"],
                    "hard_negative_ids": ["c2"],
                },
            ]
            cache_items = [
                {
                    "query_idx": 0,
                    "raw_query": "q0",
                    "concept_id": "c0",
                    "candidate_ids": ["c0", "c1", "c2"],
                    "teacher_scores": [2.0, 0.5, -1.0],
                },
                {
                    "query_idx": 1,
                    "raw_query": "q1",
                    "concept_id": "c1",
                    "candidate_ids": ["c1", "c0", "c2"],
                    "teacher_scores": [2.2, 0.4, -0.8],
                },
            ]
            train_path.write_text("\n".join(json.dumps(x) for x in train_items) + "\n", encoding="utf-8")
            cache_path.write_text("\n".join(json.dumps(x) for x in cache_items) + "\n", encoding="utf-8")

            by_idx, by_key = load_teacher_score_cache(cache_path)
            ds = ContrastiveTripletDataset(
                train_path,
                num_hard_negatives=1,
                family="e5",
                teacher_cache_by_idx=by_idx,
                teacher_cache_by_key=by_key,
                distill_top_m=3,
            )

            class DummyTok:
                def __call__(self, texts, **kwargs):
                    n = len(texts)
                    return {
                        "input_ids": torch.ones((n, 4), dtype=torch.long),
                        "attention_mask": torch.ones((n, 4), dtype=torch.long),
                    }

            passage_map = {"c0": "passage: C0", "c1": "passage: C1", "c2": "passage: C2"}
            collate = make_collate_fn(DummyTok(), 16, concept_passage_map=passage_map)
            batch = collate([ds[0], ds[1]])
            self.assertIsNotNone(batch["distill"])
            # 2 queries * 3 candidates = 6 pairs, deduplicated to only 3 unique passages!
            self.assertEqual(len(batch["distill"]["unique_cids"]), 3)
            self.assertEqual(tuple(batch["distill"]["cand_idx"].shape), (2, 3))
            self.assertEqual(batch["distill"]["pos_slot_idx"].tolist(), [0, 0])

    def test_devlex_real_annotation_agreement_and_seed_invariants(self) -> None:
        self.assertAlmostEqual(cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]), 1.0, places=6)
        self.assertAlmostEqual(cohen_kappa(["a", "a", "b", "b"], ["a", "b", "b", "b"]), 0.5, places=6)
        agree = compute_annotation_agreement(
            {"q1": ["c1"], "q2": ["c1", "c2"], "q3": ["c3"]},
            {"q1": ["c1"], "q2": ["c1", "c2"], "q3": ["c3"]},
        )
        self.assertEqual(agree["n_queries"], 3)
        self.assertAlmostEqual(agree["cohen_kappa_exact"], 1.0, places=6)
        self.assertAlmostEqual(agree["mean_jaccard"], 1.0, places=6)
        merged, disagreements = merge_annotations(
            {"q1": ["c1"], "q2": ["c1", "c2"]},
            {"q1": ["c1"], "q2": ["c1"]},
            adjudication={"q2": ["c1", "c2"]},
        )
        self.assertEqual(disagreements, [])
        self.assertEqual(merged[0]["agreement"], "agreed")
        self.assertEqual(merged[1]["expected_ids"], ["c1", "c2"])
        self.assertEqual(merged[1]["agreement"], "adjudicated")
        _, unresolved = merge_annotations({"q1": ["c1"]}, {"q1": ["c2"]})
        self.assertEqual(len(unresolved), 1)

        concepts = load_concepts()
        seed_rows, template_rows, stats = build_seed(
            labeled_path=ROOT / "data" / "external" / "stackoverflow_labeled.jsonl",
            query_pool_path=ROOT / "data" / "external" / "stackoverflow_queries.jsonl",
            concepts=concepts,
            target_template_size=500,
        )
        self.assertGreater(len(seed_rows), 0)
        self.assertEqual(len(template_rows), 500)
        valid_ids = {c["concept_id"] for c in concepts}
        for row in seed_rows:
            self.assertTrue(row["expected_ids"])
            self.assertTrue(all(cid in valid_ids for cid in row["expected_ids"]))
            self.assertEqual(row["label_status"], "silver_seed")
        self.assertEqual(len({r["query_id"] for r in template_rows}), 500)
        self.assertEqual(stats["requires_human_dual_annotation"], True)

        seed_path = ROOT / "data" / "eval_v4" / "devlex_real_seed.jsonl"
        template_path = ROOT / "data" / "eval_v4" / "devlex_real_annotation_template.jsonl"
        self.assertTrue(seed_path.is_file())
        self.assertTrue(template_path.is_file())
        committed_seed = read_jsonl(seed_path)
        committed_template = read_jsonl(template_path)
        self.assertGreaterEqual(len(committed_seed), 300)
        self.assertLessEqual(len(committed_seed), 500)
        self.assertEqual(len(committed_template), 500)
        self.assertEqual(len({r["query_id"] for r in committed_seed}), len(committed_seed))
        self.assertEqual(len({r["query_id"] for r in committed_template}), len(committed_template))
        upload_tasks = build_task_payload(committed_template)
        self.assertEqual(len(upload_tasks), 500)
        self.assertEqual(set(upload_tasks[0]["data"]), {
            "query_id", "question_id", "query", "source", "license", "link", "domains", "meta"
        })
        self.assertIn("expected_ids", LABEL_CONFIG)
        self.assertIn("DevLex-Real", DEFAULT_PROJECT_TITLE)
        self.assertIn("DevLex-Real", LABEL_CONFIG)
        manifest_path = ROOT / "data" / "eval_v4" / "labelstudio_upload_manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["project_id"], 132)
        self.assertEqual(manifest["task_count"], 500)
        self.assertEqual(manifest["maximum_annotations"], 2)
        self.assertEqual(manifest["overlap_cohort_percentage"], 100)

        ext_concepts = load_concepts(profile="v3_ext")
        resolver = build_label_resolver(ext_concepts)
        self.assertEqual(
            resolver("software_engineering.dependency_injection")[0], "se.dependency_injection"
        )
        self.assertEqual(resolver("ai_agent.langchain")[0], "ai.langchain")
        self.assertEqual(resolver("se.http_caching")[0], "se.http_caching")
        self.assertEqual(resolver("se.git_reset")[0], "fe.git")
        annotation_export = ROOT / "data" / "eval_v4" / "labelstudio_project132_export.json"
        self.assertTrue(annotation_export.is_file())
        annotated_rows = parse_labelstudio_export(annotation_export, concepts=ext_concepts)
        self.assertEqual(len(annotated_rows), 500)
        analysis = write_annotation_splits(
            annotated_rows,
            ROOT / "data" / "eval_v4" / "devlex_real_annotation_report.json",
            out_dir=ROOT / "data" / "eval_v4",
        )
        self.assertEqual(analysis["queries"], 500)
        self.assertGreaterEqual(analysis["in_taxonomy_queries"], 300)
        self.assertIn("cohen_kappa_exact", analysis["mapped_agreement"])
        eval_rows = read_jsonl(ROOT / "data" / "eval_v4" / "devlex_real_eval.jsonl")
        self.assertEqual(len(eval_rows), analysis["outputs"]["eval_rows"])
        valid_ids = {c["concept_id"] for c in ext_concepts}
        for row in eval_rows:
            self.assertTrue(row["expected_ids"])
            self.assertTrue(set(row["expected_ids"]).issubset(valid_ids))

        v5_manifest = prepare_v5_benchmark()
        self.assertEqual(v5_manifest["source_queries"], 500)
        self.assertEqual(v5_manifest["eval_ready_agreed_only"], 138)
        self.assertEqual(v5_manifest["eval_ready_both_mapped"], 217)
        self.assertEqual(v5_manifest["eval_ready_all"], 326)
        self.assertEqual(v5_manifest["adjudication_queue"], 188)
        self.assertEqual(v5_manifest["adjudication_breakdown"]["both_mapped_conflicts"], 79)
        self.assertEqual(v5_manifest["adjudication_breakdown"]["single_annotator_mapped"], 109)
        self.assertEqual(v5_manifest["catalog_gap_queue"], 174)
        for key, rel in v5_manifest["outputs"].items():
            self.assertTrue((ROOT / "data" / "eval_v5" / rel).is_file(), key)

    def test_export_onnx_mrl_tiny_model_fp32_and_int8(self) -> None:
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnx/onnxruntime not installed")
        from transformers import BertConfig, BertModel, BertTokenizer

        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "tiny_bert"
            texts = ["给 AI 喂上下文", "这个页面看起来很土", "context engineering", "design system"]
            chars = sorted({ch.lower() for text in texts for ch in text if ch.isalnum()})
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars
            vocab_path = tmp_path / "vocab.txt"
            vocab_path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
            tok = BertTokenizer(vocab_file=str(vocab_path), do_lower_case=True, tokenize_chinese_chars=True)
            tok.save_pretrained(model_dir)
            BertModel(
                BertConfig(
                    vocab_size=len(vocab),
                    hidden_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    intermediate_size=64,
                    max_position_embeddings=128,
                )
            ).save_pretrained(model_dir)
            manifest = export_onnx_encoder(
                base_model=str(model_dir),
                adapter=None,
                tokenizer_path=None,
                output_dir=tmp_path / "onnx",
                prefix_dims=[8, 16, 32],
                opset=17,
                verify_texts=texts,
                device="cpu",
                max_length=32,
                quantization="int8",
            )
            self.assertEqual(manifest["output_dim"], 32)
            self.assertEqual(manifest["prefix_dims"], [8, 16, 32])
            self.assertTrue(Path(manifest["fp32"]["path"]).is_file())
            self.assertTrue(Path(manifest["int8"]["path"]).is_file())
            self.assertGreater(manifest["fp32"]["verification"]["min_cosine"], 0.999)
            self.assertGreater(manifest["int8"]["verification"]["min_cosine"], 0.9)
            self.assertGreater(manifest["int8"]["verification"]["latency_ms_p50"], 0.0)
            # Wrapper exposes the traceable prefix projection when requested.
            wrapper = DevLexOnnxEncoder(torch.nn.Identity(), "mean", output_dim=8)
            self.assertEqual(wrapper.output_dim, 8)
            scale, blob = pack_int8(torch.tensor([0.5, -1.0, 0.25]))
            restored = unpack_int8(blob, scale)
            self.assertEqual(len(restored), 3)
            self.assertLess(max(abs(a - b) for a, b in zip(restored, [0.5, -1.0, 0.25])), 0.02)

            tiny_concepts = load_concepts(profile="verified")[:2]
            concepts_dir = tmp_path / "concepts"
            concepts_dir.mkdir()
            (concepts_dir / "tiny.json").write_text(
                json.dumps(tiny_concepts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            db_path = tmp_path / "onnx.sqlite"
            summary = build_sqlite_index(
                db_path=db_path,
                concepts_dir=concepts_dir,
                base_model=None,
                onnx_model_dir=tmp_path / "onnx",
                mrl_dims=[8, 16],
                embedding_dtype="int8",
            )
            self.assertEqual(summary["embedding_dim"], 32)
            import sqlite3

            conn = sqlite3.connect(str(db_path))
            try:
                count = conn.execute("SELECT COUNT(*) FROM concept_embeddings_mrl WHERE dim=16").fetchone()[0]
                self.assertEqual(count, 2)
            finally:
                conn.close()
            ret = DevLexRetriever(
                db_path,
                enable_dense=True,
                onnx_model_dir=tmp_path / "onnx",
                dense_dim=16,
            )
            try:
                self.assertIsNone(ret.model)
                self.assertIsNotNone(ret.onnx_encoder)
                self.assertEqual(tuple(ret.emb_matrix.shape), (2, 16))
                payload = ret.resolve("给 AI 喂上下文", top_k=2)
                self.assertEqual(payload["retriever"], "hybrid_dense_fts5")
                self.assertGreater(len(payload["results"]), 0)
            finally:
                ret.close()

    def test_llm_baseline_and_agent_ab_evaluation_harness(self) -> None:
        concepts = load_concepts()[:5]
        lookup = {c["canonical_term"].lower(): c["concept_id"] for c in concepts}
        self.assertEqual(
            extract_prediction_strings('{"concepts": ["Context Engineering", "Whitespace"]}'),
            ["Context Engineering", "Whitespace"],
        )
        self.assertEqual(extract_prediction_strings("- First term\n- Second term"), ["First term", "Second term"])
        mapped = map_predictions(
            ["Context Engineering", "not a real concept"],
            {"context engineering": "ai.context_engineering"},
            top_k=3,
        )
        self.assertEqual(mapped["concept_ids"], ["ai.context_engineering"])
        self.assertEqual(mapped["unknown_terms"], ["not a real concept"])

        rows = [
            {
                "query": "给 AI 喂上下文",
                "expected_ids": ["ai.context_engineering"],
                "task": "one_to_one",
            },
            {
                "query": "这个页面看起来很土",
                "expected_ids": ["visual.hierarchy"],
                "task": "ai_vague",
            },
        ]
        responses = iter(
            [
                '{"concepts": ["Context Engineering"]}',
                '{"concepts": ["Context Engineering"]}',
                '{"concepts": ["Visual Hierarchy"]}',
                '{"concepts": ["Visual Hierarchy"]}',
            ]
        )
        res = evaluate_llm_baseline(
            rows,
            concepts=load_concepts(),
            client=lambda msgs: next(responses),
            mode="zero_shot",
            top_k=5,
            repeats=2,
        )
        self.assertEqual(res["queries"], 2)
        self.assertEqual(res["repeats"], 2)
        self.assertEqual(res["benchmark_overall"]["r1"], 1.0)
        self.assertEqual(res["in_taxonomy_rate"], 1.0)
        self.assertEqual(res["consistency_rate"], 1.0)
        self.assertIsNotNone(res["latency_ms_p50"])
        self.assertEqual(build_messages("zero_shot", "q")[-1], {"role": "user", "content": "q"})
        self.assertGreater(len(build_messages("few_shot", "q")), 2)
        self.assertEqual(build_messages("rag", "q", rag_context=[{"concept_id": "c"}])[-1]["role"], "user")

        records = [
            {
                "task_id": "t1",
                "task_type": "frontend_visual",
                "winner": "b",
                "scores": {"a": {"terminology_accuracy": 2, "task_quality": 3}, "b": {"terminology_accuracy": 4, "task_quality": 4}},
                "turns": {"a": 4, "b": 2},
                "terminology_consistent": {"a": False, "b": True},
            },
            {
                "task_id": "t2",
                "task_type": "architecture",
                "winner": "a",
                "scores": {"a": {"terminology_accuracy": 3, "task_quality": 3}, "b": {"terminology_accuracy": 3, "task_quality": 2}},
                "turns": {"a": 2, "b": 3},
                "terminology_consistent": {"a": True, "b": False},
            },
        ]
        ab = evaluate_agent_ab(records)
        self.assertEqual(ab["judgments"], 2)
        self.assertEqual(ab["unique_tasks"], 2)
        self.assertEqual(ab["win_rate_a"], 0.5)
        self.assertEqual(ab["win_rate_b"], 0.5)
        self.assertEqual(ab["mean_turns_a"], 3.0)
        self.assertEqual(ab["mean_turns_b"], 2.5)
        self.assertEqual(ab["turn_reduction_pct"], 16.67)
        self.assertIn("terminology_accuracy", ab["score_deltas_a_minus_b"])

    def test_v5_labelstudio_adjudication_tasks_json(self) -> None:
        manifest = build_labelstudio_adjudication()
        self.assertEqual(manifest["task_count"], 188)
        self.assertEqual(manifest["adjudication_breakdown"]["conflict_both_mapped"], 79)
        self.assertEqual(manifest["adjudication_breakdown"]["single_annotator_mapped"], 109)
        self.assertEqual(manifest["upload_status"], "not_uploaded_local_json_only")
        tasks_path = ROOT / "data" / "eval_v5" / "labelstudio_adjudication_tasks.json"
        config_path = ROOT / "data" / "eval_v5" / "labelstudio_adjudication_config.xml"
        project_path = ROOT / "data" / "eval_v5" / "labelstudio_adjudication_project.json"
        tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        self.assertEqual(len(tasks), 188)
        self.assertEqual(len({t["data"]["query_id"] for t in tasks}), 188)
        for task in tasks:
            self.assertEqual(set(task), {"data"})
            data = task["data"]
            self.assertTrue(all(isinstance(v, str) for v in data.values()))
            for field in (
                "query_id",
                "query",
                "meta",
                "a_raw_ids",
                "a_mapped_ids",
                "b_raw_ids",
                "b_mapped_ids",
                "a_notes",
                "b_notes",
            ):
                self.assertIn(field, data)
        config = config_path.read_text(encoding="utf-8")
        for required in (
            'name="decision"',
            'name="expected_ids"',
            'name="task"',
            'name="domain"',
            'name="confidence"',
            'name="notes"',
            'value="$a_raw_ids"',
            'value="$b_mapped_ids"',
        ):
            self.assertIn(required, config)
        import xml.etree.ElementTree as ET
        root = ET.fromstring(config)
        self.assertEqual(root.tag, "View")
        self.assertEqual(len(root.findall(".//Choices[@name='decision']")), 1)
        self.assertEqual(config, ADJUDICATION_LABEL_CONFIG)
        project = json.loads(project_path.read_text(encoding="utf-8"))
        self.assertEqual(project["task_count"], 188)
        self.assertEqual(project["maximum_annotations"], 1)
        self.assertEqual(project["task_file"], tasks_path.name)
        self.assertEqual(project["config_file"], config_path.name)
        self.assertEqual(project["label_config"], ADJUDICATION_LABEL_CONFIG)
        self.assertEqual(project["upload_status"], "not_uploaded_local_json_only")

    def test_strong_llm_baseline_with_mock_openai_server(self) -> None:
        fixture_rows = [
            {
                "query": "给 AI 喂上下文",
                "expected_ids": ["ai.context_engineering"],
                "task": "one_to_one",
            },
            {
                "query": "What is dependency injection?",
                "expected_ids": ["se.dependency_injection"],
                "task": "one_to_one",
            },
            {
                "query": "How do hooks work?",
                "expected_ids": ["fe.hooks"],
                "task": "one_to_one",
            },
            {
                "query": "How to mock with Mockito?",
                "expected_ids": ["se.mockito"],
                "task": "one_to_one",
            },
        ]
        mock_responses = {
            "给 AI 喂上下文": {"concepts": ["Context Engineering"]},
            "What is dependency injection?": {"concepts": ["Dependency Injection"]},
            "How do hooks work?": {"concepts": ["Hooks"]},
            "How to mock with Mockito?": {"concepts": ["Nonexistent Foo Term"]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            benchmark_path = tmp_path / "mock_benchmark.jsonl"
            benchmark_path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in fixture_rows) + "\n",
                encoding="utf-8",
            )
            output_path = tmp_path / "mock_baseline_report.json"
            with MockOpenAIServer(
                mock_responses,
                expected_api_key="mock-test-key",
                expected_model="mock-strong-llm",
            ) as server:
                env = dict(os.environ)
                env.update(
                    {
                        "PYTHONPATH": str(ROOT / "python"),
                        "DEVLEX_LLM_BASE_URL": server.base_url,
                        "DEVLEX_LLM_API_KEY": "mock-test-key",
                        "DEVLEX_LLM_MODEL": "mock-strong-llm",
                    }
                )
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "devlex_ml.eval_llm_baseline",
                        "--benchmark",
                        str(benchmark_path),
                        "--concepts-dir",
                        str(ROOT / "data" / "concepts_v3_ext"),
                        "--modes",
                        "zero_shot,few_shot,rag",
                        "--repeats",
                        "2",
                        "--price-per-1m-input",
                        "1.0",
                        "--price-per-1m-output",
                        "2.0",
                        "--output",
                        str(output_path),
                    ],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"stdout={proc.stdout}\nstderr={proc.stderr}",
                )
                self.assertTrue(output_path.is_file())
                report = json.loads(output_path.read_text(encoding="utf-8"))
                self.assertEqual(report["model"], "mock-strong-llm")
                self.assertEqual(report["benchmark_count"], 4)
                self.assertEqual(set(report["results"]), {"zero_shot", "few_shot", "rag"})
                for mode, result in report["results"].items():
                    self.assertEqual(result["mode"], mode)
                    self.assertEqual(result["queries"], 4)
                    self.assertEqual(result["repeats"], 2)
                    self.assertEqual(result["top_k"], 5)
                    self.assertEqual(result["benchmark_overall"]["r1"], 0.75)
                    self.assertEqual(result["benchmark_overall"]["r5"], 0.75)
                    self.assertEqual(result["in_taxonomy_rate"], 0.75)
                    self.assertEqual(result["out_of_taxonomy_rate"], 0.25)
                    self.assertEqual(result["hallucination_query_rate"], 0.25)
                    self.assertEqual(result["answered_query_rate"], 1.0)
                    self.assertEqual(result["consistency_rate"], 1.0)
                    self.assertEqual(result["mean_cost_usd_per_call"], 0.00014)
                    self.assertEqual(result["cost_usd_per_1000_calls"], 0.14)
                    self.assertIsNotNone(result["latency_ms_p50"])
                    self.assertGreaterEqual(result["latency_ms_p50"], 0.0)
                    self.assertEqual(len(result["sample_outputs"]), 4)
                self.assertEqual(len(server.requests), 3 * 4 * 2)
                self.assertTrue(
                    all(req["authorization"] == "Bearer mock-test-key" for req in server.requests)
                )
                self.assertTrue(all(req["model"] == "mock-strong-llm" for req in server.requests))
                self.assertTrue(
                    all(req["path"] == "/v1/chat/completions" for req in server.requests)
                )
                message_lengths = {len(req["messages"]) for req in server.requests}
                self.assertIn(2, message_lengths)
                self.assertIn(8, message_lengths)
                self.assertTrue(
                    any(
                        "Retrieved candidate concepts:"
                        in str(req["messages"][-1]["content"])
                        for req in server.requests
                    )
                )

    def test_v5_mock_baseline_response_builder(self) -> None:
        concepts = load_concepts(profile="v3_ext")
        rows = [
            {
                "query": "q1",
                "expected_ids": ["ai.context_engineering"],
                "task": "one_to_one",
            },
            {
                "query": "q2",
                "expected_ids": ["se.dependency_injection"],
                "task": "one_to_one",
            },
            {
                "query": "q3",
                "expected_ids": ["fe.hooks", "se.mockito"],
                "task": "one_to_many",
            },
            {
                "query": "q4",
                "expected_ids": ["se.http_caching"],
                "task": "one_to_one",
            },
        ]
        responses, records = build_mock_responses(
            rows, concepts, oos_every=2, wrong_every=0
        )
        self.assertEqual(set(responses), {"q1", "q2", "q3", "q4"})
        self.assertEqual([r["kind"] for r in records], ["oos", "oracle", "oos", "oracle"])
        self.assertEqual(sum(r["unknown_count"] for r in records), 2)
        metrics = expected_baseline_metrics(records)
        self.assertEqual(metrics["r1"], 1.0)
        self.assertEqual(metrics["r5"], 1.0)
        self.assertEqual(metrics["hallucination_query_rate"], 0.5)
        self.assertEqual(metrics["consistency_rate"], 1.0)
        self.assertEqual(metrics["answered_query_rate"], 1.0)
        self.assertEqual(metrics["cost_usd_per_1000_calls"], 0.14)

        _, wrong_records = build_mock_responses(
            rows, concepts, oos_every=0, wrong_every=2
        )
        self.assertEqual(
            [r["kind"] for r in wrong_records], ["wrong", "oracle", "wrong", "oracle"]
        )
        wrong_metrics = expected_baseline_metrics(wrong_records)
        self.assertEqual(wrong_metrics["r1"], 0.5)
        self.assertEqual(wrong_metrics["r5"], 0.5)
        self.assertEqual(wrong_metrics["out_of_taxonomy_rate"], 0.0)
        _, collision_records = build_mock_responses(
            rows, concepts, oos_every=2, wrong_every=2
        )
        self.assertEqual(
            [r["kind"] for r in collision_records],
            ["wrong", "oracle", "wrong", "oracle"],
        )
        self.assertEqual(sum(r["unknown_count"] for r in collision_records), 0)
        lookup = build_concept_lookup(concepts)
        self.assertEqual(lookup["git"], "fe.git")
        self.assertEqual(lookup["embedding"], "ai.embedding")
        self.assertEqual(lookup["environment"], "se.environment")
        self.assertEqual(lookup["closure"], "ux.closure")
        self.assertEqual(lookup["cors"], "fe.cors")
        self.assertEqual(lookup["se.mockito"], "se.mockito")

    def test_v3_catalog_cleaning_and_cleaned_catalog_invariants(self) -> None:
        # Synthetic mini-catalog exercises every cleaning transform deterministically.
        concepts = [
            {
                "concept_id": "visual.spacing_scale",
                "canonical_term": "Spacing Scale",
                "chinese_term": "间距标尺",
                "domain": "visual_design",
                "concept_type": "typography",
                "register": "formal_standard",
                "aliases": ["پیکسل", "间距标尺", "间距标尺", "完全句子。不要"],
                "slang": ["想要那种间距标尺的感觉"],
                "slang_records": [
                    {
                        "expr": "想要那种间距标尺的感觉",
                        "register": "community_slang",
                        "source": "deterministic fallback (Qwen4 shared server interrupted)",
                        "recorded_at": "2026-12",
                    }
                ],
                "slang_source": "template_fallback",
                "definition": "A tokenized spacing progression for layout rhythm.",
                "related_terms": ["Scale", "Cross Domain Term", "Missing Term"],
                "confusable_terms": ["Scale"],
                "disambiguation": "",
                "search_keywords": ["spacing scale", "间距标尺", "间距标尺"],
                "source": ["test"],
                "status": "web_extracted_candidate",
            },
            {
                "concept_id": "visual.scale",
                "canonical_term": "Scale",
                "chinese_term": "规模",
                "domain": "visual_design",
                "concept_type": "visual_style",
                "register": "formal_standard",
                "aliases": ["مقیاس", "规模"],
                "slang": ["东西大小对比出来的感觉"],
                "slang_records": [],
                "definition": "Relative size of elements as visual meaning.",
                "related_terms": ["Spacing Scale"],
                "confusable_terms": ["Spacing Scale"],
                "disambiguation": "",
                "search_keywords": ["scale", "规模"],
                "source": ["test"],
                "status": "web_extracted_candidate",
            },
            {
                "concept_id": "visual.widow_orphan",
                "canonical_term": "Widow / Orphan",
                "chinese_term": "寡妇/孤儿",
                "domain": "visual_design",
                "concept_type": "typography",
                "register": "formal_standard",
                "aliases": [" widow / orphan "],
                "slang": ["段落末尾就剩一行字"],
                "slang_records": [],
                "definition": "A short line stranded at the top or bottom of a column.",
                "related_terms": [],
                "confusable_terms": [],
                "disambiguation": "",
                "search_keywords": ["widow", "orphan"],
                "source": ["test"],
                "status": "web_extracted_candidate",
            },
            {
                "concept_id": "se.edge_case",
                "canonical_term": "Edge Case",
                "chinese_term": "边界情况",
                "domain": "software_engineering",
                "concept_type": "engineering_practice",
                "register": "formal_standard",
                "aliases": ["边界情况"],
                "slang": ["边界情况"],
                "slang_records": [],
                "definition": "A situation occurring only at extreme operating parameters.",
                "related_terms": ["Spacing Scale"],
                "confusable_terms": [],
                "disambiguation": "",
                "search_keywords": ["edge case"],
                "source": ["test"],
                "status": "web_extracted_candidate",
            },
        ]

        cleaned, report = clean_catalog(concepts, similarity_threshold=0.05)
        by_id = {c["concept_id"]: c for c in cleaned}
        self.assertEqual(by_id["visual.scale"]["chinese_term"], "比例/尺度")
        self.assertEqual(by_id["visual.widow_orphan"]["chinese_term"], "孤行/寡行")
        # Persian aliases, duplicates, and sentence-like aliases are removed.
        self.assertNotIn("پیکسل", by_id["visual.spacing_scale"]["aliases"])
        self.assertEqual(by_id["visual.spacing_scale"]["aliases"].count("间距标尺"), 1)
        self.assertNotIn("完全句子。不要", by_id["visual.spacing_scale"]["aliases"])
        # Fallback slang is replaced with deterministic visual colloquial set.
        self.assertEqual(report["template_fallback_slang_filled"], 1)
        self.assertEqual(len(by_id["visual.spacing_scale"]["slang"]), 3)
        self.assertNotIn(
            "template_fallback", by_id["visual.spacing_scale"].get("slang_source", "")
        )
        # Cross-domain/unresolved/low-similarity relations are removed; valid same-domain edge stays.
        self.assertIn("Scale", by_id["visual.spacing_scale"]["related_terms"])
        self.assertNotIn("Cross Domain Term", by_id["visual.spacing_scale"]["related_terms"])
        self.assertNotIn("Missing Term", by_id["visual.spacing_scale"]["related_terms"])
        self.assertEqual(by_id["se.edge_case"]["related_terms"], [])
        self.assertGreater(report["relations"]["related_terms"]["cross_domain_removed"], 0)

        # Committed 3,000-concept v3 catalog invariants after running the cleaner.
        v3 = load_concepts()
        v3_by_id = {c["concept_id"]: c for c in v3}
        self.assertEqual(v3_by_id["visual.widow_orphan"]["chinese_term"], "孤行/寡行")
        self.assertEqual(v3_by_id["visual.scale"]["chinese_term"], "比例/尺度")
        self.assertEqual(
            v3_by_id["se.bit_rate_r_also_bitrate_in_telecommunications_and_computing_the_"][
                "canonical_term"
            ],
            "Bit Rate",
        )
        self.assertEqual(
            v3_by_id["se.bit_rate_r_also_bitrate_in_telecommunications_and_computing_the_"][
                "chinese_term"
            ],
            "比特率",
        )
        self.assertEqual(v3_by_id["visual.swiss_grid_editorial_layout"]["chinese_term"], "瑞士网格编辑排版")
        for c in v3:
            self.assertNotRegex(c["canonical_term"], r"\bAlso\b")
            self.assertLessEqual(len(c["canonical_term"]), 80)
        foreign = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
        for c in v3:
            for field in ("aliases", "slang", "search_keywords"):
                for term in c.get(field) or []:
                    self.assertFalse(foreign.search(term), (c["concept_id"], field, term))
            for rec in c.get("slang_records") or []:
                self.assertNotIn("fallback", str(rec.get("source", "")).lower())
        rel_adj, conf_adj = build_concept_graph(v3)
        for adjacency in (rel_adj, conf_adj):
            for src, neighbors in adjacency.items():
                for dst in neighbors:
                    self.assertEqual(v3_by_id[src]["domain"], v3_by_id[dst]["domain"])

    def test_local_cpu_gp_cra_frozen_base_and_checkpoint_e2e(self) -> None:
        """Run full GP-CRA + MRL-ListKD and frozen_base training on CPU with a tiny local encoder."""
        from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizer

        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            tmp_path = Path(tmp)
            concepts = load_concepts(profile="verified")[:4]
            concept_ids = [c["concept_id"] for c in concepts]
            concepts_dir = tmp_path / "concepts"
            concepts_dir.mkdir()
            (concepts_dir / "catalog.json").write_text(
                json.dumps(concepts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

            train_rows = []
            val_rows = []
            cache_rows = []
            for i, cid in enumerate(concept_ids):
                neg_cid = concept_ids[(i + 1) % len(concept_ids)]
                row = {
                    "query": f"query: 模糊需求 {i}",
                    "raw_query": f"模糊需求 {i}",
                    "positive": format_passage_for_model(concepts[i], family="e5"),
                    "concept_id": cid,
                    "domain": concepts[i]["domain"],
                    "category": "zh_colloquial",
                    "mode": "resolve",
                    "hard_negatives": [format_passage_for_model(concepts[(i + 1) % 4], family="e5")],
                    "hard_negative_ids": [neg_cid],
                }
                (train_rows if i < 3 else val_rows).append(row)
                cache_rows.append(
                    {
                        "query_idx": i,
                        "raw_query": row["raw_query"],
                        "concept_id": cid,
                        "candidate_ids": [cid, neg_cid, concept_ids[(i + 2) % 4]],
                        "teacher_scores": [2.5, 0.4, -0.8],
                    }
                )
            train_path = tmp_path / "train.jsonl"
            val_path = tmp_path / "val.jsonl"
            cache_path = tmp_path / "teacher.jsonl"
            train_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
                encoding="utf-8",
            )
            val_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n",
                encoding="utf-8",
            )
            cache_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in cache_rows) + "\n",
                encoding="utf-8",
            )

            model_dir = tmp_path / "tiny_bert"
            all_text = "".join(
                [
                    row["query"]
                    + row["positive"]
                    + "".join(c.get("canonical_term", "") + c.get("chinese_term", "") for c in concepts)
                    for row in train_rows + val_rows
                ]
            )
            chars = sorted({ch.lower() for ch in all_text if ch.isalnum()})
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars
            vocab_path = tmp_path / "vocab.txt"
            vocab_path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
            tokenizer = BertTokenizer(
                vocab_file=str(vocab_path),
                do_lower_case=True,
                tokenize_chinese_chars=True,
            )
            tokenizer.save_pretrained(model_dir)
            config = BertConfig(
                vocab_size=len(vocab),
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                intermediate_size=64,
                max_position_embeddings=128,
            )
            BertModel(config).save_pretrained(model_dir)
            # Confirm the local tiny encoder is loadable through the same HF APIs as training.
            assert AutoTokenizer.from_pretrained(model_dir) is not None
            assert AutoModel.from_pretrained(model_dir) is not None

            def make_config(output_dir: Path, *, loss_mode: str, passage_mode: str, distill: bool) -> Path:
                cfg = {
                    "model": {"name_or_path": str(model_dir), "pooling": "mean"},
                    "peft": {
                        "method": "lora",
                        "r": 4,
                        "lora_alpha": 8,
                        "lora_dropout": 0.0,
                        "target_modules": ["query", "value"],
                        "bias": "none",
                    },
                    "dataset": {
                        "train_file": str(train_path),
                        "validation_file": str(val_path),
                        "concepts_dir": str(concepts_dir),
                        "format": "text",
                        "task": "contrastive_triplets",
                        **({"teacher_scores_file": str(cache_path)} if distill else {}),
                    },
                    "training": {
                        "output_dir": "checkpoints",
                        "loss_mode": loss_mode,
                        "passage_mode": passage_mode,
                        "confusable_margin": 0.06,
                        "sibling_margin": 0.02,
                        "positive_margin": 0.0,
                        "geo_anchor_weight": 0.25 if loss_mode == "gp_cra" else 0.0,
                        "geo_rel_weight": 0.25 if loss_mode == "gp_cra" else 0.0,
                        "geo_temperature": 0.10,
                        "matryoshka_dims": [8, 16, 32] if distill else None,
                        "matryoshka_weights": [0.2, 0.3, 0.5] if distill else None,
                        "distill_top_m": 4,
                        "cam_weight": 1.0,
                        "distill_weight": 1.0 if distill else 0.0,
                        "distill_kl_weight": 1.0,
                        "distill_margin_mse_weight": 0.5,
                        "distill_teacher_temp": 1.0,
                        "distill_student_temp": 0.05,
                        "distill_margin_scale": 0.15,
                        "per_device_train_batch_size": 2,
                        "per_device_eval_batch_size": 2,
                        "gradient_accumulation_steps": 1,
                        "num_train_epochs": 1,
                        "max_steps": 2,
                        "learning_rate": 0.0002,
                        "weight_decay": 0.01,
                        "warmup_ratio": 0.0,
                        "temperature": 0.05,
                        "hard_neg_weight": 1.5,
                        "num_hard_negatives": 1,
                        "logging_steps": 1,
                        "save_strategy": "steps",
                        "save_steps": 1,
                        "bf16": False,
                        "gradient_checkpointing": False,
                        "max_seq_length": 32,
                        "optim": "adamw_torch",
                        "seed": 42,
                    },
                }
                path = tmp_path / f"{output_dir.name}.yaml"
                path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                return path

            gp_cfg = make_config(
                tmp_path / "gp_cra_run", loss_mode="gp_cra", passage_mode="shared_lora", distill=True
            )
            gp_summary = run_training(gp_cfg, output_root=tmp_path / "gp_cra_run", device_override="cpu")
            self.assertEqual(gp_summary["loss_mode"], "gp_cra")
            self.assertEqual(gp_summary["global_steps"], 2)
            self.assertEqual(gp_summary["matryoshka_dims"], [8, 16, 32])
            self.assertIsNotNone(gp_summary["final_val_loss"])
            self.assertTrue(any("distill_kl" in e for e in gp_summary["loss_history"]))
            self.assertTrue(any("anchor_drift" in e for e in gp_summary["loss_history"]))
            self.assertTrue((tmp_path / "gp_cra_run" / "adapter" / "adapter_model.safetensors").is_file())
            checkpoint = tmp_path / "gp_cra_run" / "checkpoints" / "checkpoint-2"
            for required in (
                "adapter_model.safetensors",
                "adapter_config.json",
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
                "trainer_state.json",
                "checkpoint_complete.json",
            ):
                self.assertTrue((checkpoint / required).is_file(), required)
            validator = (
                Path.home()
                / ".agents"
                / "skills"
                / "peft-cluster-finetuning"
                / "scripts"
                / "validate_checkpoint.py"
            )
            if validator.is_file():
                proc = subprocess.run(
                    [sys.executable, str(validator), str(checkpoint), "--json"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

            frozen_cfg = make_config(
                tmp_path / "frozen_run", loss_mode="cam", passage_mode="frozen_base", distill=False
            )
            frozen_summary = run_training(
                frozen_cfg, output_root=tmp_path / "frozen_run", device_override="cpu"
            )
            self.assertEqual(frozen_summary["passage_mode"], "frozen_base")
            self.assertEqual(frozen_summary["global_steps"], 2)
            val_ckpt = tmp_path / "frozen_run" / "checkpoints" / "checkpoint-2"
            self.assertTrue((val_ckpt / "checkpoint_complete.json").is_file())


if __name__ == "__main__":
    unittest.main()
