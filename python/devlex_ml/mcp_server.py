"""DevLex MCP stdio server exposing the `resolve_term` tool.

Implements JSON-RPC 2.0 over stdio (Model Context Protocol) with zero external
MCP SDK dependencies so it works out-of-the-box with Claude Code, Codex, Cursor,
and any MCP-compliant coding agent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from devlex_ml.catalog import DEFAULT_RERANKER_MODEL, DOMAINS, repo_root
from devlex_ml.retriever import DevLexRetriever

SERVER_INFO = {"name": "devlex", "version": "0.1.0"}
PROTOCOL_VERSION = "2024-11-05"

RESOLVE_TERM_TOOL: dict[str, Any] = {
    "name": "resolve_term",
    "description": (
        "Translate developer jargon, Chinese/English colloquialisms, or vague UI/UX visual "
        "symptoms into canonical engineering & design concepts with definitions, aliases, "
        "related terms, and confusable-term disambiguation. Set mode='reverse' for Reverse "
        "Terminology Search (aesthetic/functional goal -> canonical concepts + English search "
        "keywords for Dribbble, Behance, Awwwards, and GitHub)."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Developer jargon, colloquial description, or desired visual/engineering effect.",
            },
            "domain": {
                "type": "string",
                "enum": sorted(DOMAINS.keys()),
                "description": "Optional domain filter for context disambiguation.",
            },
            "mode": {
                "type": "string",
                "enum": ["resolve", "reverse"],
                "default": "resolve",
                "description": "'resolve' maps jargon/symptoms to canonical concepts; 'reverse' suggests concepts & English search keywords.",
            },
            "top_k": {
                "type": "integer",
                "minimum": 1,
                "maximum": 15,
                "default": 5,
            },
            "strategy": {
                "type": "string",
                "enum": ["topk", "mmr", "residual"],
                "description": "Optional multi-concept selection strategy ('residual' enables ORCP 1:N decomposition).",
            },
        },
        "required": ["query"],
    },
}


class DevLexMCPServer:
    def __init__(self, retriever: DevLexRetriever) -> None:
        self.retriever = retriever

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [RESOLVE_TERM_TOOL]}}
        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if name != "resolve_term":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {name!r}"},
                }
            query = str(arguments.get("query", "")).strip()
            if not query:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "query must be a non-empty string"},
                }
            try:
                payload = self.retriever.resolve(
                    query,
                    domain=arguments.get("domain"),
                    mode=str(arguments.get("mode", "resolve")),
                    top_k=int(arguments.get("top_k", 5)),
                    multi_concept_strategy=arguments.get("strategy"),
                )
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": str(exc)}],
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                    "structuredContent": payload,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DevLex MCP stdio server (resolve_term).")
    parser.add_argument("--db", default=str(repo_root() / "artifacts" / "devlex.sqlite"))
    parser.add_argument("--fts-only", action="store_true")
    parser.add_argument(
        "--reranker-model",
        default=DEFAULT_RERANKER_MODEL,
        help="Reranker model/path (default: Qwen3-Reranker-0.6B).",
    )
    parser.add_argument("--no-reranker", action="store_true", help="Disable reranking.")
    parser.add_argument("--candidate-k", type=int, default=30, help="Candidates retrieved before reranking.")
    parser.add_argument("--dense-dim", type=int, default=None, help="Stored MRL prefix dimension (128/256/512/1024).")
    parser.add_argument("--onnx-model-dir", default=None, help="Optional exported ONNX encoder directory.")
    parser.add_argument(
        "--multi-concept-strategy",
        choices=["topk", "mmr", "residual"],
        default="topk",
        help="Default multi-concept selection strategy (topk, mmr, or ORCP residual).",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    retriever = DevLexRetriever(
        Path(args.db),
        enable_dense=not args.fts_only,
        device=args.device,
        reranker_model=None if args.no_reranker else args.reranker_model,
        candidate_k=args.candidate_k,
        multi_concept_strategy=args.multi_concept_strategy,
        dense_dim=args.dense_dim,
        onnx_model_dir=args.onnx_model_dir,
    )
    try:
        DevLexMCPServer(retriever).serve_stdio()
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
