"""Minimal local OpenAI-compatible chat-completions mock server for tests.

Starts a ThreadingHTTPServer on an ephemeral localhost port, validates the
Bearer token, records requests, and returns deterministic JSON content keyed by
the final user query. No network access or external dependency required.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class MockOpenAIServer:
    """Context-manager mock server for OpenAI `/chat/completions` requests."""

    def __init__(
        self,
        responses: dict[str, Any] | None = None,
        *,
        expected_api_key: str = "mock-key",
        expected_model: str | None = None,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.responses = dict(responses or {})
        self.expected_api_key = expected_api_key
        self.expected_model = expected_model
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        state = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "MockOpenAIServer/1.0"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._send(404, {"error": {"message": "not found"}})
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(length)
                    payload = json.loads(raw.decode("utf-8"))
                except Exception as exc:  # pragma: no cover - defensive protocol test
                    self._send(400, {"error": {"message": f"bad json: {exc}"}})
                    return
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {state.expected_api_key}":
                    self._send(401, {"error": {"message": "invalid api key"}})
                    return
                model = str(payload.get("model", ""))
                if state.expected_model is not None and model != state.expected_model:
                    self._send(400, {"error": {"message": f"unexpected model: {model}"}})
                    return
                messages = payload.get("messages") or []
                record = {
                    "path": self.path,
                    "authorization": auth,
                    "model": model,
                    "messages": messages,
                }
                with state._lock:
                    state.requests.append(record)
                content = _extract_last_user_content(messages)
                query = content.rsplit("Query:", 1)[1].strip() if "Query:" in content else content.strip()
                response_obj = state.responses.get(
                    query,
                    {"concepts": []},
                )
                if isinstance(response_obj, str):
                    response_text = response_obj
                else:
                    response_text = json.dumps(response_obj, ensure_ascii=False)
                self._send(
                    200,
                    {
                        "id": "mock-chatcmpl-1",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": response_text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": state.prompt_tokens,
                            "completion_tokens": state.completion_tokens,
                            "total_tokens": state.prompt_tokens + state.completion_tokens,
                        },
                    },
                )

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self.host = host
        self.port = int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def start(self) -> "MockOpenAIServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "MockOpenAIServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def _extract_last_user_content(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--api-key", default="mock-key")
    parser.add_argument("--model", default=None)
    parser.add_argument("--responses-file", default=None)
    args = parser.parse_args()
    responses = {}
    if args.responses_file:
        responses = json.loads(Path(args.responses_file).read_text(encoding="utf-8"))
    server = MockOpenAIServer(
        responses,
        expected_api_key=args.api_key,
        expected_model=args.model,
        port=args.port,
    ).start()
    print(f"Mock OpenAI server listening at {server.base_url}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
