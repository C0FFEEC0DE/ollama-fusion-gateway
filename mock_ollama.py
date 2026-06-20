"""Simple local mock of Ollama Cloud for demo/testing."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        print(f"[mock-ollama] {format % args}")

    def _send_json(self, status: int, body: dict[str, object]) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": "qwen3:32b", "object": "model", "owned_by": "ollama"},
                        {"id": "llama3.3:70b", "object": "model", "owned_by": "ollama"},
                    ],
                },
            )
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode())
        path = self.path

        if path == "/v1/chat/completions":
            stream = body.get("stream", False)
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    '{"choices":[{"delta":{"content":"Hello"}}]}',
                    '{"choices":[{"delta":{"content":" from"}}]}',
                    '{"choices":[{"delta":{"content":" mock"}}]}',
                    '{"choices":[{"delta":{"content":" Ollama"}}]}',
                ]
                for chunk in chunks:
                    self.wfile.write(f"data: {chunk}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self._send_json(
                    200,
                    {
                        "id": "demo-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": body.get("model", "unknown"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "Hello from mock Ollama",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 10,
                            "total_tokens": 20,
                        },
                    },
                )
        elif path == "/v1/completions":
            self._send_json(
                200,
                {
                    "id": "demo-2",
                    "object": "text_completion",
                    "created": 1,
                    "model": body.get("model", "unknown"),
                    "choices": [{"index": 0, "text": " mock completion", "finish_reason": "stop"}],
                },
            )
        elif path == "/v1/embeddings":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0}],
                    "model": body.get("model", "unknown"),
                },
            )
        else:
            self._send_json(404, {"error": "not found"})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9999
    server = HTTPServer(("localhost", port), _Handler)
    print(f"Mock Ollama listening on http://localhost:{port}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down mock Ollama")
