"""Local mock LLM/API providers so demo videos capture REAL tool output.

Every port emulates one failure mode of a hosted AI endpoint:
    ok      -> 200 with an OpenAI-style chat.completion payload
    slow    -> 200 but after a delay
    429     -> rate limited
    500     -> upstream error
    401     -> invalid key
    402     -> out of credit
    hang    -> sleeps long enough to trip the client timeout
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

ROUTES: Dict[int, Dict[str, Any]] = {
    # router providers
    8901: {"mode": "ok", "model": "gpt-4o-mini", "text": "Routing demo: request handled by the primary provider."},
    8902: {"mode": "429", "msg": "Rate limit exceeded for requests. Retry after 20s."},
    8903: {"mode": "500", "msg": "upstream internal error"},
    8904: {"mode": "ok", "model": "gemini-2.0-flash", "text": "Routing demo: answer produced by the fallback provider.",
           "sleep": 0.25},
    8905: {"mode": "hang", "sleep": 6.0},
    # health probe endpoints
    8911: {"mode": "ok", "marker": "ALIVE"},
    8912: {"mode": "ok", "marker": "ALIVE", "sleep": 0.08},
    8913: {"mode": "429", "msg": "rate limited"},
    8914: {"mode": "500", "msg": "internal error"},
    8915: {"mode": "ok", "marker": "ALIVE", "sleep": 1.1},
    # chat-demo providers (primary -> secondary -> tertiary)
    8906: {"mode": "429", "msg": "Rate limit exceeded for requests. Retry after 20s."},
    8907: {"mode": "500", "msg": "upstream internal error"},
    8908: {"mode": "ok", "model": "gemini-2.0-flash",
           "text": "The weekly ops report was summarised from the health JSON and the runbook."},
}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _drain(self) -> None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            n = 0
        if n:
            self.rfile.read(n)

    def do_POST(self) -> None:  # noqa: N802
        self._drain()
        cfg = self.server.cfg  # type: ignore[attr-defined]
        if cfg.get("sleep"):
            time.sleep(cfg["sleep"])
        mode = cfg.get("mode", "ok")
        if mode == "429":
            self._send(429, {"error": {"message": cfg.get("msg", "rate limited"), "type": "rate_limit_error"}})
            return
        if mode == "500":
            self._send(500, {"error": {"message": cfg.get("msg", "upstream internal error")}})
            return
        if mode == "401":
            self._send(401, {"error": {"message": "invalid api key"}})
            return
        if mode == "402":
            self._send(402, {"error": {"message": "insufficient credit"}})
            return
        self._send(200, {
            "id": "chatcmpl-local-demo",
            "object": "chat.completion",
            "model": cfg.get("model", "mock-model"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant",
                            "content": cfg.get("text", "Mock completion for the demo recording.")},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 128, "completion_tokens": 42, "total_tokens": 170},
        })

    def do_GET(self) -> None:  # noqa: N802
        self._drain()
        cfg = self.server.cfg  # type: ignore[attr-defined]
        if cfg.get("sleep"):
            time.sleep(cfg["sleep"])
        mode = cfg.get("mode", "ok")
        if mode == "429":
            self._send(429, {"error": {"message": cfg.get("msg", "rate limited")}})
            return
        if mode == "500":
            self._send(500, {"error": {"message": cfg.get("msg", "internal error")}})
            return
        self._send(200, {"status": "ok", "marker": cfg.get("marker", "ALIVE")})

    def log_message(self, *args: Any) -> None:  # silence the access log
        return


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        # clients aborting mid-response (timeout demos) must not spam stderr
        return


def start_all(ports: List[int] | None = None) -> List[ThreadingHTTPServer]:
    servers: List[ThreadingHTTPServer] = []
    for port in (ports or sorted(ROUTES)):
        cfg = ROUTES.get(port, {"mode": "ok"})
        srv = _QuietServer(("127.0.0.1", port), _Handler)
        srv.cfg = cfg  # type: ignore[attr-defined]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
    time.sleep(0.4)
    return servers


def stop_all(servers: List[ThreadingHTTPServer]) -> None:
    for srv in servers:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
