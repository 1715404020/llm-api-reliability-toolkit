"""
Multi-provider OpenAI-compatible router with automatic failover.

Deliverable template for Fiverr gigs:
  - "ai agent workflow with smart model routing and automatic failover"
  - "ai API monitoring with success rate latency alerts and failover"

Zero hard dependencies (stdlib only). Python 3.9+.

Design notes
------------
The point of this file is not "call an API", it is the *failure taxonomy*.
A naive retry loop turns one dead API key into a full outage, because it
retries a request that can never succeed. This router separates:

  FATAL_NON_PROVIDER  400/404/422  -> the request itself is bad; do NOT retry
  FATAL_CREDENTIAL    401/403      -> key invalid; try another provider
  FATAL_BILLING       402          -> out of credit; try another provider
  RETRYABLE           429/5xx/timeout -> same provider may work later
  TRANSIENT_CONTENT   truncated/empty finish -> failover, flag as degraded

Run:
    python router_failover.py --health
    python router_failover.py --chat "hello" --provider auto
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

# Never crash on a Windows GBK console.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

DEFAULT_TIMEOUT = 60


# --------------------------------------------------------------------------
# Provider registry
# --------------------------------------------------------------------------
@dataclass
class Provider:
    name: str
    base_url: str
    model: str
    api_key_env: str
    weight: int = 1
    supports_streaming: bool = True

    def key(self) -> Optional[str]:
        return os.environ.get(self.api_key_env) or None


def default_providers() -> List[Provider]:
    """
    Override via providers.json (same shape as the returned list) or via env.
    Every provider here speaks the OpenAI /v1/chat/completions dialect.
    """
    cfg_path = os.environ.get("ROUTER_PROVIDERS_FILE", "providers.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return [Provider(**p) for p in raw]

    return [
        Provider("openai", "https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY"),
        Provider("anthropic",
                 "https://api.anthropic.com/v1", "claude-3-5-sonnet-latest", "ANTHROPIC_API_KEY"),
        Provider("deepseek", "https://api.deepseek.com/v1", "deepseek-chat", "DEEPSEEK_API_KEY"),
        Provider("gemini",
                 "https://generativelanguage.googleapis.com/v1beta/openai",
                 "gemini-2.0-flash", "GEMINI_API_KEY"),
        Provider("openrouter", "https://openrouter.ai/api/v1", "openai/gpt-4o-mini", "OPENROUTER_API_KEY"),
    ]


# --------------------------------------------------------------------------
# Failure taxonomy
# --------------------------------------------------------------------------
class FailureKind:
    FATAL_REQUEST = "fatal_request"        # 4xx other than auth/billing: bad payload
    FATAL_CREDENTIAL = "fatal_credential"  # 401 / 403
    FATAL_BILLING = "fatal_billing"        # 402
    RETRYABLE = "retryable"                # 429 / 5xx / network / timeout
    DEGRADED = "degraded"                  # upstream answered but content unusable
    OK = "ok"


RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


@dataclass
class Attempt:
    provider: str
    model: str
    kind: str
    status: Optional[int] = None
    latency_ms: int = 0
    error: str = ""


@dataclass
class CircuitBreaker:
    """Open the breaker after N consecutive failures; half-open after cooldown."""

    threshold: int = 3
    cooldown_s: float = 30.0
    failures: int = 0
    opened_at: Optional[float] = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def is_open(self) -> bool:
        with self.lock:
            if self.opened_at is None:
                return False
            if time.monotonic() - self.opened_at >= self.cooldown_s:
                # half-open: allow one trial request
                self.opened_at = None
                self.failures = max(0, self.failures - 1)
                return False
            return True

    def record(self, ok: bool) -> None:
        with self.lock:
            if ok:
                self.failures = 0
                self.opened_at = None
                return
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = time.monotonic()

    def state(self) -> str:
        with self.lock:
            if self.opened_at is None:
                return "closed"
            if time.monotonic() - self.opened_at >= self.cooldown_s:
                return "half_open"
            return "open"


# --------------------------------------------------------------------------
# HTTP call
# --------------------------------------------------------------------------
def _extract_error(body: str) -> str:
    try:
        j = json.loads(body)
    except Exception:
        return body[:300]
    err = j.get("error")
    if isinstance(err, dict):
        return str(err.get("message") or err.get("type") or err)[:300]
    if isinstance(err, str):
        return err[:300]
    return str(j)[:300]


def call_provider(
    provider: Provider,
    messages: List[Dict[str, Any]],
    timeout: int = DEFAULT_TIMEOUT,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> tuple[Optional[Dict[str, Any]], Attempt]:
    """Returns (payload, attempt). payload is None on failure."""
    key = provider.key()
    started = time.monotonic()
    if not key:
        return None, Attempt(provider.name, provider.model, FailureKind.FATAL_CREDENTIAL,
                             error=f"missing env {provider.api_key_env}")

    payload: Dict[str, Any] = {
        "model": provider.model,
        "messages": messages,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if extra:
        payload.update(extra)

    url = provider.base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "multi-provider-router/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            latency = int((time.monotonic() - started) * 1000)
            try:
                data = json.loads(body)
            except Exception:
                return None, Attempt(provider.name, provider.model, FailureKind.DEGRADED,
                                     status=resp.status, latency_ms=latency,
                                     error="non-JSON response body")
            text = _first_text(data)
            if text is None or not text.strip():
                return None, Attempt(provider.name, provider.model, FailureKind.DEGRADED,
                                     status=resp.status, latency_ms=latency,
                                     error="empty or truncated completion")
            return data, Attempt(provider.name, provider.model, FailureKind.OK,
                                 status=resp.status, latency_ms=latency)
    except urllib.error.HTTPError as e:
        latency = int((time.monotonic() - started) * 1000)
        body = e.read().decode("utf-8", "replace") if e.fp else ""
        msg = _extract_error(body)
        if e.code in (401, 403):
            kind = FailureKind.FATAL_CREDENTIAL
        elif e.code == 402:
            kind = FailureKind.FATAL_BILLING
        elif e.code in RETRYABLE_STATUS:
            kind = FailureKind.RETRYABLE
        elif 400 <= e.code < 500:
            kind = FailureKind.FATAL_REQUEST
        else:
            kind = FailureKind.RETRYABLE
        return None, Attempt(provider.name, provider.model, kind, status=e.code,
                             latency_ms=latency, error=msg)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        latency = int((time.monotonic() - started) * 1000)
        return None, Attempt(provider.name, provider.model, FailureKind.RETRYABLE,
                             latency_ms=latency, error=f"{type(e).__name__}: {e}")


def _first_text(data: Dict[str, Any]) -> Optional[str]:
    try:
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):  # some providers return content blocks
            parts = [c.get("text", "") for c in content if isinstance(c, dict)]
            return "".join(parts)
        return content if isinstance(content, str) else None
    except Exception:
        return None


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------
class Router:
    def __init__(
        self,
        providers: Optional[List[Provider]] = None,
        breaker_threshold: int = 3,
        breaker_cooldown: float = 30.0,
        max_attempts: Optional[int] = None,
        seed: Optional[int] = None,
    ):
        self.providers = providers if providers is not None else default_providers()
        self.breakers = {
            p.name: CircuitBreaker(threshold=breaker_threshold, cooldown_s=breaker_cooldown)
            for p in self.providers
        }
        self.max_attempts = max_attempts
        self._rng = random.Random(seed)
        self.history: List[Attempt] = []

    # -- ordering ----------------------------------------------------------
    def order(self, preferred: str = "auto") -> List[Provider]:
        avail = [p for p in self.providers if p.key()]
        if not avail:
            return []
        if preferred and preferred != "auto":
            pref = [p for p in avail if p.name == preferred]
            rest = [p for p in avail if p.name != preferred]
            return pref + rest
        # weighted shuffle so traffic spreads, without a full priority stack
        pool = list(avail)
        self._rng.shuffle(pool)
        pool.sort(key=lambda p: -p.weight)
        return pool

    # -- main call ---------------------------------------------------------
    def chat(
        self,
        messages: List[Dict[str, Any]],
        preferred: str = "auto",
        timeout: int = DEFAULT_TIMEOUT,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        candidates = self.order(preferred)
        if not candidates:
            return {
                "ok": False,
                "error": "no provider has an API key configured",
                "attempts": [],
            }

        attempts: List[Attempt] = []
        limit = self.max_attempts or len(candidates)
        for provider in candidates[:limit]:
            if self.breakers[provider.name].is_open():
                attempts.append(Attempt(provider.name, provider.model, FailureKind.RETRYABLE,
                                        error="circuit breaker open"))
                continue
            data, att = call_provider(provider, messages, timeout=timeout,
                                      temperature=temperature, max_tokens=max_tokens,
                                      extra=extra)
            attempts.append(att)
            self.history.append(att)
            self.breakers[provider.name].record(att.kind == FailureKind.OK)
            if att.kind == FailureKind.OK:
                return {
                    "ok": True,
                    "provider": provider.name,
                    "model": provider.model,
                    "text": _first_text(data),
                    "latency_ms": att.latency_ms,
                    "attempts": [a.__dict__ for a in attempts],
                    "degraded": False,
                }
            # FATAL_REQUEST means our payload is wrong -> retrying elsewhere
            # will fail identically. Stop early.
            if att.kind == FailureKind.FATAL_REQUEST:
                break
            # otherwise fall through to the next provider
        return {
            "ok": False,
            "error": attempts[-1].error if attempts else "unknown",
            "attempts": [a.__dict__ for a in attempts],
        }

    # -- introspection -----------------------------------------------------
    def health(self, timeout: int = 20) -> List[Dict[str, Any]]:
        out = []
        probe = [{"role": "user", "content": "ping"}]
        for p in self.providers:
            if not p.key():
                out.append({"provider": p.name, "model": p.model, "state": "no_key",
                            "breaker": self.breakers[p.name].state(), "latency_ms": None})
                continue
            data, att = call_provider(p, probe, timeout=timeout, max_tokens=8)
            out.append({
                "provider": p.name,
                "model": p.model,
                "state": "ok" if att.kind == FailureKind.OK else att.kind,
                "status": att.status,
                "latency_ms": att.latency_ms,
                "breaker": self.breakers[p.name].state(),
                "error": att.error[:160],
            })
        return out

    def stats(self) -> Dict[str, Any]:
        by_provider: Dict[str, Dict[str, Any]] = {}
        for a in self.history:
            s = by_provider.setdefault(a.provider, {"total": 0, "ok": 0, "lat": []})
            s["total"] += 1
            if a.kind == FailureKind.OK:
                s["ok"] += 1
            if a.latency_ms:
                s["lat"].append(a.latency_ms)
        for name, s in by_provider.items():
            lat = sorted(s["lat"])
            s["success_rate"] = round(s["ok"] / s["total"], 4) if s["total"] else 0.0
            s["p50_ms"] = _pct(lat, 50)
            s["p95_ms"] = _pct(lat, 95)
            s.pop("lat", None)
        return by_provider


def _pct(sorted_vals: List[int], pct: float) -> Optional[int]:
    if not sorted_vals:
        return None
    k = max(0, min(len(sorted_vals) - 1, int(round((pct / 100) * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat", help="single prompt to send")
    ap.add_argument("--provider", default="auto", help="provider name or 'auto'")
    ap.add_argument("--health", action="store_true", help="probe every provider and exit")
    ap.add_argument("--stats", action="store_true", help="print in-process stats")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    args = ap.parse_args()

    router = Router()
    if args.health:
        rows = router.health(timeout=args.timeout)
        print(f"{'provider':<14}{'state':<18}{'ms':>7}  breaker")
        for r in rows:
            print(f"{r['provider']:<14}{r['state']:<18}{str(r['latency_ms'] or '-'):>7}  {r['breaker']}")
        print(json.dumps(router.stats(), indent=2))
        return

    if args.stats:
        print(json.dumps(router.stats(), indent=2))
        return

    if args.chat:
        res = router.chat([{"role": "user", "content": args.chat}],
                          preferred=args.provider, timeout=args.timeout)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    ap.print_help()


if __name__ == "__main__":
    main()
