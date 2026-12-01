"""
API health probe: success rate, latency percentiles, error taxonomy, alerting.

Deliverable template for Fiverr gigs:
  - "ai API monitoring with success rate latency alerts and failover"
  - "multi provider LLM endpoint health probe" (portfolio project)

Stdlib only. Python 3.9+.

Run once:
    python health_probe.py --once
Run continuously:
    python health_probe.py --interval 60 --out reports/health.json
Alert to Slack / Discord / generic webhook:
    python health_probe.py --once --webhook https://hooks.slack.com/services/XXX

Why this is not a "curl in a loop"
--------------------------------
A health check that only reports "up/down" is useless for LLM providers, where
the interesting failures are partial: HTTP 200 with a truncated body, a 429
that only hits one region, a 402 that only happens after 3pm, or a provider
that answers in 8s and blows your timeout budget. So this probe records a
*failure taxonomy* and *latency percentiles*, and treats 200-with-degraded-
content as a failure.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# Never crash on a Windows GBK console.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

DEFAULT_TIMEOUT = 30


@dataclass
class Endpoint:
    name: str
    url: str
    method: str = "GET"
    headers: Dict[str, str] = field(default_factory=dict)
    body: Optional[Any] = None
    expect_status: List[int] = field(default_factory=lambda: [200])
    expect_substring: Optional[str] = None
    timeout: int = DEFAULT_TIMEOUT


@dataclass
class Sample:
    ts: float
    endpoint: str
    ok: bool
    status: Optional[int]
    latency_ms: int
    kind: str
    error: str = ""


# --------------------------------------------------------------------------
# Taxonomy
# --------------------------------------------------------------------------
KIND_OK = "ok"
KIND_TIMEOUT = "timeout"
KIND_DNS = "dns"
KIND_TLS = "tls"
KIND_CONN = "connection"
KIND_AUTH = "auth"            # 401 / 403
KIND_BILLING = "billing"      # 402
KIND_THROTTLED = "throttled"  # 429
KIND_SERVER = "server_error"  # 5xx
KIND_CLIENT = "client_error"  # other 4xx
KIND_DEGRADED = "degraded"    # 2xx but body not what we expect
KIND_OTHER = "other"


def classify(exc: BaseException) -> tuple[str, str]:
    if isinstance(exc, urllib.error.HTTPError):
        code = exc.code
        if code in (401, 403):
            return KIND_AUTH, f"HTTP {code}"
        if code == 402:
            return KIND_BILLING, "HTTP 402 out of credit"
        if code == 429:
            return KIND_THROTTLED, "HTTP 429 rate limited"
        if 500 <= code < 600:
            return KIND_SERVER, f"HTTP {code}"
        if 400 <= code < 500:
            return KIND_CLIENT, f"HTTP {code}"
        return KIND_OTHER, f"HTTP {code}"
    if isinstance(exc, TimeoutError):
        return KIND_TIMEOUT, "timed out"
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", exc)
        txt = str(reason).lower()
        if "timed out" in txt or "timeout" in txt:
            return KIND_TIMEOUT, txt[:160]
        if "name or service not known" in txt or "getaddrinfo" in txt:
            return KIND_DNS, txt[:160]
        if "ssl" in txt or "certificate" in txt:
            return KIND_TLS, txt[:160]
        return KIND_CONN, txt[:160]
    if isinstance(exc, OSError):
        return KIND_CONN, f"{type(exc).__name__}: {exc}"[:160]
    return KIND_OTHER, f"{type(exc).__name__}: {exc}"[:160]


# --------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------
def probe_once(ep: Endpoint) -> Sample:
    started = time.monotonic()
    ts = time.time()
    data = None
    if ep.body is not None:
        data = json.dumps(ep.body).encode("utf-8") if isinstance(ep.body, (dict, list)) else str(ep.body).encode("utf-8")
    req = urllib.request.Request(
        ep.url,
        data=data,
        headers={**ep.headers, "User-Agent": "health-probe/1.0"},
        method=ep.method,
    )
    try:
        with urllib.request.urlopen(req, timeout=ep.timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            latency = int((time.monotonic() - started) * 1000)
            if resp.status not in ep.expect_status:
                return Sample(ts, ep.name, False, resp.status, latency, KIND_CLIENT,
                              f"unexpected status {resp.status}")
            if ep.expect_substring and ep.expect_substring not in body:
                return Sample(ts, ep.name, False, resp.status, latency, KIND_DEGRADED,
                              "body missing expected marker")
            return Sample(ts, ep.name, True, resp.status, latency, KIND_OK)
    except BaseException as exc:  # noqa: BLE001 - classification is the point
        latency = int((time.monotonic() - started) * 1000)
        kind, msg = classify(exc)
        return Sample(ts, ep.name, False, getattr(exc, "code", None), latency, kind, msg)


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((pct / 100) * (len(s) - 1)))))
    return round(s[k], 1)


def aggregate(samples: List[Sample], window_s: Optional[float] = None) -> Dict[str, Any]:
    if window_s:
        cutoff = time.time() - window_s
        samples = [s for s in samples if s.ts >= cutoff]

    by_ep: Dict[str, List[Sample]] = {}
    for s in samples:
        by_ep.setdefault(s.endpoint, []).append(s)

    report: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sample_count": len(samples),
        "endpoints": {},
    }

    total_ok = 0
    kinds: Dict[str, int] = {}
    for name, group in by_ep.items():
        oks = [s for s in group if s.ok]
        lats = [float(s.latency_ms) for s in oks]
        ek: Dict[str, int] = {}
        for s in group:
            if not s.ok:
                ek[s.kind] = ek.get(s.kind, 0) + 1
                kinds[s.kind] = kinds.get(s.kind, 0) + 1
        total_ok += len(oks)
        report["endpoints"][name] = {
            "checks": len(group),
            "successes": len(oks),
            "success_rate": round(len(oks) / len(group), 4) if group else 0.0,
            "latency_ms": {
                "p50": percentile(lats, 50),
                "p95": percentile(lats, 95),
                "p99": percentile(lats, 99),
                "mean": round(statistics.fmean(lats), 1) if lats else None,
                "max": max(lats) if lats else None,
            },
            "error_taxonomy": ek,
            "last_status": group[-1].status,
            "last_kind": group[-1].kind,
            "last_error": group[-1].error,
        }

    report["overall_success_rate"] = round(total_ok / len(samples), 4) if samples else None
    report["error_taxonomy"] = kinds
    return report


def render_console(report: Dict[str, Any]) -> str:
    lines = []
    lines.append(f"{'endpoint':<26}{'ok':>7}{'p50':>9}{'p95':>9}{'p99':>9}  status")
    lines.append("-" * 76)
    for name, e in report["endpoints"].items():
        lat = e["latency_ms"]
        lines.append(
            f"{name[:25]:<26}"
            f"{str(e['success_rate'] * 100) + '%':>7}"
            f"{str(lat['p50'] or '-'):>9}"
            f"{str(lat['p95'] or '-'):>9}"
            f"{str(lat['p99'] or '-'):>9}"
            f"  {e['last_kind']}"
        )
    lines.append("-" * 76)
    lines.append(f"overall success rate: {report['overall_success_rate']}")
    if report["error_taxonomy"]:
        lines.append("error taxonomy: " + ", ".join(
            f"{k}={v}" for k, v in sorted(report["error_taxonomy"].items(), key=lambda x: -x[1])))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Alerting
# --------------------------------------------------------------------------
def alert_if_breached(report: Dict[str, Any], webhook: Optional[str], min_success: float,
                      max_p95_ms: Optional[int]) -> bool:
    breached = []
    for name, e in report["endpoints"].items():
        if e["success_rate"] < min_success:
            breached.append(f"{name}: success_rate {e['success_rate']} < {min_success}")
        p95 = e["latency_ms"]["p95"]
        if max_p95_ms and p95 is not None and p95 > max_p95_ms:
            breached.append(f"{name}: p95 {p95}ms > {max_p95_ms}ms")
    if not breached:
        return False
    msg = "AI API health alert\n" + "\n".join(" - " + b for b in breached)
    print("[ALERT] " + msg.replace("\n", "\n        "), file=sys.stderr)
    if webhook:
        payload = json.dumps({"text": msg}).encode("utf-8")
        req = urllib.request.Request(webhook, data=payload,
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=10).read()
        except Exception as exc:  # noqa: BLE001
            print(f"[ALERT] webhook delivery failed: {exc}", file=sys.stderr)
    return True


# --------------------------------------------------------------------------
# Config / CLI
# --------------------------------------------------------------------------
def load_endpoints(path: Optional[str]) -> List[Endpoint]:
    if not path:
        return [Endpoint("fiverr-home", "https://www.fiverr.com")]
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [Endpoint(**e) for e in raw]


def save_history(samples: List[Sample], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")


def load_history(path: str) -> List[Sample]:
    if not os.path.isfile(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                out.append(Sample(**d))
            except Exception:
                continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", help="JSON file describing endpoints")
    ap.add_argument("--once", action="store_true", help="single round (default)")
    ap.add_argument("--interval", type=int, default=0, help="seconds between rounds")
    ap.add_argument("--rounds", type=int, default=1,
                    help="how many rounds to run; 0 = run forever (requires --interval)")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--history", default="reports/history.jsonl")
    ap.add_argument("--out", default="reports/health.json")
    ap.add_argument("--window", type=int, default=3600, help="reporting window seconds")
    ap.add_argument("--webhook", default=os.environ.get("HEALTH_WEBHOOK"))
    ap.add_argument("--min-success", type=float, default=0.95)
    ap.add_argument("--max-p95-ms", type=int, default=5000)
    args = ap.parse_args()

    endpoints = load_endpoints(args.endpoints)
    for ep in endpoints:
        ep.timeout = args.timeout

    samples = load_history(args.history)

    def one_round() -> List[Sample]:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            return list(pool.map(probe_once, endpoints))

    total_rounds = args.rounds
    if total_rounds <= 0 and args.interval <= 0:
        total_rounds = 1
    i = 0
    while total_rounds <= 0 or i < total_rounds:
        batch = one_round()
        samples.extend(batch)
        save_history(batch, args.history)
        report = aggregate(samples, window_s=args.window)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(render_console(report))
        alert_if_breached(report, args.webhook, args.min_success, args.max_p95_ms)
        i += 1
        if total_rounds > 0 and i >= total_rounds:
            break
        if args.interval > 0:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
