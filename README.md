# LLM API Reliability Toolkit

Small, dependency-light Python tools for the parts of an LLM product that break
after the demo: provider failures, blind spots in monitoring, and document
pipelines whose citations don't survive contact with a real PDF.

Everything here runs on the Python standard library. Optional extras (`pypdf`,
`python-docx`) are used when present and skipped cleanly when not.

> **Honest note:** these are personal engineering projects built and tested
> locally (multi-vendor gateways, a 48-hour stress test, 20+ provider
> integrations). They have not been run as managed services for paying clients.
> What I can show you is the code, the failure traces it produces, and the
> handover docs that come with it.

---

## What's in the box

| File | What it does | Typical use |
|---|---|---|
| `router_failover.py` | One OpenAI-compatible entry point over several providers. Classifies every failure (429 / 5xx / timeout / bad credential / billing) and applies a different policy to each: retryable → next provider, fatal → circuit-break that provider, unknown → surface it. | "One vendor goes down and takes the whole app with it." |
| `health_probe.py` | Scheduled endpoint probes with success rate, p50/p95/p99 latency, an error taxonomy, and webhook alerts on threshold breaches. Writes a JSON report per round. | "I only found out the API was down because a customer tweeted." |
| `rag_ingest.py` | Page-aware ingestion (PDF / DOCX / TXT / MD / HTML / JSON) into chunks that keep their page number and source path, with configurable size, overlap, dedup and exclusion rules. | "The chatbot cited page 7 of a document that has no page 7." |
| `demo/` | A local mock provider server that reproduces 429 / 500 / timeout / slow responses, so you can watch the failover trace without spending API credits. | Reproducing production behaviour on a laptop. |

---

## Quick start

### 1. Multi-provider routing with automatic failover

```bash
export OPENAI_API_KEY=...        # or whatever env names your providers.json uses
export ROUTER_PROVIDERS_FILE=examples/providers.example.json

# one-shot probe of every provider
python router_failover.py --health

# send one prompt, let the router pick the path
python router_failover.py --chat "Summarise the weekly ops report" --timeout 20

# in-process stats after a burst of calls
python router_failover.py --stats
```

The health output is a table (provider / state / ms / breaker) plus a JSON stats
blob, so it can be scraped by whatever dashboard you already use.

### 2. Endpoint monitoring with percentiles and alerts

```bash
export HEALTH_WEBHOOK="https://hooks.slack.com/services/..."

python health_probe.py --endpoints examples/endpoints.example.json --once
python health_probe.py --endpoints examples/endpoints.example.json \
    --interval 60 --rounds 60 --workers 8 \
    --min-success 0.95 --max-p95-ms 5000 \
    --history reports/history.jsonl --out reports/health.json
```

Report shape:

```json
{
  "overall_success_rate": 0.93,
  "endpoints": {
    "openai": {
      "success_rate": 0.98,
      "latency_ms": {"p50": 412, "p95": 1180, "p99": 2010},
      "last_kind": "ok",
      "last_error": null
    }
  },
  "error_taxonomy": {"retryable": 7, "fatal_credential": 1, "ok": 94}
}
```

### 3. Document ingestion with citation-ready chunks

```bash
python rag_ingest.py --input ./docs --output chunks.jsonl \
    --chunk-size 900 --overlap 120 --page-aware

python rag_ingest.py --input manual.pdf --output chunks.jsonl
```

Output is JSONL, one chunk per line, each carrying `source`, `page` (when known)
and `text`, so the answering layer can print a citation the buyer can verify.

### 4. Reproduce a failure without burning credits

```bash
python demo/mock_api.py            # starts mock providers on ports 8901-8915
python router_failover.py --chat "ping" --provider auto
```

The mock server deliberately returns 429 on one port, 500 on another, hangs on a
third and is slow on a fourth, so the router's decision tree is visible.

---

## Design notes (the part most people skip)

**Failures are not one thing.** A 429 and an invalid API key both produce an
HTTP error, but the right response is completely different: retry the 429 (or
move to the next provider), never retry the bad key — just circuit-break it and
tell the operator. `router_failover.py` encodes that distinction as
`FailureKind`.

**Latency is a distribution.** One request at 300 ms tells you nothing; the p95
across a window is what a buyer experiences. `health_probe.py` keeps a rolling
history so the percentile is computed over time, not over a single round.

**A citation is only worth something if it's checkable.** Chunks keep the page
number and source path, and the demo QA script prints the matched excerpt next
to the citation, so a human can confirm the answer came from the document.

---

## Repo layout

```
router_failover.py        multi-provider router + circuit breaker
health_probe.py           probe runner, percentiles, webhook alerts
rag_ingest.py             page-aware ingestion and chunking
examples/                 provider + endpoint config samples
demo/                     local mock provider server and demo configs
```

## License

MIT — see `LICENSE`. Use it in your own projects; if you want it wired into
your codebase with tests and a handover doc, get in touch.
