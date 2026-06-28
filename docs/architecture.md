# Architecture

Agent Auditor is a pipeline: **record → detect → score → persist → observe**.
Each stage is independent, so you can adopt only the parts you need.

```
            ┌────────────┐     ┌──────────────┐     ┌──────────────┐
 your agent │   Tracer    │     │  AuditEngine │     │  TraceStore  │
 ──────────▶│  (SDK) or   │────▶│  detectors → │────▶│  (SQLite)    │
   run      │  adapters   │ Trace│  score       │Report│             │
            └────────────┘     └──────────────┘     └──────┬───────┘
                                                            │
                                              ┌─────────────┴───────────┐
                                              │  metrics  │  FastAPI +   │
                                              │  (fleet)  │  dashboard   │
                                              └───────────────────────────┘
```

## 1. The trace is the contract

Everything centers on one data model: a `Trace` is an ordered list of `Step`s.
A step has a `type` (`llm_call`, `tool_call`, `tool_result`, `reasoning`,
`final_answer`, `retrieval`, `human_input`) plus the relevant payload (tool
name/args, tokens, cost, latency, content). The schema is strict
(`extra="forbid"`, timezone-aware UTC timestamps, validated tool steps) so bad
data is caught at the boundary rather than corrupting an audit.

You produce traces three ways:

- **`Tracer`** — a small SDK with a context manager that records steps, times
  them, captures exceptions as an `ERROR` status, and can audit on finish.
- **Adapters** — `adapters.openai.from_messages()` turns an OpenAI chat log
  into a trace; `adapters.generic.from_dict()` forgivingly maps loosely-shaped
  dicts. This lets you retro-audit logs you already have.
- **By hand** — construct `Trace`/`Step` objects directly.

## 2. Detection

The `AuditEngine` runs a list of detectors over the trace. Detectors are pure,
single-responsibility, and isolated: if one raises, the engine records it as a
skipped detector (an `info` finding tagged `detector_error`) and keeps going —
a buggy detector can never crash an audit or silently tank a score. Detectors
that need an LLM declare `requires_llm = True` and are skipped (not failed) when
no model is configured.

See [detectors.md](detectors.md) for the catalogue.

## 3. Scoring — transparent by design

The reliability score is **not** a black box. It starts at 100 and subtracts a
penalty for each finding:

```
penalty(finding) = base_penalty[severity] * confidence
```

with default base penalties:

| severity | penalty |
|---|---|
| info | 0 |
| low | 3 |
| medium | 9 |
| high | 22 |
| critical | 45 |

Two guards keep the score sensible:

- **Category caps** limit how much any single category can subtract (e.g.
  cost/latency is capped so a flurry of latency blips can't dominate a run that
  was otherwise fine).
- **Status floors** subtract a fixed amount for a hard `ERROR` (−30) or
  `TIMEOUT` (−20) outcome.

The final score is clamped to `[0, 100]`. Because the math is additive and
documented, you can always explain *why* a run scored what it did — and you can
re-tune penalties for your risk tolerance.

`passed` is a convenience verdict (`score ≥ 70` and no critical finding) meant
for CI gating; pick your own threshold with `--fail-under`.

## 4. Persistence

`TraceStore` is a thin SQLite layer (WAL mode, indexed columns, JSON blobs for
the full objects, foreign-key cascade from trace → report). It supports listing
and filtering by agent, score, and time. Traces and reports round-trip exactly
— computed fields are stripped on read so strict validation still holds.

## 5. Observation

- **`metrics.compute_fleet_metrics()`** rolls many reports into fleet stats:
  mean/median/p10 score, pass rate, severity and category counts, per-agent
  breakdowns, and detector-skip tallies.
- **`metrics.reliability_timeseries()`** buckets reports by hour/day/week.
- **The API** (`agent_auditor.api`) exposes ingest + read endpoints.
- **The dashboard** (served at `/`) is a single self-contained HTML file that
  visualizes the above: a reliability gauge, category breakdown, trend, and a
  worst-first run log.

## Design principles

- **Real evidence, not vibes.** Every finding points at the steps that triggered
  it.
- **Honest uncertainty.** Heuristics report calibrated confidence; the score
  reflects it.
- **Dependency-light core.** Only `pydantic`. The web stack and the LLM judge
  are optional and pluggable.
- **Framework-agnostic.** Nothing assumes a particular agent framework; if you
  can describe what happened as steps, you can audit it.
