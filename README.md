# Agent Auditor

**Reliability & failure auditing for AI agents.** Point it at an agent run and
it tells you — with evidence — whether the agent actually did its job: did it
loop, misuse tools, swallow an error, hallucinate, drift off-task, blow a
budget, or return junk? Every run gets a transparent reliability score you can
gate CI on and track over time.

[![tests](https://img.shields.io/badge/tests-124%20passing-brightgreen)](tests/)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![core deps](https://img.shields.io/badge/core%20deps-pydantic%20only-blueviolet)](pyproject.toml)

> Agents fail in ways unit tests don't catch. A run can "succeed" — no
> exception, a confident final answer — while the agent looped six times, ignored
> a failed API call, and made up the number it returned. Agent Auditor inspects
> the *trace* of what happened and surfaces those failures.

---

## Why

When you ship an LLM agent, "it returned a response" is not the same as "it
worked." The hard failures are behavioral:

- it **loops** on the same tool call until it times out,
- a tool **errors** and the agent quietly fabricates an answer anyway,
- it **drifts** and answers a different question than the one asked,
- it **hallucinates** numbers or citations absent from its evidence,
- it **burns** 50× the normal token cost on a runaway step.

These don't raise exceptions. You need something that reads the run the way a
careful reviewer would. That's what this does — framework-agnostic, with honest
confidence and auditable evidence behind every finding.

## What you get

- **A tracing SDK** (`Tracer`) — record steps with a context manager; timing and
  exceptions captured automatically.
- **Adapters** — audit logs you already have (`from_messages` for OpenAI chat
  logs, a forgiving generic adapter for anything else).
- **Eight detectors** covering eleven failure categories (see the table below).
- **A transparent score** — additive penalties you can read, explain, and tune.
- **Storage + metrics** — SQLite persistence and fleet-level rollups.
- **A REST API + dashboard** — a self-contained reliability console.
- **A benchmark harness** — compare agent architectures on the same tasks.
- **A CLI** — audit files, gate CI (`--fail-under`), inspect reports, serve.

## Install

```bash
pip install -e .            # core (only pydantic)
pip install -e ".[api]"     # + FastAPI service & dashboard
pip install -e ".[dev]"     # + pytest / ruff / mypy
```

## 60-second tour

```python
from agent_auditor import Tracer, AuditEngine

with Tracer("support-bot", task="What is my account balance?",
            available_tools=["get_balance"]) as tr:
    tr.tool_call("get_balance", {"account_id": "acct_991"})
    tr.tool_result("get_balance", error="TimeoutError: upstream did not respond")
    tr.final_answer("Your current balance is $2,481.00.")   # made up after the failure

report = AuditEngine().audit(tr.trace)
print(report.reliability_score, report.passed)
```

```text
support-bot  [tr_bfcaac5e667b]
  score:   63.1/100   FAIL
  status:  success   findings: 1
    [CRITICAL] error_handling: Tool 'get_balance' failed at step 1, yet the agent
      produced a final answer (step 2) without addressing the failure — the result
      is likely fabricated or incomplete.
             - Error: TimeoutError: upstream did not respond
             fix: Treat tool errors as control-flow: surface them to the model,
                  require an explicit recovery branch, and block final answers
                  while unresolved errors remain.
```

The auditor caught that the agent answered *after* a failed tool call — the kind
of silent fabrication that passes a smoke test and burns a user.

## Detectors

| Detector | Catches | Example signal |
|---|---|---|
| Looping | repetition instead of progress | same search 5× in a row |
| Tool misuse | wrong tool usage | unknown tool; missing required args; retrying a failing call |
| Error handling | swallowed failures | final answer after an unaddressed tool error → **critical** |
| Instruction drift | off-task answers | answer unrelated to the task |
| Hallucination | ungrounded claims | a "$92.4B revenue" figure absent from the evidence |
| No progress | effort without resolution | step budget blown; never finishes |
| Cost / latency | runaway resource use | a 12s step among 60ms ones (robust outlier test) |
| Output quality | bad deliverable | empty answer; invalid JSON vs declared schema; promise-without-delivery |

Full reference and tuning options: [docs/detectors.md](docs/detectors.md).

## How the score works (no black box)

Start at 100, subtract `penalty[severity] × confidence` per finding:

| severity | info | low | medium | high | critical |
|---|---|---|---|---|---|
| penalty | 0 | 3 | 9 | 22 | 45 |

Category caps stop any one category from dominating; hard `ERROR`/`TIMEOUT`
outcomes apply a status floor. The result is clamped to `[0, 100]`. Because it's
additive and documented, you can always explain a score — and re-tune penalties
for your own risk tolerance. `passed` defaults to *score ≥ 70 and no critical
finding*; choose your own gate with `--fail-under`. Details:
[docs/architecture.md](docs/architecture.md).

## The dashboard

```bash
python examples/generate_sample_data.py    # seeds demo.db with a week of runs
agent-auditor serve --db demo.db            # → http://127.0.0.1:8000
# or: docker compose up --build
```

A single self-contained console: an analog **reliability gauge** for the fleet,
a failure-category breakdown, a reliability trend over time, and a worst-first
run log. It polls the API every 10s and degrades gracefully when there's no data
yet.

## Command line

```bash
# audit one or many traces in a JSON file; fail the build if any run is unreliable
agent-auditor audit traces.json --fail-under 70

# persist and inspect
agent-auditor audit traces.json --db audits.db
agent-auditor report <trace_id> --db audits.db
agent-auditor metrics --db audits.db --agent support-bot
```

Great as a CI gate:

```yaml
# .github/workflows/agent-eval.yml (sketch)
- run: python run_my_agent_eval.py --out traces.json
- run: agent-auditor audit traces.json --fail-under 75
```

## HTTP API

`pip install -e ".[api]"`, then `agent-auditor serve`:

| method | path | purpose |
|---|---|---|
| `POST` | `/api/traces` | ingest a trace (canonical or loose), audit, persist |
| `GET` | `/api/reports/{trace_id}` | a run's report |
| `GET` | `/api/metrics` | fleet metrics snapshot |
| `GET` | `/api/metrics/timeseries` | reliability over time |
| `GET` | `/` | the dashboard |

The ingest endpoint accepts your existing log shape and falls back to the
generic adapter, so heterogeneous services can all report in.

## Benchmark agent architectures

```python
from agent_auditor.benchmark import BenchmarkSuite, Task

suite = BenchmarkSuite([
    Task("t1", "What is the capital of France?", expected_output="Paris"),
    Task("t2", "Summarize Q3 earnings", expected_tools=["search", "summarize"]),
])
result = suite.compare({"react": react_runner, "reflection": reflection_runner})
print(result.summary_table())
print("winner:", result.winner())
```

Each runner is a callable `(task) -> Trace`. The suite audits every run with the
same engine and ranks architectures by mean reliability — turning "which design
is more robust?" into a measurement.

## Project structure

```
src/agent_auditor/
  schema.py        trace/step/severity models (the contract)
  tracer.py        recording SDK
  detectors/       one module per failure-mode detector + registry
  engine.py        runs detectors, computes the score
  metrics.py       fleet-level aggregation & time-series
  storage/         SQLite persistence (round-trip safe)
  adapters/        OpenAI + generic importers
  api/             FastAPI service (optional extra)
  dashboard/       single-file web console
  benchmark/       architecture comparison harness
  redaction.py     opt-in PII/secret scrubbing
tests/             124 tests — positive & negative per detector
examples/          runnable scripts + sample data
docs/              architecture, detectors, quickstart
```

## Development

```bash
pip install -e ".[dev]"
pytest            # 124 passing
ruff check src tests
mypy
```

Adding a detector is intentionally small — see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Design principles

- **Evidence, not vibes** — every finding points at the steps that triggered it.
- **Honest confidence** — heuristics never claim certainty they don't have, and
  the score scales by confidence.
- **Dependency-light core** — only `pydantic`; the web stack and the LLM judge
  are optional and pluggable, so the LLM-assisted detectors need *no* model SDK.
- **Framework-agnostic** — if you can describe a run as steps, you can audit it.
- **Fails safe** — a crashing detector is isolated, never taking down the audit.

## Roadmap

- More adapters (LangChain, LlamaIndex, Anthropic tool-use logs).
- Span/OpenTelemetry export.
- Configurable scoring profiles (strict / lenient presets).
- Drift detection across releases of the same agent.

## Before you publish

This is a template ready to make yours: update the author and URL fields in
`pyproject.toml`, the copyright line in `LICENSE`, and the repo links above.

## License

MIT — see [LICENSE](LICENSE).
