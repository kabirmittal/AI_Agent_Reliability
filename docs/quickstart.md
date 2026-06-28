# Quickstart

## Install

```bash
pip install -e .            # core (just pydantic)
pip install -e ".[api]"     # + FastAPI service and dashboard
pip install -e ".[dev]"     # + test/lint/type tooling
```

## Audit a run in three lines

```python
from agent_auditor import Tracer, AuditEngine

with Tracer("my-agent", task="What is the capital of France?") as tr:
    tr.tool_call("web_search", {"query": "capital of France"})
    tr.tool_result("web_search", output="Paris is the capital of France.")
    tr.final_answer("The capital of France is Paris.")

report = AuditEngine().audit(tr.trace)
print(report.reliability_score, report.passed)
for f in report.top_findings():
    print(f.severity.value, f.detector, f.summary)
```

The context manager records steps, times them, and — if the block raises —
marks the run as `ERROR` and re-raises. Set `audit_on_finish=True` to attach a
report to `tr.report` automatically.

## Audit logs you already have

```python
from agent_auditor.adapters import openai as oa
from agent_auditor import AuditEngine

trace = oa.from_messages(messages, agent_name="prod-bot")
report = AuditEngine().audit(trace)
```

## From the command line

```bash
# audit a file of one or many traces; gate CI on the worst score
agent-auditor audit traces.json --fail-under 70

# persist results, then inspect
agent-auditor audit traces.json --db audits.db
agent-auditor report tr_abc123 --db audits.db
agent-auditor metrics --db audits.db
```

`audit` accepts either the canonical schema or loosely-shaped dicts (it falls
back to the generic adapter).

## See the dashboard

```bash
python examples/generate_sample_data.py   # seeds demo.db + sample_traces.json
agent-auditor serve --db demo.db           # http://127.0.0.1:8000
```

Or with Docker:

```bash
docker compose up --build                  # http://127.0.0.1:8000
```

## Send traces over HTTP

```bash
curl -X POST http://127.0.0.1:8000/api/traces \
  -H 'content-type: application/json' \
  -d @examples/sample_traces.json   # (one object; the file is an array — post a single trace)
```

Read back metrics at `GET /api/metrics`, a run's report at
`GET /api/reports/{trace_id}`, and the trend at `GET /api/metrics/timeseries`.

## Compare agent architectures

```python
from agent_auditor.benchmark import BenchmarkSuite, Task

suite = BenchmarkSuite([Task("t1", "What is the capital of France?", expected_output="Paris")])
result = suite.compare({"react": react_runner, "plan_execute": pe_runner})
print(result.summary_table())
print("winner:", result.winner())
```

Each runner is a callable `(task) -> Trace`. The suite audits every run and
ranks the agents by mean reliability.

## Next

- [architecture.md](architecture.md) — how scoring and the pipeline work.
- [detectors.md](detectors.md) — what each detector catches and how to tune it.
