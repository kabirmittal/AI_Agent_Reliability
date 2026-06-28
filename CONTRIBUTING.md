# Contributing

Thanks for your interest in improving Agent Auditor.

## Development setup

```bash
git clone https://github.com/your-username/agent-auditor
cd agent-auditor
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest          # 120+ tests should pass
```

## Project layout

```
src/agent_auditor/
  schema.py        # Trace / Step / Severity models (the contract)
  tracer.py        # SDK for recording runs
  detectors/       # one file per failure-mode detector
  engine.py        # runs detectors, computes the reliability score
  metrics.py       # fleet-level aggregation
  storage/         # SQLite persistence
  adapters/        # import traces from other formats (OpenAI, generic)
  api/             # FastAPI service (optional extra)
  dashboard/       # single-file web console
  benchmark/       # compare agent architectures
tests/             # pytest suite (positive + negative per detector)
examples/          # runnable scripts and sample data
docs/              # architecture, detector reference, quickstart
```

## Adding a detector

Detectors are small, pure, single-responsibility units. To add one:

1. Create `src/agent_auditor/detectors/my_detector.py`:

   ```python
   from .base import Detector, DetectorContext, FailureCategory, Finding
   from ..schema import Trace

   class MyDetector(Detector):
       name = "my_detector"
       category = FailureCategory.NO_PROGRESS  # pick the closest category

       def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
           findings: list[Finding] = []
           # ... inspect trace.steps ...
           # Always attach evidence and an honest confidence (never 1.0 for a
           # heuristic that can be wrong).
           return findings
   ```

2. Register it in `detectors/registry.py` and export it from
   `detectors/__init__.py`.

3. Add tests in `tests/test_detectors.py` — **both** a positive case (it fires
   on the failure) and a negative case (it stays quiet on a clean run). This is
   how we keep precision and recall honest.

### Detector guidelines

- **Evidence over verdicts.** Every `Finding` must carry concrete evidence
  (step indices, the offending values) so a human can verify it.
- **Honest confidence.** Confidence should reflect how sure a heuristic can be.
  Reserve high confidence for unambiguous signals.
- **No crashes.** The engine isolates detector exceptions, but a detector
  should still be defensive about missing/odd fields.
- **Determinism.** Given the same trace, a detector must return the same
  findings. (LLM-assisted detectors gate on `requires_llm` and degrade to a
  heuristic when no model is available.)

## Tests, lint, types

```bash
pytest          # run the suite
ruff check src tests
mypy
```

Please keep the suite green and add tests for new behavior. Bug fixes should
come with a regression test that fails before the fix.
