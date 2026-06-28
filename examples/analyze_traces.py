"""Batch-audit a file of traces and print fleet metrics + the worst offenders.

    python examples/analyze_traces.py examples/sample_traces.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agent_auditor import AuditEngine, compute_fleet_metrics
from agent_auditor.adapters import generic
from agent_auditor.schema import Trace


def load(path: Path) -> list[Trace]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else [raw]
    out = []
    for item in items:
        try:
            out.append(Trace.model_validate(item))
        except Exception:
            out.append(generic.from_dict(item))
    return out


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "sample_traces.json"
    traces = load(path)

    engine = AuditEngine()
    reports = [engine.audit(t) for t in traces]
    metrics = compute_fleet_metrics(reports)

    print(f"Audited {metrics.total_runs} runs")
    print(f"  mean score:  {metrics.mean_score}")
    print(f"  median:      {metrics.median_score}   p10: {metrics.p10_score}")
    print(f"  pass rate:   {metrics.pass_rate * 100:.0f}%")
    print("  failure categories (count / % of runs):")
    for cat, n in metrics.category_counts.items():
        print(f"    {cat:22} {n:3}   {metrics.category_rate.get(cat, 0) * 100:.0f}%")

    print("\nWorst runs:")
    for r in sorted(reports, key=lambda r: r.reliability_score)[:3]:
        print(f"  {r.agent_name:18} {r.reliability_score:5.1f}  "
              f"{', '.join(f.category.value for f in r.top_findings(2)) or 'clean'}")


if __name__ == "__main__":
    main()
