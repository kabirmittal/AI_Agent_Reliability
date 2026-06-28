"""Command-line interface.

Usage examples
--------------
    # Audit a trace file (single trace or a JSON array of traces)
    agent-auditor audit traces.json

    # Audit and persist to a database, fail the process if any run is unreliable
    agent-auditor audit traces.json --db audits.db --fail-under 70

    # Show a stored report / fleet metrics
    agent-auditor report tr_abc123 --db audits.db
    agent-auditor metrics --db audits.db

    # Serve the API + dashboard
    agent-auditor serve --db audits.db --port 8000

Built on argparse only — no third-party CLI dependency. The ``serve`` command
needs the optional API extra.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from . import __version__
from .adapters import generic
from .engine import AuditEngine, AuditReport
from .metrics import compute_fleet_metrics
from .schema import Severity, Trace

# ANSI colors (auto-disabled when not a tty)
_USE_COLOR = sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text


_SEV_COLOR = {
    Severity.INFO: "37",
    Severity.LOW: "36",
    Severity.MEDIUM: "33",
    Severity.HIGH: "31",
    Severity.CRITICAL: "1;31",
}


def _load_traces(path: Path) -> list[Trace]:
    """Load one or many traces from a JSON file (canonical or generic shape)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else [raw]
    traces: list[Trace] = []
    for item in items:
        try:
            traces.append(Trace.model_validate(item))
        except Exception:
            traces.append(generic.from_dict(item))
    return traces


def _score_color(score: float) -> str:
    if score >= 85:
        return "32"
    if score >= 70:
        return "33"
    return "31"


def _print_report(report: AuditReport, *, verbose: bool) -> None:
    head = f"{report.agent_name}  [{report.trace_id}]"
    score = f"{report.reliability_score:.1f}/100"
    verdict = _c("PASS", "32") if report.passed else _c("FAIL", "31")
    print(f"\n{_c(head, '1')}")
    print(f"  score:   {_c(score, _score_color(report.reliability_score))}   {verdict}")
    print(f"  status:  {report.status.value}   findings: {report.num_findings}")
    if report.detectors_skipped:
        print(f"  skipped: {', '.join(report.detectors_skipped)}")
    findings = report.findings if verbose else report.top_findings(5)
    for f in sorted(findings, key=lambda x: x.weight, reverse=True):
        if f.metadata.get("detector_error"):
            continue
        sev = _c(f.severity.value.upper().ljust(8), _SEV_COLOR.get(f.severity, "37"))
        print(f"    [{sev}] {f.detector}: {f.summary}")
        if verbose:
            for ev in f.evidence:
                print(f"             - {ev}")
            if f.remediation:
                print(f"             fix: {f.remediation}")


def cmd_audit(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 2
    traces = _load_traces(path)
    engine = AuditEngine()

    store = None
    if args.db:
        from .storage import TraceStore

        store = TraceStore(args.db)

    reports: list[AuditReport] = []
    for trace in traces:
        report = engine.audit(trace)
        reports.append(report)
        if store is not None:
            store.save_trace(trace)
            store.save_report(report)
        if args.json:
            print(json.dumps(report.model_dump(mode="json"), indent=2))
        else:
            _print_report(report, verbose=args.verbose)

    if not args.json and len(reports) > 1:
        batch = compute_fleet_metrics(reports)
        print(f"\n{_c('Fleet summary', '1')}: {batch.total_runs} runs, "
              f"mean {batch.mean_score:.1f}, pass rate {batch.pass_rate*100:.0f}%")
        if batch.category_counts:
            top = ", ".join(f"{k}={v}" for k, v in list(batch.category_counts.items())[:5])
            print(f"  top failure categories: {top}")

    if store is not None:
        store.close()

    if args.fail_under is not None:
        worst = min((r.reliability_score for r in reports), default=100.0)
        if worst < args.fail_under:
            print(
                _c(f"\nFAILED: lowest score {worst:.1f} < threshold "
                   f"{args.fail_under}", "31"),
                file=sys.stderr,
            )
            return 1
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .storage import TraceStore

    with TraceStore(args.db) as store:
        report = store.get_report(args.trace_id)
        if report is None:
            print(f"error: no report for trace {args.trace_id}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(report.model_dump(mode="json"), indent=2))
        else:
            _print_report(report, verbose=True)
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    from .storage import TraceStore

    with TraceStore(args.db) as store:
        reports = store.list_reports(agent_name=args.agent, limit=100000)
    metrics = compute_fleet_metrics(reports)
    if args.json:
        print(json.dumps(metrics.model_dump(mode="json"), indent=2))
        return 0
    print(f"\n{_c('Fleet metrics', '1')}")
    print(f"  runs:        {metrics.total_runs}")
    print(f"  mean score:  {metrics.mean_score}")
    print(f"  median:      {metrics.median_score}   p10: {metrics.p10_score}")
    print(f"  pass rate:   {metrics.pass_rate*100:.1f}%")
    if metrics.category_counts:
        print("  failure categories:")
        for cat, n in metrics.category_counts.items():
            rate = metrics.category_rate.get(cat, 0)
            print(f"    {cat:24} {n:4}  ({rate*100:.0f}% of runs)")
    if metrics.per_agent:
        print("  per agent:")
        for a in metrics.per_agent:
            print(f"    {a.agent_name:24} runs={a.runs:4} mean={a.mean_score:6} "
                  f"pass={a.pass_rate*100:.0f}%")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ModuleNotFoundError:
        print("error: serving requires the API extra: pip install 'agent-auditor[api]'",
              file=sys.stderr)
        return 2
    import os

    os.environ["AUDITOR_DB"] = args.db
    uvicorn.run("agent_auditor.api.app:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agent-auditor",
        description="Reliability & failure auditing for AI agents.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("audit", help="audit a trace file (single or array)")
    pa.add_argument("file", help="path to a JSON trace file")
    pa.add_argument("--db", help="persist traces+reports to this SQLite db")
    pa.add_argument("--json", action="store_true", help="emit JSON instead of text")
    pa.add_argument("-v", "--verbose", action="store_true", help="show all findings + evidence")
    pa.add_argument("--fail-under", type=float, default=None,
                    help="exit non-zero if any run scores below this (CI gate)")
    pa.set_defaults(func=cmd_audit)

    pr = sub.add_parser("report", help="show a stored report by trace id")
    pr.add_argument("trace_id")
    pr.add_argument("--db", default="agent_auditor.db")
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_report)

    pm = sub.add_parser("metrics", help="show fleet metrics from a db")
    pm.add_argument("--db", default="agent_auditor.db")
    pm.add_argument("--agent", default=None, help="filter by agent name")
    pm.add_argument("--json", action="store_true")
    pm.set_defaults(func=cmd_metrics)

    ps = sub.add_parser("serve", help="run the API + dashboard")
    ps.add_argument("--db", default="agent_auditor.db")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)
    ps.set_defaults(func=cmd_serve)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
