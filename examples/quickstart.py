"""Minimal quickstart: instrument an agent, audit the run, read the report.

    python examples/quickstart.py
"""

from agent_auditor import AuditEngine, Tracer


def main() -> None:
    # 1. Record what your agent did. Use the context manager so exceptions and
    #    timing are captured automatically.
    with Tracer("quickstart-agent",
                task="What is the capital of France?",
                available_tools=["web_search"]) as tr:
        tr.reasoning("I should look this up to be sure.")
        tr.tool_call("web_search", {"query": "capital of France"})
        tr.tool_result("web_search", output="Paris is the capital of France.")
        tr.final_answer("The capital of France is Paris.")

    # 2. Audit the trace.
    report = AuditEngine().audit(tr.trace)

    # 3. Inspect the result.
    print(f"agent:  {report.agent_name}")
    print(f"score:  {report.reliability_score}/100   passed={report.passed}")
    print(f"findings: {report.num_findings}")
    for f in report.top_findings():
        print(f"  [{f.severity.value}] {f.detector}: {f.summary}")

    if not report.findings:
        print("\nNo issues found — this run looks reliable.")


if __name__ == "__main__":
    main()
