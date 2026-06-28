"""Audit an existing OpenAI chat-completion run — no re-instrumentation needed.

If you already log OpenAI ``messages`` arrays (system / user / assistant /
tool), the adapter turns them straight into a trace you can audit. This means
you can retro-audit production logs.

    python examples/instrument_openai_agent.py
"""

from agent_auditor import AuditEngine
from agent_auditor.adapters import openai as openai_adapter


# A representative OpenAI tool-calling conversation, the shape you'd capture
# from the API response objects (here as plain dicts).
MESSAGES = [
    {"role": "system", "content": "You are a finance assistant. Be precise."},
    {"role": "user", "content": "What was the closing price of the stock yesterday?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_quote", "arguments": '{"ticker": "ACME", "when": "yesterday"}'},
            }
        ],
        "usage": {"prompt_tokens": 64, "completion_tokens": 18},
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "ACME closed at $182.34 yesterday."},
    {"role": "assistant", "content": "ACME closed at $182.34 yesterday."},
]


def main() -> None:
    trace = openai_adapter.from_messages(
        MESSAGES,
        agent_name="openai-finance-bot",
        available_tools=["get_quote"],
    )
    print(f"Reconstructed trace with {trace.num_steps} steps "
          f"({len(trace.tool_calls())} tool call[s]).")

    report = AuditEngine().audit(trace)
    print(f"Reliability: {report.reliability_score}/100   passed={report.passed}")
    for f in report.top_findings():
        print(f"  [{f.severity.value}] {f.detector}: {f.summary}")
    if not report.findings:
        print("Clean run — grounded answer, tool used correctly, no loops.")


if __name__ == "__main__":
    main()
