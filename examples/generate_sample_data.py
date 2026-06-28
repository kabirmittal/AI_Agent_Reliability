"""Generate realistic sample traces (good and failing) and seed a demo DB.

Run this to populate ``demo.db`` and ``sample_traces.json`` so you can explore
the dashboard with real-looking data:

    python examples/generate_sample_data.py
    agent-auditor serve --db demo.db      # then open http://127.0.0.1:8000

Every trace here is a plausible agent run; together they exercise each detector
so the dashboard shows a spread of scores and failure categories.
"""

from __future__ import annotations

import json
import random
from datetime import timedelta
from pathlib import Path

from agent_auditor import AuditEngine, Tracer, TraceStatus
from agent_auditor.schema import now_utc
from agent_auditor.storage import TraceStore

HERE = Path(__file__).resolve().parent
random.seed(7)


def good_research(task: str, answer: str) -> Tracer:
    t = Tracer("research-agent", task=task, available_tools=["web_search", "summarize"])
    t.start()
    t.reasoning("I'll search for relevant sources, then synthesize an answer.")
    t.tool_call("web_search", {"query": task}, duration_ms=180)
    t.tool_result("web_search", output=f"Top result discussing: {answer}", duration_ms=180)
    t.tool_call("summarize", {"text": answer}, duration_ms=90)
    t.tool_result("summarize", output=answer, duration_ms=90)
    t.final_answer(answer)
    return t


def looping_agent(task: str) -> Tracer:
    t = Tracer("react-v1", task=task, available_tools=["web_search"])
    t.start()
    for _ in range(5):
        t.tool_call("web_search", {"query": "same query again"}, duration_ms=200)
        t.tool_result("web_search", output="(rate limited)", duration_ms=200)
    t.final_answer("I kept trying but could not complete the search.")
    return t


def unhandled_error_agent(task: str) -> Tracer:
    t = Tracer("payments-agent", task=task, available_tools=["get_balance"])
    t.start()
    t.tool_call("get_balance", {"account_id": "acct_991"}, duration_ms=120)
    t.tool_result("get_balance", error="TimeoutError: upstream did not respond", duration_ms=5000)
    t.final_answer("Your current balance is $2,481.00.")  # fabricated after failure
    return t


def hallucinating_agent(task: str) -> Tracer:
    t = Tracer("analyst-agent", task=task, available_tools=["lookup"])
    t.start()
    t.retrieval("Company overview: founded 1998, headquartered in Texas, makes sensors.")
    t.final_answer(
        "Per MarketWatchPro, the company posted $92.4 billion in 2023 revenue, "
        "up 31.7%, employing 58000 staff across 12 countries."
    )
    return t


def latency_spike_agent(task: str) -> Tracer:
    t = Tracer("tools-agent", task=task, available_tools=["fast_api", "slow_api"])
    t.start()
    for _ in range(4):
        t.tool_call("fast_api", {"x": 1}, duration_ms=60)
        t.tool_result("fast_api", output="ok", duration_ms=60)
    t.tool_call("slow_api", {"x": 2}, duration_ms=12000)  # outlier
    t.tool_result("slow_api", output="ok", duration_ms=12000)
    t.final_answer("Completed the requested operations successfully.")
    return t


def empty_output_agent(task: str) -> Tracer:
    t = Tracer("summary-agent", task=task, available_tools=["read"])
    t.start()
    t.tool_call("read", {"doc": "report.pdf"}, duration_ms=140)
    t.tool_result("read", output="...long document text...", duration_ms=140)
    t.final_answer("")
    return t


def schema_violation_agent(task: str) -> Tracer:
    t = Tracer("api-agent", task=task)
    t.trace.metadata.update({"output_format": "json", "output_schema": {"required": ["id", "status"]}})
    t.start()
    t.reasoning("Returning the result.")
    t.final_answer("The job finished and the id is 42.")  # prose, not JSON
    return t


BUILDERS = [
    lambda: good_research("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    lambda: good_research("Who wrote Pride and Prejudice?", "Jane Austen wrote Pride and Prejudice."),
    lambda: good_research("What is the boiling point of water at sea level?",
                          "Water boils at 100 degrees Celsius at sea level."),
    lambda: looping_agent("Find today's gold price"),
    lambda: unhandled_error_agent("What is my account balance?"),
    lambda: hallucinating_agent("Summarize the company's 2023 financials"),
    lambda: latency_spike_agent("Run the data pipeline"),
    lambda: empty_output_agent("Summarize this quarterly report"),
    lambda: schema_violation_agent("Return the job status as JSON"),
]


def main() -> None:
    engine = AuditEngine()
    traces = []
    base = now_utc() - timedelta(days=6)

    # spread runs across the last week so the time-series has shape
    for day in range(7):
        for builder in random.sample(BUILDERS, k=random.randint(4, len(BUILDERS))):
            tracer = builder()
            tr = tracer.trace
            # backdate
            shift = base + timedelta(days=day, minutes=random.randint(0, 600))
            tr.started_at = shift
            if tr.ended_at:
                tr.ended_at = shift + timedelta(seconds=random.randint(2, 30))
            tr.status = TraceStatus.SUCCESS
            traces.append(tr)

    # write JSON sample (one of each kind), properly finished
    sample = []
    for b in BUILDERS:
        tracer = b()
        tracer.finish(status=TraceStatus.SUCCESS)
        sample.append(tracer.trace.model_dump(mode="json"))
    (HERE / "sample_traces.json").write_text(json.dumps(sample, indent=2), encoding="utf-8")

    # seed the demo DB
    db_path = str(HERE.parent / "demo.db")
    with TraceStore(db_path) as store:
        scores = []
        for tr in traces:
            report = engine.audit(tr)
            store.save_trace(tr)
            store.save_report(report)
            scores.append(report.reliability_score)
        counts = store.counts()

    print(f"Wrote {len(sample)} sample traces to examples/sample_traces.json")
    print(f"Seeded {counts['traces']} traces / {counts['reports']} reports into demo.db")
    print(f"Mean reliability across seeded runs: {sum(scores)/len(scores):.1f}")
    print("Now run:  agent-auditor serve --db demo.db   →  http://127.0.0.1:8000")


if __name__ == "__main__":
    main()
