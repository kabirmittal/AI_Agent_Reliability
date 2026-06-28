"""Engine tests: scoring transparency, robustness, batching."""

import pytest

from agent_auditor.detectors.base import (
    Detector,
    DetectorContext,
    FailureCategory,
    Finding,
)
from agent_auditor.engine import DEFAULT_PENALTIES, AuditEngine
from agent_auditor.schema import Severity, Step, StepType, Trace, TraceStatus

from fixtures import clean_trace, looping_trace, unhandled_error_trace


def test_clean_trace_scores_high():
    report = AuditEngine().audit(clean_trace())
    assert report.reliability_score >= 95
    assert report.passed
    assert report.num_findings == 0
    assert report.max_severity is None


def test_broken_trace_scores_low_and_fails():
    report = AuditEngine().audit(unhandled_error_trace())
    assert report.reliability_score < 70
    assert not report.passed
    assert report.max_severity == Severity.CRITICAL


def test_score_is_hand_derivable():
    """A single MEDIUM finding at confidence 1.0 should subtract exactly its
    penalty from 100 — the scoring must be transparent."""

    class OneMedium(Detector):
        name = "one_medium"
        category = FailureCategory.INSTRUCTION_DRIFT

        def analyze(self, trace, ctx):
            return [self._finding(trace, summary="x", confidence=1.0,
                                  severity=Severity.MEDIUM)]

    eng = AuditEngine(detectors=[OneMedium()])
    tr = clean_trace()
    report = eng.audit(tr)
    expected = 100.0 - DEFAULT_PENALTIES[Severity.MEDIUM] * 1.0
    assert report.reliability_score == pytest.approx(expected)


def test_confidence_scales_penalty():
    class HalfConf(Detector):
        name = "half_conf"
        category = FailureCategory.INSTRUCTION_DRIFT

        def analyze(self, trace, ctx):
            return [self._finding(trace, summary="x", confidence=0.5,
                                  severity=Severity.HIGH)]

    report = AuditEngine(detectors=[HalfConf()]).audit(clean_trace())
    expected = 100.0 - DEFAULT_PENALTIES[Severity.HIGH] * 0.5
    assert report.reliability_score == pytest.approx(expected)


def test_crashing_detector_is_isolated():
    class Boom(Detector):
        name = "boom"
        category = FailureCategory.NO_PROGRESS

        def analyze(self, trace, ctx):
            raise RuntimeError("kaboom")

    eng = AuditEngine(detectors=[Boom()])
    report = eng.audit(clean_trace())
    # engine must not raise; detector recorded as skipped; score not tanked
    assert "boom" in report.detectors_skipped
    assert report.reliability_score == 100.0
    assert report.num_findings == 0  # detector_error findings aren't counted


def test_llm_detector_skipped_without_llm():
    class NeedsLLM(Detector):
        name = "needs_llm"
        category = FailureCategory.HALLUCINATION
        requires_llm = True

        def analyze(self, trace, ctx):
            return [self._finding(trace, summary="x", confidence=1.0)]

    eng = AuditEngine(detectors=[NeedsLLM()])
    report = eng.audit(clean_trace())
    assert "needs_llm" in report.detectors_skipped
    assert report.num_findings == 0


def test_llm_detector_runs_with_llm():
    class NeedsLLM(Detector):
        name = "needs_llm"
        category = FailureCategory.HALLUCINATION
        requires_llm = True

        def analyze(self, trace, ctx):
            return [self._finding(trace, summary="x", confidence=1.0,
                                  severity=Severity.LOW)]

    eng = AuditEngine(detectors=[NeedsLLM()],
                      context=DetectorContext(llm=lambda p: "0.5"))
    report = eng.audit(clean_trace())
    assert "needs_llm" in report.detectors_run
    assert report.num_findings == 1


def test_error_status_applies_floor_penalty():
    tr = Trace(agent_name="a", task="t", status=TraceStatus.ERROR,
               steps=[Step(index=0, type=StepType.REASONING, content="crashed")])
    report = AuditEngine(detectors=[]).audit(tr)
    assert report.reliability_score == 70.0  # 100 - 30 floor


def test_category_cap_limits_penalty():
    """Many cost findings shouldn't drive the score below the category cap."""

    class ManyCost(Detector):
        name = "many_cost"
        category = FailureCategory.COST_ANOMALY

        def analyze(self, trace, ctx):
            return [self._finding(trace, summary=f"c{i}", confidence=1.0,
                                  severity=Severity.MEDIUM) for i in range(20)]

    report = AuditEngine(detectors=[ManyCost()]).audit(clean_trace())
    # cost_anomaly cap is 12.0, so score floors at 100 - 12
    assert report.reliability_score == pytest.approx(88.0)


def test_batch_report_aggregates():
    eng = AuditEngine()
    batch = eng.audit_many([clean_trace(), unhandled_error_trace(), looping_trace(4)])
    assert batch.count == 3
    assert 0 <= batch.mean_score <= 100
    assert 0 <= batch.pass_rate <= 1
    worst = batch.worst(1)[0]
    assert worst.reliability_score == min(r.reliability_score for r in batch.reports)


def test_top_findings_sorted_by_weight():
    report = AuditEngine().audit(unhandled_error_trace())
    weights = [f.weight for f in report.top_findings(5)]
    assert weights == sorted(weights, reverse=True)
