"""Redaction tests: patterns, sensitive keys, trace cloning."""

from agent_auditor.redaction import RedactionPolicy, Redactor
from agent_auditor.schema import Step, StepType, Trace, TraceStatus


def test_redacts_api_key_and_email():
    r = Redactor()
    out = r.text("key sk-ABCDEFGH01234567890XYZ and mail to jane@example.com")
    assert "sk-ABCDEFGH01234567890XYZ" not in out
    assert "jane@example.com" not in out
    assert "REDACTED" in out


def test_redacts_aws_and_github_and_jwt():
    r = Redactor()
    assert "AKIA" not in r.text("AKIAIOSFODNN7EXAMPLE")
    assert "ghp_" not in r.text("token ghp_1234567890abcdefghij1234567890abcd")
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefgHIJ"
    assert "eyJhbGci" not in r.text(jwt)


def test_disabled_policy_passes_through():
    r = Redactor(RedactionPolicy.disabled())
    s = "sk-ABCDEFGH01234567890XYZ"
    assert r.text(s) == s


def test_sensitive_key_value_masked():
    r = Redactor()
    out = r.value({"password": "hunter2", "name": "bob", "nested": {"token": "abc123"}})
    assert out["password"] != "hunter2"
    assert out["name"] == "bob"
    assert out["nested"]["token"] != "abc123"


def test_redact_trace_returns_clone():
    tr = Trace(
        agent_name="a", task="login as jane@example.com", status=TraceStatus.SUCCESS,
        final_output="ok",
        steps=[Step(index=0, type=StepType.TOOL_CALL, tool_name="auth",
                    tool_input={"password": "secret"}, content="key sk-ABCDEFGH01234567890XYZ")],
    )
    r = Redactor()
    clone = r.redact_trace(tr)
    # original untouched
    assert "jane@example.com" in tr.task
    # clone scrubbed
    assert "jane@example.com" not in clone.task
    assert "sk-ABCDEFGH01234567890XYZ" not in clone.steps[0].content
    assert clone.steps[0].tool_input["password"] != "secret"


def test_phone_off_by_default():
    r = Redactor()
    # phone not in default categories → numeric tool data preserved
    assert "1234567" in r.text("order id 1234567")
