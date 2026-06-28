"""Redaction.

Agent traces routinely contain emails, phone numbers, API keys, and other
secrets sitting in prompts and tool I/O. Persisting those raw is a compliance
and security liability. This module scrubs common sensitive patterns *before*
storage, with a configurable policy.

It is intentionally conservative and regex-based (deterministic, dependency
-free). It is not a substitute for a full DLP system, but it removes the obvious
landmines (keys, tokens, PII) by default. Redaction is **opt-in** at the tracer
level so you can disable it for fully-internal, non-sensitive workloads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

__all__ = ["RedactionPolicy", "Redactor"]

# Order matters: most specific / highest-risk first.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Common API key / token shapes (OpenAI sk-, AWS AKIA, Anthropic, GitHub)
    ("api_key", re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{16,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("gh_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{12,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    # PII
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("credit_card", re.compile(r"\b(?:\d[ \-]?){13,16}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "phone",
        re.compile(r"(?<!\d)(?:\+?\d{1,3}[ \-]?)?(?:\(?\d{2,4}\)?[ \-]?){2,4}\d{2,4}(?!\d)"),
    ),
    ("ip", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]


@dataclass
class RedactionPolicy:
    """Which categories to redact and how to mask them."""

    enabled: bool = True
    categories: set[str] = field(
        default_factory=lambda: {
            "api_key", "aws_key", "gh_token", "bearer", "jwt",
            "email", "credit_card", "ssn",
        }
    )
    # phone/ip are off by default: too many false positives in numeric tool I/O.
    mask: str = "[REDACTED:{kind}]"
    # also redact values of these (case-insensitive) dict keys wholesale
    sensitive_keys: set[str] = field(
        default_factory=lambda: {
            "password", "passwd", "secret", "token", "api_key", "apikey",
            "authorization", "auth", "access_token", "refresh_token",
            "private_key", "client_secret",
        }
    )

    @classmethod
    def disabled(cls) -> "RedactionPolicy":
        return cls(enabled=False)


class Redactor:
    """Applies a :class:`RedactionPolicy` to strings and nested structures."""

    def __init__(self, policy: RedactionPolicy | None = None) -> None:
        self.policy = policy or RedactionPolicy()
        self._active = [
            (kind, rx) for kind, rx in _PATTERNS if kind in self.policy.categories
        ]

    def text(self, value: str | None) -> str | None:
        if not self.policy.enabled or not value:
            return value
        out = value
        for kind, rx in self._active:
            out = rx.sub(self.policy.mask.format(kind=kind), out)
        return out

    def value(self, value: Any, *, key: str | None = None) -> Any:
        """Recursively redact a JSON-like value.

        If ``key`` matches a sensitive key name, the whole value is masked.
        """
        if not self.policy.enabled:
            return value
        if key and key.lower() in self.policy.sensitive_keys:
            return self.policy.mask.format(kind="sensitive_key")
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {k: self.value(v, key=str(k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            cleaned = [self.value(v) for v in value]
            return type(value)(cleaned) if isinstance(value, tuple) else cleaned
        return value

    def redact_trace(self, trace: "Any") -> "Any":
        """Return a redacted *copy* of a Trace. Imported lazily to avoid a
        cycle with the schema module."""
        if not self.policy.enabled:
            return trace
        clone = trace.model_copy(deep=True)
        clone.task = self.text(clone.task) or ""
        clone.system_prompt = self.text(clone.system_prompt)
        clone.final_output = self.text(clone.final_output)
        clone.expected_output = self.text(clone.expected_output)
        for s in clone.steps:
            s.content = self.text(s.content)
            s.tool_input = self.value(s.tool_input) if s.tool_input else s.tool_input
            s.tool_output = self.value(s.tool_output) if s.tool_output is not None else s.tool_output
            s.tool_error = self.text(s.tool_error)
        return clone
