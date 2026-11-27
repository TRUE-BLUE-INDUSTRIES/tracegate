"""Secret / PII redaction for tracegate traces.

Only the Python standard library is used. The markers produced here are
the only representation of a secret that should ever appear in reports:
raw secret values are never returned by :func:`find_pii`.
"""

from __future__ import annotations

import copy
import re

from .trace import Step, Trace

REDACTIONS: list[tuple[str, "re.Pattern[str]"]] = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")),
    (
        "api_key",
        re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?token|token|secret)\s*=\s*[^\s,;\"']+"),
    ),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("credit_card", re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b")),
    ("ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]

REDACTION_NAMES = [name for name, _ in REDACTIONS]


def _marker(name: str) -> str:
    return f"[REDACTED:{name}]"


def redact_text(text: str) -> str:
    """Replace every secret/PII match in ``text`` with a redaction marker."""
    if not isinstance(text, str):
        text = str(text)
    out = text
    for name, pattern in REDACTIONS:
        out = pattern.sub(_marker(name), out)
    return out


def find_pii(text: str) -> list[dict]:
    """Return one finding per distinct redaction pattern present in ``text``.

    Each finding is ``{"name": ..., "match": "[REDACTED:<name>]"}``. The
    raw matched secret is never included.
    """
    if not isinstance(text, str):
        text = str(text)
    findings: list[dict] = []
    for name, pattern in REDACTIONS:
        if pattern.search(text):
            findings.append({"name": name, "match": _marker(name)})
    return findings


def _redact_value(value):
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {key: _redact_value(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(item) for item in value]
    return copy.deepcopy(value)


def _redact_span(span):
    if not isinstance(span, dict):
        return _redact_value(span)
    out = {}
    for key, value in span.items():
        if key in ("id", "source"):
            out[key] = copy.deepcopy(value)
        else:
            out[key] = _redact_value(value)
    return out


def redact_trace(trace: Trace) -> Trace:
    """Return a NEW redacted trace. The input trace is never mutated."""
    new_steps: list[Step] = []
    for step in trace.steps:
        new_steps.append(
            Step(
                type=step.type,
                content=redact_text(step.content),
                name=step.name,
                arguments=_redact_value(step.arguments),
                spans=[_redact_span(span) for span in step.spans],
                citations=list(step.citations),
                prompt_tokens=step.prompt_tokens,
                completion_tokens=step.completion_tokens,
                latency_ms=step.latency_ms,
                cost_usd=step.cost_usd,
                raw=_redact_value(step.raw),
            )
        )
    return Trace(
        steps=new_steps, run_id=trace.run_id, agent=trace.agent, model=trace.model
    )
