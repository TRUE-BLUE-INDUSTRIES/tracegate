"""Trace data model for tracegate.

A trace is an ordered list of steps recorded from a tool-calling agent run.
Traces are stored as JSONL: one JSON object per step, one step per line.
Only the Python standard library is used.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

STEP_TYPES = frozenset(
    {"user", "retrieval", "tool_call", "tool_result", "assistant", "usage", "meta", "error"}
)


class TraceError(Exception):
    """Raised when a trace or step is malformed."""


@dataclass
class Step:
    type: str
    content: str = ""
    name: str = ""
    arguments: dict = field(default_factory=dict)
    spans: list[dict] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0
    raw: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.type, str) or self.type not in STEP_TYPES:
            raise TraceError(
                f"invalid step type: {self.type!r} (expected one of {sorted(STEP_TYPES)})"
            )
        if not isinstance(self.arguments, dict):
            raise TraceError("step 'arguments' must be a dict")
        if not isinstance(self.spans, list):
            raise TraceError("step 'spans' must be a list")
        if not isinstance(self.citations, list):
            raise TraceError("step 'citations' must be a list")
        if not isinstance(self.raw, dict):
            raise TraceError("step 'raw' must be a dict")

    def to_dict(self) -> dict:
        """Return a compact dict, omitting empty/default fields."""
        out: dict[str, Any] = {"type": self.type}
        if self.content != "":
            out["content"] = self.content
        if self.name != "":
            out["name"] = self.name
        if self.arguments != {}:
            out["arguments"] = self.arguments
        if self.spans != []:
            out["spans"] = self.spans
        if self.citations != []:
            out["citations"] = self.citations
        if self.prompt_tokens != 0:
            out["prompt_tokens"] = self.prompt_tokens
        if self.completion_tokens != 0:
            out["completion_tokens"] = self.completion_tokens
        if self.latency_ms != 0:
            out["latency_ms"] = self.latency_ms
        if self.cost_usd != 0.0:
            out["cost_usd"] = self.cost_usd
        if self.raw != {}:
            out["raw"] = self.raw
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Step":
        """Build a Step from a dict.

        Unknown keys are preserved in ``raw``. A missing or invalid
        ``type`` raises :class:`TraceError`.
        """
        if not isinstance(data, dict):
            raise TraceError(f"step must be a JSON object, got {type(data).__name__}")
        if "type" not in data:
            raise TraceError("step is missing required field 'type'")
        step_type = data["type"]
        if not isinstance(step_type, str) or step_type not in STEP_TYPES:
            raise TraceError(
                f"invalid step type: {step_type!r} (expected one of {sorted(STEP_TYPES)})"
            )
        known = {
            "content",
            "name",
            "arguments",
            "spans",
            "citations",
            "prompt_tokens",
            "completion_tokens",
            "latency_ms",
            "cost_usd",
            "raw",
        }
        raw: dict[str, Any] = {}
        existing_raw = data.get("raw")
        if isinstance(existing_raw, dict):
            raw.update(existing_raw)
        elif existing_raw is not None:
            raw["raw"] = existing_raw
        for key, value in data.items():
            if key == "type" or key in known:
                continue
            raw[key] = value

        def _int_field(key: str) -> int:
            value = data.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TraceError(f"step field {key!r} must be a number")
            return int(value)

        def _float_field(key: str) -> float:
            value = data.get(key, 0.0)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TraceError(f"step field {key!r} must be a number")
            return float(value)

        arguments = data.get("arguments", {})
        if not isinstance(arguments, dict):
            raise TraceError("step 'arguments' must be a dict")
        spans = data.get("spans", [])
        if not isinstance(spans, list):
            raise TraceError("step 'spans' must be a list")
        citations = data.get("citations", [])
        if not isinstance(citations, list):
            raise TraceError("step 'citations' must be a list")
        content = data.get("content", "")
        if not isinstance(content, str):
            content = str(content)
        name = data.get("name", "")
        if not isinstance(name, str):
            name = str(name)
        return cls(
            type=step_type,
            content=content,
            name=name,
            arguments=dict(arguments),
            spans=list(spans),
            citations=list(citations),
            prompt_tokens=_int_field("prompt_tokens"),
            completion_tokens=_int_field("completion_tokens"),
            latency_ms=_int_field("latency_ms"),
            cost_usd=_float_field("cost_usd"),
            raw=raw,
        )


@dataclass
class Trace:
    steps: list[Step]
    run_id: str = ""
    agent: str = ""
    model: str = ""

    def __post_init__(self) -> None:
        for step in self.steps:
            if not isinstance(step, Step):
                raise TraceError("trace steps must be Step instances")
            if step.type not in STEP_TYPES:
                raise TraceError(f"invalid step type: {step.type!r}")

    @classmethod
    def from_jsonl(cls, source: Union[str, os.PathLike]) -> "Trace":
        """Parse a trace from JSONL text, or from a path to a JSONL file.

        A ``pathlib.Path`` is always read as a file. A string is treated as a
        path only when it is short, contains no newline, does not look like
        JSON, and names an existing file; otherwise it is JSONL text.

        The newline/size/JSON checks matter: on POSIX, calling
        ``os.stat()`` on a multi-line JSONL string raises ``ENAMETOOLONG``
        rather than returning False, so probing every string as a possible
        path would corrupt otherwise-valid traces. Windows tolerated it, which
        is why this only surfaced in Linux CI.
        """
        if isinstance(source, os.PathLike):
            text = Path(source).read_text(encoding="utf-8")
        elif isinstance(source, str):
            looks_like_path = (
                "\n" not in source
                and len(source) <= 4096
                and not source.lstrip().startswith(("{", "["))
            )
            if looks_like_path:
                candidate = Path(source)
                try:
                    if candidate.is_file():
                        text = candidate.read_text(encoding="utf-8")
                    else:
                        text = source
                except (OSError, ValueError):
                    text = source
            else:
                text = source
        else:
            raise TraceError(
                f"from_jsonl expects str or path, got {type(source).__name__}"
            )
        steps: list[Step] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise TraceError(f"line {lineno}: invalid JSON: {exc}") from exc
            try:
                steps.append(Step.from_dict(data))
            except TraceError as exc:
                raise TraceError(f"line {lineno}: {exc}") from exc
        return cls(steps=steps)

    def to_jsonl(self) -> str:
        """Serialize the trace as JSONL (one step per line)."""
        lines = [json.dumps(step.to_dict(), ensure_ascii=False) for step in self.steps]
        return "\n".join(lines) + ("\n" if lines else "")

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> "Trace":
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise TraceError(f"cannot read trace file {path}: {exc}") from exc
        return cls.from_jsonl(text)

    def save(self, path: Union[str, os.PathLike]) -> None:
        Path(path).write_text(self.to_jsonl(), encoding="utf-8")

    @property
    def tool_calls(self) -> list[Step]:
        return [s for s in self.steps if s.type == "tool_call"]

    @property
    def assistant_steps(self) -> list[Step]:
        return [s for s in self.steps if s.type == "assistant"]

    @property
    def retrieval_spans(self) -> list[dict]:
        spans: list[dict] = []
        for step in self.steps:
            if step.type == "retrieval":
                spans.extend(step.spans)
        return spans

    @property
    def total_tokens(self) -> int:
        return sum(s.prompt_tokens + s.completion_tokens for s in self.steps)

    @property
    def total_latency_ms(self) -> int:
        return sum(s.latency_ms for s in self.steps)

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    @property
    def step_count(self) -> int:
        return len(self.steps)
