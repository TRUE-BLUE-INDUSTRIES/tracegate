"""Report generation and suite evaluation for tracegate."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union
import os

from .gates import GateResult, evaluate_gate
from .policy import Suite
from .trace import Trace


@dataclass
class Report:
    suite: str
    passed: bool
    results: list[GateResult]
    trace_summary: dict
    duration_ms: float

    def to_dict(self) -> dict:
        return {
            "suite": self.suite,
            "passed": self.passed,
            "results": [r.to_dict() for r in self.results],
            "trace_summary": self.trace_summary,
            "duration_ms": self.duration_ms,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"# tracegate report: {self.suite}",
            "",
            f"**Result:** {status}  ",
            f"**Duration:** {self.duration_ms:.2f} ms  ",
            f"**Steps:** {self.trace_summary.get('step_count', 0)} | "
            f"**Tokens:** {self.trace_summary.get('total_tokens', 0)} | "
            f"**Latency:** {self.trace_summary.get('total_latency_ms', 0)} ms | "
            f"**Cost:** ${self.trace_summary.get('total_cost_usd', 0)}",
            "",
            "| Gate | Severity | Result | Message |",
            "| --- | --- | --- | --- |",
        ]
        for result in self.results:
            outcome = "PASS" if result.passed else "FAIL"
            message = result.message.replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {result.id} | {result.severity} | {outcome} | {message} |")
        lines.append("")
        return "\n".join(lines)

    def exit_code(self) -> int:
        return 0 if self.passed else 1


def _trace_summary(trace: Trace) -> dict:
    return {
        "step_count": trace.step_count,
        "tool_calls": [step.name for step in trace.tool_calls],
        "tool_call_count": len(trace.tool_calls),
        "assistant_steps": len(trace.assistant_steps),
        "retrieval_spans": len(trace.retrieval_spans),
        "total_tokens": trace.total_tokens,
        "total_latency_ms": trace.total_latency_ms,
        "total_cost_usd": trace.total_cost_usd,
        "run_id": trace.run_id,
        "agent": trace.agent,
        "model": trace.model,
    }


def evaluate(trace: Trace, suite: Suite, *, run_id: str = "") -> Report:
    """Run all enabled gates in ``suite`` against ``trace``, in order."""
    started = time.perf_counter()
    if run_id:
        # Recorded in the summary only; the trace itself is not mutated.
        summary_run_id = run_id
    else:
        summary_run_id = trace.run_id
    results: list[GateResult] = []
    for gate in suite.gates:
        if not gate.enabled:
            continue
        results.append(evaluate_gate(trace, gate))
    duration_ms = (time.perf_counter() - started) * 1000.0
    passed = all(r.passed for r in results if r.severity != "warn")
    summary = _trace_summary(trace)
    if run_id:
        summary["run_id"] = summary_run_id
    return Report(
        suite=suite.name,
        passed=passed,
        results=results,
        trace_summary=summary,
        duration_ms=duration_ms,
    )


def evaluate_path(
    trace_path: Union[str, os.PathLike], suite_path: Union[str, os.PathLike]
) -> Report:
    """Convenience: load a trace and a suite from disk and evaluate."""
    trace = Trace.load(Path(trace_path))
    suite = Suite.load(Path(suite_path))
    return evaluate(trace, suite)
