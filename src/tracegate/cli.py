"""Command-line interface for tracegate.

Subcommands: run, validate, demo, redact, gates.
Errors are printed to stderr and reported with exit code 2; this module
never propagates a traceback to the user.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agents import ScriptedAgent, load_scenarios
from .gates import GATE_DESCRIPTIONS
from .policy import PolicyError, Suite
from .redact import redact_trace
from .runner import evaluate
from .trace import Trace, TraceError


def _default_example(relative: str) -> Path:
    """Locate an example file, preferring the current directory."""
    cwd_candidate = Path(relative)
    if cwd_candidate.is_file():
        return cwd_candidate
    # src/tracegate/cli.py -> parents[2] is the repository root.
    try:
        root = Path(__file__).resolve().parents[2]
    except Exception:
        return cwd_candidate
    return root / relative


def _human_report(report) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Suite: {report.suite}",
        f"Result: {status}",
        f"Steps: {report.trace_summary.get('step_count', 0)}  "
        f"Tokens: {report.trace_summary.get('total_tokens', 0)}  "
        f"Latency: {report.trace_summary.get('total_latency_ms', 0)} ms  "
        f"Cost: ${report.trace_summary.get('total_cost_usd', 0)}",
        "",
        f"{'Gate':<28} {'Severity':<9} {'Result':<7} Message",
        f"{'-' * 28} {'-' * 9} {'-' * 7} {'-' * 40}",
    ]
    for result in report.results:
        outcome = "PASS" if result.passed else "FAIL"
        lines.append(f"{result.id:<28} {result.severity:<9} {outcome:<7} {result.message}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tracegate",
        description="CI-grade evaluation and governance gates for tool-calling agents.",
    )
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="Evaluate a trace against a suite.")
    run.add_argument("--trace", required=True, help="Path to a trace JSONL file.")
    run.add_argument("--suite", required=True, help="Path to a suite JSON file.")
    run.add_argument("--json", action="store_true", help="Print the report as JSON.")
    run.add_argument("--markdown", action="store_true", help="Print the report as Markdown.")
    run.add_argument("--output", default=None, help="Also write the report to this path.")
    run.add_argument(
        "--fail-on-warn", action="store_true",
        help="Exit 1 if any warn-severity gate fails.",
    )

    validate = sub.add_parser("validate", help="Validate a trace file.")
    validate.add_argument("--trace", required=True, help="Path to a trace JSONL file.")

    demo = sub.add_parser("demo", help="Run the built-in scripted demo scenarios.")
    demo.add_argument("--suite", default=None, help="Path to a suite JSON file.")
    demo.add_argument("--output-dir", default=None, help="Directory to write traces into.")

    redact = sub.add_parser("redact", help="Redact secrets/PII from a trace.")
    redact.add_argument("--trace", required=True, help="Path to a trace JSONL file.")
    redact.add_argument("--output", default=None, help="Write the redacted trace here.")

    sub.add_parser("gates", help="List available gate types.")
    return parser


def _cmd_run(args) -> int:
    trace = Trace.load(args.trace)
    suite = Suite.load(args.suite)
    report = evaluate(trace, suite)
    if args.json:
        text = report.to_json()
    elif args.markdown:
        text = report.to_markdown()
    else:
        text = _human_report(report)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    code = report.exit_code()
    if args.fail_on_warn and any(
        (not r.passed) and r.severity == "warn" for r in report.results
    ):
        code = 1
    return code


def _cmd_validate(args) -> int:
    try:
        trace = Trace.load(args.trace)
    except (TraceError, OSError) as exc:
        print(f"error: invalid trace: {exc}", file=sys.stderr)
        return 2
    print(
        f"valid trace: {trace.step_count} steps, "
        f"{len(trace.tool_calls)} tool calls, "
        f"{trace.total_tokens} tokens, "
        f"{trace.total_latency_ms} ms, "
        f"${trace.total_cost_usd:.4f}"
    )
    return 0


def _cmd_demo(args) -> int:
    scenarios_path = _default_example("examples/construction/scenarios.json")
    suite_path = Path(args.suite) if args.suite else _default_example("examples/suite.json")
    output_dir = Path(args.output_dir) if args.output_dir else _default_example("examples/traces")
    scenarios = load_scenarios(scenarios_path)
    suite = Suite.load(suite_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    agent = ScriptedAgent(scenarios)
    expected_by_name = {str(s.get("name", "")): s.get("expected") for s in scenarios}
    runs = agent.run_all()

    print(f"{'Scenario':<18} {'Expected':<9} {'Actual':<7} Match")
    print(f"{'-' * 18} {'-' * 9} {'-' * 7} {'-' * 5}")
    all_match = True
    for name, trace in runs:
        trace.save(output_dir / f"{name}.jsonl")
        report = evaluate(trace, suite)
        actual = "pass" if report.passed else "fail"
        expected = expected_by_name.get(name, "")
        match = actual == expected
        all_match = all_match and match
        print(f"{name:<18} {str(expected):<9} {actual:<7} {'yes' if match else 'NO'}")
    print(f"Demo: {'all scenarios matched expectations' if all_match else 'MISMATCH'} ({len(runs)} scenarios, suite {suite.name})")
    return 0 if all_match else 1


def _cmd_redact(args) -> int:
    trace = Trace.load(args.trace)
    redacted = redact_trace(trace)
    text = redacted.to_jsonl()
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"redacted trace written to {args.output}")
    else:
        sys.stdout.write(text)
    return 0


def _cmd_gates(args) -> int:
    print("Available gates:")
    for gate_type in sorted(GATE_DESCRIPTIONS):
        print(f"  {gate_type:<22} {GATE_DESCRIPTIONS[gate_type]}")
    return 0


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 2
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "demo":
            return _cmd_demo(args)
        if args.command == "redact":
            return _cmd_redact(args)
        if args.command == "gates":
            return _cmd_gates(args)
    except (TraceError, PolicyError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # never leak a traceback from the CLI
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
