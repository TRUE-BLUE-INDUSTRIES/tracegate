import json

from tracegate.policy import Gate, Suite
from tracegate.runner import evaluate, evaluate_path
from tracegate.trace import Step, Trace


def test_evaluate_passing_suite(passing_trace):
    suite = Suite(name="s", gates=[
        Gate(id="allow", type="tool_allowlist", params={"allowed": ["search_specs"]}),
        Gate(id="ground", type="grounding", params={"min_overlap": 0.1}),
    ])
    report = evaluate(passing_trace, suite)
    assert report.passed
    assert report.exit_code() == 0
    assert report.suite == "s"
    assert len(report.results) == 2
    assert report.trace_summary["step_count"] == 6
    assert report.trace_summary["total_tokens"] == 150
    assert report.duration_ms >= 0


def test_evaluate_failing_error_gate(passing_trace):
    suite = Suite(name="s", gates=[Gate(id="m", type="max_steps", params={"count": 1})])
    report = evaluate(passing_trace, suite)
    assert not report.passed
    assert report.exit_code() == 1


def test_warn_gate_does_not_fail_report(passing_trace):
    suite = Suite(name="s", gates=[
        Gate(id="m", type="max_steps", severity="warn", params={"count": 1}),
        Gate(id="ok", type="max_steps", severity="error", params={"count": 100}),
    ])
    report = evaluate(passing_trace, suite)
    assert report.passed
    assert report.exit_code() == 0
    warn_result = [r for r in report.results if r.id == "m"][0]
    assert warn_result.passed is False
    assert warn_result.severity == "warn"


def test_disabled_gate_is_skipped(passing_trace):
    suite = Suite(name="s", gates=[
        Gate(id="m", type="max_steps", params={"count": 1}, enabled=False),
    ])
    report = evaluate(passing_trace, suite)
    assert report.results == []
    assert report.passed


def test_evaluate_preserves_gate_order(passing_trace):
    suite = Suite(name="s", gates=[
        Gate(id="second", type="max_steps", params={"count": 100}),
        Gate(id="first", type="max_steps", params={"count": 100}),
    ])
    report = evaluate(passing_trace, suite)
    assert [r.id for r in report.results] == ["second", "first"]


def test_report_serialization(passing_trace):
    suite = Suite(name="my-suite", gates=[Gate(id="m", type="max_steps", params={"count": 100})])
    report = evaluate(passing_trace, suite, run_id="override-1")
    data = report.to_dict()
    assert data["suite"] == "my-suite"
    assert data["passed"] is True
    assert data["results"][0]["id"] == "m"
    assert data["trace_summary"]["run_id"] == "override-1"
    parsed = json.loads(report.to_json())
    assert parsed["suite"] == "my-suite"
    markdown = report.to_markdown()
    assert "# tracegate report: my-suite" in markdown
    assert "| m |" in markdown


def test_evaluate_path(tmp_path, passing_trace):
    trace_path = tmp_path / "t.jsonl"
    passing_trace.save(trace_path)
    suite = Suite(name="s", gates=[Gate(id="m", type="max_steps", params={"count": 100})])
    suite_path = tmp_path / "s.json"
    suite_path.write_text(json.dumps(suite.to_dict()), encoding="utf-8")
    report = evaluate_path(trace_path, suite_path)
    assert report.passed


def test_evaluate_does_not_mutate_trace_run_id(passing_trace):
    suite = Suite(name="s", gates=[])
    evaluate(passing_trace, suite, run_id="other")
    assert passing_trace.run_id == "run-1"
