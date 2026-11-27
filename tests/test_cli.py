import json
import subprocess
import sys
from pathlib import Path

from tracegate.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _write(tmp_path, passing_trace, suite_dict=None):
    trace_path = tmp_path / "trace.jsonl"
    passing_trace.save(trace_path)
    suite = suite_dict or {
        "name": "cli-suite",
        "gates": [
            {"id": "allow", "type": "tool_allowlist", "params": {"allowed": ["search_specs"]}},
            {"id": "steps", "type": "max_steps", "params": {"count": 20}},
        ],
    }
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(json.dumps(suite), encoding="utf-8")
    return trace_path, suite_path


def test_cli_gates(capsys):
    assert main(["gates"]) == 0
    out = capsys.readouterr().out
    for name in ("tool_allowlist", "grounding", "no_pii", "max_steps"):
        assert name in out


def test_cli_validate_ok(tmp_path, passing_trace, capsys):
    trace_path, _ = _write(tmp_path, passing_trace)
    assert main(["validate", "--trace", str(trace_path)]) == 0
    assert "6 steps" in capsys.readouterr().out


def test_cli_validate_missing_file(tmp_path, capsys):
    assert main(["validate", "--trace", str(tmp_path / "nope.jsonl")]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_validate_invalid_trace(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"type": "bogus"}\n', encoding="utf-8")
    assert main(["validate", "--trace", str(bad)]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_run_pass(tmp_path, passing_trace, capsys):
    trace_path, suite_path = _write(tmp_path, passing_trace)
    code = main(["run", "--trace", str(trace_path), "--suite", str(suite_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    assert "allow" in out


def test_cli_run_fail_exit_1(tmp_path, passing_trace, capsys):
    suite = {"name": "s", "gates": [{"id": "m", "type": "max_steps", "params": {"count": 1}}]}
    trace_path, suite_path = _write(tmp_path, passing_trace, suite)
    code = main(["run", "--trace", str(trace_path), "--suite", str(suite_path)])
    assert code == 1
    assert "FAIL" in capsys.readouterr().out


def test_cli_run_json_and_output(tmp_path, passing_trace, capsys):
    trace_path, suite_path = _write(tmp_path, passing_trace)
    output = tmp_path / "report.json"
    code = main(["run", "--trace", str(trace_path), "--suite", str(suite_path), "--json", "--output", str(output)])
    assert code == 0
    out = capsys.readouterr().out
    assert json.loads(out)["suite"] == "cli-suite"
    assert json.loads(output.read_text(encoding="utf-8"))["suite"] == "cli-suite"


def test_cli_run_markdown(tmp_path, passing_trace, capsys):
    trace_path, suite_path = _write(tmp_path, passing_trace)
    assert main(["run", "--trace", str(trace_path), "--suite", str(suite_path), "--markdown"]) == 0
    assert "# tracegate report" in capsys.readouterr().out


def test_cli_run_fail_on_warn(tmp_path, passing_trace, capsys):
    suite = {"name": "s", "gates": [{"id": "m", "type": "max_steps", "severity": "warn", "params": {"count": 1}}]}
    trace_path, suite_path = _write(tmp_path, passing_trace, suite)
    assert main(["run", "--trace", str(trace_path), "--suite", str(suite_path)]) == 0
    capsys.readouterr()
    assert main(["run", "--trace", str(trace_path), "--suite", str(suite_path), "--fail-on-warn"]) == 1


def test_cli_run_missing_file_returns_2(tmp_path, capsys):
    code = main(["run", "--trace", str(tmp_path / "x.jsonl"), "--suite", str(tmp_path / "y.json")])
    assert code == 2
    err = capsys.readouterr().err
    assert "error" in err
    assert "Traceback" not in err


def test_cli_redact_to_output(tmp_path, passing_trace, capsys):
    secret_path = tmp_path / "secret.jsonl"
    from tracegate.trace import Step, Trace
    Trace(steps=[Step(type="user", content="mail me at bob@example.com")]).save(secret_path)
    out_path = tmp_path / "redacted.jsonl"
    assert main(["redact", "--trace", str(secret_path), "--output", str(out_path)]) == 0
    text = out_path.read_text(encoding="utf-8")
    assert "bob@example.com" not in text
    assert "[REDACTED:email]" in text


def test_cli_redact_stdout(tmp_path, capsys):
    from tracegate.trace import Step, Trace
    secret_path = tmp_path / "secret.jsonl"
    Trace(steps=[Step(type="user", content="ip 10.0.0.1")]).save(secret_path)
    assert main(["redact", "--trace", str(secret_path)]) == 0
    assert "[REDACTED:ipv4]" in capsys.readouterr().out


def test_cli_demo(tmp_path, capsys):
    out_dir = tmp_path / "traces"
    code = main(["demo", "--output-dir", str(out_dir)])
    assert code == 0
    out = capsys.readouterr().out
    for name in ("passing", "ungrounded", "injection", "budget_overrun"):
        assert name in out
        assert (out_dir / f"{name}.jsonl").is_file()
    assert "all scenarios matched" in out


def test_cli_no_args_returns_2(capsys):
    assert main([]) == 2


def test_module_entrypoint_gates():
    # Inherit the full environment: on Windows, Python needs SYSTEMROOT and
    # other variables merely to initialize hash randomization. Scrubbing down
    # to PATH+PYTHONPATH made `python -m tracegate` fail before our code ran.
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-m", "tracegate", "gates"],
        cwd=str(ROOT), capture_output=True, text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "tool_allowlist" in result.stdout
