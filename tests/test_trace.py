import json

import pytest

from tracegate.trace import STEP_TYPES, Step, Trace, TraceError


def test_step_to_dict_omits_defaults():
    step = Step(type="user", content="hello")
    assert step.to_dict() == {"type": "user", "content": "hello"}


def test_step_to_dict_includes_non_defaults():
    step = Step(type="tool_call", name="search", arguments={"q": "x"}, prompt_tokens=3, cost_usd=0.5)
    data = step.to_dict()
    assert data["name"] == "search"
    assert data["arguments"] == {"q": "x"}
    assert data["prompt_tokens"] == 3
    assert data["cost_usd"] == 0.5


def test_step_round_trip():
    step = Step(
        type="assistant", content="answer", citations=["spec-01"],
        prompt_tokens=10, completion_tokens=5, latency_ms=12, cost_usd=0.01,
    )
    assert Step.from_dict(step.to_dict()) == step


def test_step_from_dict_unknown_keys_go_to_raw():
    step = Step.from_dict({"type": "user", "content": "hi", "future_field": {"a": 1}})
    assert step.raw == {"future_field": {"a": 1}}
    assert step.content == "hi"


def test_step_from_dict_missing_type_raises():
    with pytest.raises(TraceError):
        Step.from_dict({"content": "hi"})


def test_step_from_dict_invalid_type_raises():
    with pytest.raises(TraceError):
        Step.from_dict({"type": "not_a_type", "content": "hi"})


def test_step_constructor_invalid_type_raises():
    with pytest.raises(TraceError):
        Step(type="bogus")


def test_step_types_frozenset():
    assert STEP_TYPES == {"user", "retrieval", "tool_call", "tool_result", "assistant", "usage", "meta", "error"}


def test_trace_jsonl_round_trip(passing_trace):
    text = passing_trace.to_jsonl()
    restored = Trace.from_jsonl(text)
    assert restored.steps == passing_trace.steps
    assert restored.step_count == passing_trace.step_count


def test_trace_from_jsonl_accepts_text():
    text = '{"type": "user", "content": "hi"}\n{"type": "assistant", "content": "hello"}\n'
    trace = Trace.from_jsonl(text)
    assert trace.step_count == 2
    assert trace.assistant_steps[0].content == "hello"


def test_trace_from_jsonl_never_stats_raw_text(passing_trace, monkeypatch):
    """Regression: multi-line JSONL text must not be probed as a filesystem path.

    On POSIX, os.stat() on a long multi-line string raises OSError
    (ENAMETOOLONG) instead of returning False. Windows tolerated it, so this
    only failed in Linux CI. Patching Path.is_file ensures the parser never
    even tries for text that looks like JSON.
    """
    import pathlib

    calls = []
    original = pathlib.Path.is_file

    def spy(self, *args, **kwargs):
        calls.append(str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "is_file", spy)
    restored = Trace.from_jsonl(passing_trace.to_jsonl())
    assert restored.steps == passing_trace.steps
    assert calls == [], f"raw JSONL text was probed as a path: {calls}"


def test_trace_load_and_save(tmp_path, passing_trace):
    path = tmp_path / "trace.jsonl"
    passing_trace.save(path)
    loaded = Trace.load(path)
    assert loaded.steps == passing_trace.steps
    # from_jsonl also accepts a path string
    assert Trace.from_jsonl(str(path)).steps == passing_trace.steps


def test_trace_from_jsonl_invalid_line_raises():
    with pytest.raises(TraceError):
        Trace.from_jsonl('{"type": "user"}\nnot json\n')


def test_trace_properties(passing_trace):
    assert passing_trace.step_count == 6
    assert [s.name for s in passing_trace.tool_calls] == ["search_specs"]
    assert len(passing_trace.assistant_steps) == 1
    assert [s["id"] for s in passing_trace.retrieval_spans] == ["spec-01"]
    assert passing_trace.total_tokens == 150
    assert passing_trace.total_latency_ms == 800
    assert passing_trace.total_cost_usd == pytest.approx(0.002)


def test_trace_empty_to_jsonl():
    trace = Trace(steps=[])
    assert trace.to_jsonl() == ""
    assert Trace.from_jsonl("").step_count == 0


def test_each_step_line_is_valid_json(passing_trace):
    for line in passing_trace.to_jsonl().splitlines():
        assert isinstance(json.loads(line), dict)
