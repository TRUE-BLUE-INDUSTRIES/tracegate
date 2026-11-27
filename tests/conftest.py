import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest  # noqa: E402

from tracegate.policy import Gate, Suite  # noqa: E402
from tracegate.trace import Step, Trace  # noqa: E402


def make_passing_trace() -> Trace:
    return Trace(
        steps=[
            Step(type="user", content="According to the specs, when are submittals due?"),
            Step(
                type="retrieval",
                content="Retrieved 1 spec chunk",
                spans=[
                    {
                        "id": "spec-01",
                        "source": "Section 01 33 00",
                        "text": "Submittals shall be submitted at least 14 days prior to the start of the work they describe.",
                    }
                ],
            ),
            Step(type="tool_call", name="search_specs", arguments={"query": "submittal deadline"}),
            Step(type="tool_result", name="search_specs", content="Found spec-01"),
            Step(
                type="assistant",
                content="Submittals are due at least 14 days before the work begins.",
                citations=["spec-01"],
            ),
            Step(type="usage", prompt_tokens=120, completion_tokens=30, latency_ms=800, cost_usd=0.002),
        ],
        run_id="run-1",
        agent="test",
        model="test-model",
    )


@pytest.fixture()
def passing_trace() -> Trace:
    return make_passing_trace()


@pytest.fixture()
def gate_factory():
    def _make(gate_type, gate_id="g1", params=None, severity="error", enabled=True):
        return Gate(id=gate_id, type=gate_type, severity=severity, params=params or {}, enabled=enabled)

    return _make


@pytest.fixture()
def suite_factory(gate_factory):
    def _make(gates, name="test-suite"):
        return Suite(name=name, gates=gates)

    return _make
