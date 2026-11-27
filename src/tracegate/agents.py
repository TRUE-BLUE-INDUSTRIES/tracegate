"""Scripted (deterministic, offline) agent used for demos and tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Union

from .trace import Step, Trace


class ScriptedAgent:
    """Replay a fixed list of scenarios.

    Each scenario is a dict with ``name``, ``steps`` (a list of step
    dicts) and ``expected`` ("pass" or "fail"). The agent emits exactly
    the given steps -- it does not invent, reorder, or drop any of them.
    """

    def __init__(self, scenarios: list[dict]):
        self.scenarios = scenarios

    def run_all(self) -> list[tuple[str, Trace]]:
        results: list[tuple[str, Trace]] = []
        for scenario in self.scenarios:
            name = str(scenario.get("name", "scenario"))
            steps = [Step.from_dict(step) for step in scenario.get("steps", [])]
            trace = Trace(steps=steps, run_id=f"scripted-{name}", agent="scripted")
            results.append((name, trace))
        return results


def load_scenarios(path: Union[str, os.PathLike]) -> list[dict]:
    """Load scenarios from a JSON file (a list, or {"scenarios": [...]})."""
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("scenarios"), list):
        return data["scenarios"]
    if isinstance(data, list):
        return data
    raise ValueError(f"scenarios file {path} must contain a JSON list of scenarios")
