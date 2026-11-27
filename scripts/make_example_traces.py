#!/usr/bin/env python3
"""Regenerate examples/traces/*.jsonl from examples/construction/scenarios.json.

Run from the repository root:

    python scripts/make_example_traces.py

Uses only the Python standard library so the example traces can never
drift from the scenarios they are generated from.
"""

import json
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    scenarios_path = root / "examples" / "construction" / "scenarios.json"
    output_dir = root / "examples" / "traces"
    scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))
    if isinstance(scenarios, dict):
        scenarios = scenarios.get("scenarios", [])
    output_dir.mkdir(parents=True, exist_ok=True)
    for scenario in scenarios:
        name = scenario["name"]
        lines = [json.dumps(step, ensure_ascii=False) for step in scenario.get("steps", [])]
        text = "\n".join(lines) + ("\n" if lines else "")
        target = output_dir / f"{name}.jsonl"
        target.write_text(text, encoding="utf-8")
        print(f"wrote {target.relative_to(root)} ({len(lines)} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
