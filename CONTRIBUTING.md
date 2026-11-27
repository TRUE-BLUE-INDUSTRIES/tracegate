# Contributing to tracegate

Thanks for your interest in improving tracegate.

## Ground rules

- The runtime package (`src/`) must use **only the Python standard library**
  (Python 3.10+). This zero-dependency property is a core selling point.
  Do not add third-party imports to `src/`. `pytest` is allowed in `tests/` only.
- Every behavior change needs tests. Gates must be deterministic and must
  never raise on malformed-but-valid traces -- return a failing result instead.
- Keep examples honest: `examples/traces/*.jsonl` are generated from
  `examples/construction/scenarios.json`. Regenerate them with
  `python scripts/make_example_traces.py` and never edit them by hand.

## Development setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest tests -q
python -m tracegate demo
```

## Pull requests

1. Fork the repository and create a feature branch.
2. Make your change, with tests covering the new behavior.
3. Run the full test suite and the demo; both must pass.
4. Describe *why* the change is needed, not just what it does.

## Reporting bugs

Use the bug report template. Include the trace (redacted with
`python -m tracegate redact --trace your.jsonl`), the suite, the exact
command you ran, and the report output.
