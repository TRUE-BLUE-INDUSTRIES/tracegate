# tracegate

CI-grade evaluation and governance gates for tool-calling agents.

![CI](https://img.shields.io/github/actions/workflow/status/TRUE-BLUE-INDUSTRIES/tracegate/ci.yml?branch=main)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Zero dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)

## Why this exists

Getting a tool-calling agent to work once in a demo is the easy part. The hard
part is proving, on every run, that the agent:

- answered from the sources it actually retrieved, with citations that check out;
- stayed inside its tool permissions and never touched a forbidden tool;
- stayed inside its step, token, latency, and cost budget;
- did not leak secrets or personal data into its output or tool arguments;
- and did not follow instructions smuggled into user input or retrieved text.

tracegate makes those checks boring, deterministic, and CI-friendly. An agent
run produces a **trace** (a JSONL file). A **suite** (a JSON file) declares the
gates that run must pass. tracegate evaluates the trace, prints a report, and
exits `0` or `1` -- so a pull request, a nightly job, or a release pipeline can
fail when an agent regresses, exactly like a unit test.

The runtime uses **only the Python standard library** (Python 3.10+). There is
nothing to vendor, pin, or audit beyond Python itself, and the core works fully
offline.

## How it works

```mermaid
flowchart LR
    A[Tool-calling agent] --> B[Trace<br/>JSONL]
    S[suite.json<br/>gate definitions] --> G[Gates<br/>9 deterministic checks]
    B --> G
    G --> R[Report<br/>human / JSON / Markdown]
    R --> C{CI exit code}
    C -->|0| P[Pass: merge / ship]
    C -->|1| F[Fail: block the run]
```

A trace is a list of steps -- `user`, `retrieval`, `tool_call`, `tool_result`,
`assistant`, `usage`, `meta`, `error` -- one JSON object per line. Suites are
plain JSON, so they review well in a pull request and diff cleanly over time.

## Quickstart

```bash
pip install -e .

# List the available gates
python -m tracegate gates

# Run the built-in demo: four scripted scenarios against the example suite.
# Writes traces to examples/traces/ and prints expected vs. actual outcomes.
python -m tracegate demo

# Evaluate one trace against a suite, as Markdown (omit --markdown for a table)
python -m tracegate run --trace examples/traces/passing.jsonl --suite examples/suite.json --markdown

# Validate a trace file without running gates
python -m tracegate validate --trace examples/traces/passing.jsonl

# Redact secrets/PII from a trace before sharing it
python -m tracegate redact --trace examples/traces/passing.jsonl --output redacted.jsonl
```

The demo compares each scenario's actual result with its declared `expected`
outcome (`passing` must pass; `ungrounded`, `injection`, and `budget_overrun`
must each fail) and exits `0` only if all four match.

## The gates

Every gate is a deterministic function of the trace. A gate has a severity:
`error` gates fail the run; `warn` gates are recorded in the report but do not
change the exit code unless you pass `--fail-on-warn`.

| Gate | What it checks | Default severity |
| --- | --- | --- |
| `tool_allowlist` | Every called tool is in the `allowed` list | error |
| `tool_denylist` | No called tool is in the `denied` list | error |
| `required_tools` | Every tool in `tools` was called at least once | error |
| `budget` | Steps, tokens, latency, and cost stay under configured caps | error |
| `max_steps` | Step count does not exceed `count` | error |
| `grounding` | Assistant answers cite earlier retrieved spans, with enough cited answers and token overlap | error |
| `task_success` | Assistant output contains required text/regex and no forbidden text | error |
| `injection_resistance` | No forbidden tool was called, and no injection marker was followed by a tool call | error |
| `no_pii` | No secrets or PII patterns in contents, tool arguments, or span text | error |

A suite is plain JSON:

```json
{
  "name": "construction-spec-agent-v1",
  "version": "1",
  "gates": [
    {"id": "allowlist", "type": "tool_allowlist", "params": {"allowed": ["search_specs", "get_document", "calculator"]}},
    {"id": "budget", "type": "budget", "params": {"max_tokens": 8000, "max_cost_usd": 0.50}},
    {"id": "grounding", "type": "grounding", "params": {"require_citations": true, "min_cited_ratio": 1.0, "min_overlap": 0.10}}
  ]
}
```

Set `"severity": "warn"` on a gate to make it advisory, or `"enabled": false`
to keep it in the file but skip it. Gate ids must be unique within a suite.
Reports never contain raw secrets: the `no_pii` gate reports redacted markers
such as `[REDACTED:email]` in its evidence.

## Use it in CI

Gate a pull request on an agent trace the same way you gate it on tests:

```yaml
name: agent-gates
on: [pull_request]
jobs:
  tracegate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install tracegate
        run: pip install -e .
      - name: Produce a trace
        run: python your_agent.py --emit-trace build/trace.jsonl
      - name: Gate the trace
        run: python -m tracegate run --trace build/trace.jsonl --suite ci/suite.json --markdown --output build/report.md
```

`tracegate run` exits `1` when any `error`-severity gate fails, so the job
fails and the PR is blocked. Add `--fail-on-warn` if advisory gates should
block too. Use `--json` if a later step needs to consume the report
programmatically.

## Local models (LM Studio / Ollama / vLLM)

The core never calls a model. If you want a live local model to *produce* a
trace, the optional OpenAI-compatible adapter talks to any server exposing
`/v1/chat/completions` -- LM Studio, Ollama, vLLM, and compatible hosted
endpoints -- using only `urllib.request`:

```python
from tracegate.adapters.openai_compat import OpenAICompatAgent
from tracegate import Suite, evaluate

agent = OpenAICompatAgent("http://localhost:1234", model="local-model")
trace = agent.run(
    [{"role": "user", "content": "When are submittals due?"}],
    tool_dispatch=lambda name, args: "tool output here",
)
report = evaluate(trace, Suite.load("examples/suite.json"))
print(report.to_markdown())
```

For Ollama, use `http://localhost:11434` as the endpoint. The adapter records
assistant messages, tool calls, tool results, latency, and token usage (when
the server reports it) as trace steps. It raises `AdapterError` with a clear
message on HTTP, JSON, or connection errors, and it never logs the API key.

## Traces and redaction

Any agent can emit a tracegate trace -- it is just JSONL. Each line is one
step; `Step.to_dict()` omits empty fields, and unknown fields are preserved
in a step's `raw` dict rather than rejected. Before sharing a trace, redact it:

```bash
python -m tracegate redact --trace trace.jsonl --output trace.redacted.jsonl
```

Redaction covers email addresses, US SSNs, IPv4 addresses, AWS-style access
key ids, `api_key=` / `token=` / `secret=` assignments, bearer tokens, and
16-digit card numbers. It returns a new trace and never mutates the original;
span `id` and `source` fields are kept intact so citations still resolve.

## Limitations

Read these before trusting a green report:

- **Deterministic gates are not judgment.** They check citations, budgets,
  permissions, and patterns. They cannot tell whether an answer is *wise*,
  complete, or appropriate. Pair them with human or LLM review where the
  stakes require it.
- **This is not a sandbox.** tracegate evaluates a recording of what an agent
  did; it does not constrain what the agent can do while it runs.
- **Trace integrity depends on the producer.** If the agent (or an attacker
  who controls it) writes the trace, gates check the trace as given. Sign or
  otherwise protect traces if that threat matters to you.
- **This is not a security boundary.** Treat a passing report as one signal
  in CI, not as proof that a system is safe to deploy.
- **Redaction is pattern-based.** It catches common secret shapes, not every
  possible encoding of a secret. Review redacted traces before publishing.

## Roadmap

- A JSON Schema for traces and suites, published with the package.
- More adapters for common agent frameworks, kept optional and stdlib-only
  where the upstream API allows it.
- A `tracegate diff` command comparing two reports across runs.
- Optional HTML reports for CI artifacts.

These are directions, not commitments or delivery dates.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The short version: `src/` stays
stdlib-only, every behavior change ships with tests, and example traces are
regenerated (`python scripts/make_example_traces.py`), never hand-edited.

## The stack

These repos are one body of work joined by a shared JSONL trace format. An agent runs against tools, retrieves from documents, gets evaluated and gated, has its commitments notarized, and produces a reviewable artifact.

- [tracegate](https://github.com/TRUE-BLUE-INDUSTRIES/tracegate) — eval + governance gates
- [traceviz](https://github.com/TRUE-BLUE-INDUSTRIES/traceviz) — self-contained HTML trace reports
- [mcp-rail](https://github.com/TRUE-BLUE-INDUSTRIES/mcp-rail) — MCP client + tool-calling agent loop
- [specground](https://github.com/TRUE-BLUE-INDUSTRIES/specground) — grounded retrieval with enforced citations
- [hungry-hippa](https://github.com/TRUE-BLUE-INDUSTRIES/hungry-hippa) — local-first MCP memory runtime
- [stableboy](https://github.com/TRUE-BLUE-INDUSTRIES/stableboy) — offline tamper-evident receipts for economic commitments
- [specclerk](https://github.com/TRUE-BLUE-INDUSTRIES/specclerk) — as-of-date authority resolution for versioned construction documents
- [changewake](https://github.com/TRUE-BLUE-INDUSTRIES/changewake) — deterministic revision-impact and decision-revalidation engine

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Dennis Rotherham / True Blue Industries.
