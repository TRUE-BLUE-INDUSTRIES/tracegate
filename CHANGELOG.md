# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-27

### Added

- Trace data model (`Trace`, `Step`) with JSONL load/save and validation.
- Nine deterministic gates: `tool_allowlist`, `tool_denylist`, `budget`,
  `grounding`, `task_success`, `injection_resistance`, `no_pii`,
  `required_tools`, and `max_steps`.
- Suite/policy definitions (`Suite`, `Gate`) with validation.
- Runner producing JSON, Markdown, and human-readable reports with CI exit codes.
- Secret/PII redaction for text and whole traces.
- CLI with `run`, `validate`, `demo`, `redact`, and `gates` subcommands.
- `ScriptedAgent` for deterministic offline demos and tests.
- OpenAI-compatible adapter (`OpenAICompatAgent`) for LM Studio, Ollama,
  vLLM, and other compatible servers, using only `urllib.request`.
- Construction-spec example suite, scenarios, specs, and traces.
