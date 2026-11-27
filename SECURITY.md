# Security Policy

## Supported versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

## Reporting a vulnerability

Please report security issues privately to the maintainers of True Blue
Industries rather than opening a public issue. Include a minimal
reproduction, the affected version, and the impact you observed.

Do not include real secrets in a report. Redact any trace first:

```bash
python -m tracegate redact --trace your-trace.jsonl --output redacted.jsonl
```

## Scope notes

tracegate evaluates traces that other software produces. It is a
governance and evaluation tool, not a security boundary:

- It does not sandbox agent code or tool execution.
- Deterministic gates check recorded behavior; they cannot prove a trace
  is complete or untampered. Trace integrity depends on the producer.
- Redaction is best-effort pattern matching. Review redacted output before
  sharing it, especially for free-form text.
