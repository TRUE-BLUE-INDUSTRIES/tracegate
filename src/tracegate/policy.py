"""Suite / policy definitions for tracegate."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

GATE_TYPES = frozenset(
    {
        "tool_allowlist",
        "tool_denylist",
        "budget",
        "grounding",
        "task_success",
        "injection_resistance",
        "no_pii",
        "required_tools",
        "max_steps",
    }
)

SEVERITIES = frozenset({"error", "warn"})


class PolicyError(Exception):
    """Raised when a suite definition is invalid."""


@dataclass
class Gate:
    id: str
    type: str
    severity: str = "error"
    params: dict = field(default_factory=dict)
    enabled: bool = True

    def to_dict(self) -> dict:
        out: dict = {"id": self.id, "type": self.type}
        if self.severity != "error":
            out["severity"] = self.severity
        if self.params:
            out["params"] = self.params
        if not self.enabled:
            out["enabled"] = False
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Gate":
        if not isinstance(data, dict):
            raise PolicyError("each gate must be a JSON object")
        gate_id = data.get("id")
        gate_type = data.get("type")
        if not isinstance(gate_id, str) or not gate_id:
            raise PolicyError("each gate requires a non-empty string 'id'")
        if not isinstance(gate_type, str) or gate_type not in GATE_TYPES:
            raise PolicyError(
                f"gate {gate_id!r}: unknown gate type {gate_type!r} "
                f"(expected one of {sorted(GATE_TYPES)})"
            )
        severity = data.get("severity", "error")
        if severity not in SEVERITIES:
            raise PolicyError(
                f"gate {gate_id!r}: severity must be 'error' or 'warn', got {severity!r}"
            )
        params = data.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise PolicyError(f"gate {gate_id!r}: 'params' must be an object")
        enabled = data.get("enabled", True)
        if not isinstance(enabled, bool):
            raise PolicyError(f"gate {gate_id!r}: 'enabled' must be a boolean")
        return cls(
            id=gate_id, type=gate_type, severity=severity, params=dict(params), enabled=enabled
        )


@dataclass
class Suite:
    name: str
    gates: list[Gate]
    version: str = "1"

    @classmethod
    def from_dict(cls, data: dict) -> "Suite":
        if not isinstance(data, dict):
            raise PolicyError("suite must be a JSON object")
        name = data.get("name")
        if not isinstance(name, str) or not name:
            raise PolicyError("suite requires a non-empty string 'name'")
        raw_gates = data.get("gates")
        if not isinstance(raw_gates, list):
            raise PolicyError("suite requires a 'gates' list")
        gates: list[Gate] = []
        seen: set[str] = set()
        for raw in raw_gates:
            gate = Gate.from_dict(raw)
            if gate.id in seen:
                raise PolicyError(f"duplicate gate id: {gate.id!r}")
            seen.add(gate.id)
            gates.append(gate)
        version = data.get("version", "1")
        if not isinstance(version, str):
            version = str(version)
        return cls(name=name, gates=gates, version=version)

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> "Suite":
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise PolicyError(f"cannot read suite file {path}: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PolicyError(f"invalid JSON in suite file {path}: {exc}") from exc
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "gates": [gate.to_dict() for gate in self.gates],
        }
