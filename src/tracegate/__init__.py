"""tracegate: CI-grade evaluation and governance gates for tool-calling agents."""

from .gates import GateResult
from .policy import GATE_TYPES, Gate, Suite
from .runner import Report, evaluate
from .trace import Step, Trace

__version__ = "0.1.0"

__all__ = [
    "Trace",
    "Step",
    "Suite",
    "Gate",
    "Report",
    "GateResult",
    "evaluate",
    "GATE_TYPES",
    "__version__",
]
