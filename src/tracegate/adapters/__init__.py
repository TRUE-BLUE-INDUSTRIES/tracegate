"""Adapters that produce traces from live agent runtimes."""

from .openai_compat import AdapterError, OpenAICompatAgent

__all__ = ["AdapterError", "OpenAICompatAgent"]
