"""OpenAI-compatible chat adapter for tracegate.

This adapter targets LM Studio, Ollama, vLLM, and any other server that
exposes the OpenAI ``/v1/chat/completions`` API. It uses only
``urllib.request`` from the Python standard library.

tracegate's core -- traces, gates, suites, reports, redaction, and the
CLI -- works fully offline without this adapter. The adapter exists only
so a live local (or remote) model server can produce a real trace that
the deterministic gates can then evaluate.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Callable, Optional

from ..trace import Step, Trace


class AdapterError(Exception):
    """Raised when the OpenAI-compatible endpoint cannot be used."""


def _chat_url(endpoint: str) -> str:
    base = endpoint.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


class OpenAICompatAgent:
    """Minimal tool-calling client for OpenAI-compatible servers."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api_key: str = "",
        timeout: float = 30.0,
        system_prompt: str = "",
    ):
        if not endpoint:
            raise AdapterError("endpoint must not be empty")
        if not model:
            raise AdapterError("model must not be empty")
        self.endpoint = endpoint
        self.model = model
        self._api_key = api_key
        self.timeout = timeout
        self.system_prompt = system_prompt
        self.chat_url = _chat_url(endpoint)

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(self.chat_url, data=body, method="POST")
        request.add_header("Content-Type", "application/json")
        if self._api_key:
            # The key is sent as a header only; it is never logged or
            # included in any error message or trace.
            request.add_header("Authorization", f"Bearer {self._api_key}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                detail = ""
            raise AdapterError(
                f"HTTP {exc.code} from {self.chat_url}: {exc.reason} {detail}".strip()
            ) from exc
        except urllib.error.URLError as exc:
            raise AdapterError(f"cannot reach {self.chat_url}: {exc.reason}") from exc
        except OSError as exc:
            raise AdapterError(f"connection error talking to {self.chat_url}: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AdapterError(f"invalid JSON from {self.chat_url}: {exc}") from exc
        if not isinstance(data, dict):
            raise AdapterError(f"unexpected response from {self.chat_url}: not a JSON object")
        return data

    def run(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_turns: int = 8,
        tool_dispatch: Optional[Callable[[str, dict], str]] = None,
    ) -> Trace:
        """Run a chat conversation and return the recorded Trace.

        ``tool_dispatch(name, arguments) -> str`` is called for each tool
        call the model makes; its return value is recorded as a
        ``tool_result`` step and sent back to the model. Without a
        dispatcher, tool calls are recorded and the run stops there.
        """
        conversation: list[dict] = []
        if self.system_prompt:
            conversation.append({"role": "system", "content": self.system_prompt})
        conversation.extend(dict(m) for m in messages)

        steps: list[Step] = []
        for message in messages:
            role = message.get("role", "")
            content = message.get("content", "")
            if role == "user" and isinstance(content, str) and content:
                steps.append(Step(type="user", content=content))

        for _turn in range(max_turns):
            payload: dict = {"model": self.model, "messages": conversation}
            if tools:
                payload["tools"] = tools
            started = time.perf_counter()
            data = self._post(payload)
            latency_ms = int((time.perf_counter() - started) * 1000)

            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise AdapterError(f"response from {self.chat_url} has no 'choices'")
            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            if not isinstance(message, dict):
                raise AdapterError(f"response from {self.chat_url} has no assistant message")

            content = message.get("content") or ""
            if not isinstance(content, str):
                content = str(content)
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)

            steps.append(
                Step(
                    type="assistant",
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                )
            )

            raw_tool_calls = message.get("tool_calls") or []
            if not raw_tool_calls:
                break

            assistant_record: dict = {
                "role": "assistant",
                "content": content,
                "tool_calls": raw_tool_calls,
            }
            conversation.append(assistant_record)

            dispatched = False
            for call in raw_tool_calls:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                name = function.get("name", "") if isinstance(function, dict) else ""
                raw_args = function.get("arguments", {}) if isinstance(function, dict) else {}
                arguments: dict
                if isinstance(raw_args, dict):
                    arguments = raw_args
                elif isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        arguments = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        arguments = {"raw": raw_args}
                else:
                    arguments = {"value": raw_args}
                steps.append(Step(type="tool_call", name=str(name), arguments=arguments))
                if tool_dispatch is not None:
                    dispatched = True
                    result = tool_dispatch(str(name), arguments)
                    result_text = result if isinstance(result, str) else str(result)
                    steps.append(Step(type="tool_result", name=str(name), content=result_text))
                    conversation.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", ""),
                            "content": result_text,
                        }
                    )
            if not dispatched:
                break

        return Trace(steps=steps, agent="openai_compat", model=self.model)
