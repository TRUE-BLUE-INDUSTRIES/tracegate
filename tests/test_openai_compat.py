"""Tests for the OpenAI-compatible adapter against a real local HTTP server.

No external network calls: every test runs against an in-process
``http.server`` bound to 127.0.0.1 on an ephemeral port. This verifies the
adapter's URL construction, request shape, response parsing, tool loop,
usage accounting, and error handling with real HTTP.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tracegate.adapters.openai_compat import AdapterError, OpenAICompatAgent, _chat_url
from tracegate.trace import Trace


class _Handler(BaseHTTPRequestHandler):
    """Serves scripted chat-completion responses; records each request."""

    responses: list[dict] = []
    requests: list[dict] = []
    status: int = 200

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        self.server.requests.append(  # type: ignore[attr-defined]
            {"path": self.path, "body": json.loads(body) if body else {},
             "auth": self.headers.get("Authorization")}
        )
        index = min(len(self.server.requests) - 1, len(self.server.responses) - 1)  # type: ignore[attr-defined]
        payload = self.server.responses[index]  # type: ignore[attr-defined]
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(self.server.status)  # type: ignore[attr-defined]
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args):  # silence stderr noise
        pass


@pytest.fixture()
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    httpd.responses = []  # type: ignore[attr-defined]
    httpd.requests = []  # type: ignore[attr-defined]
    httpd.status = 200  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def _assistant(content, *, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 11, "total_tokens": 53},
    }


def test_chat_url_normalises_endpoints():
    assert _chat_url("http://localhost:1234") == "http://localhost:1234/v1/chat/completions"
    assert _chat_url("http://localhost:1234/") == "http://localhost:1234/v1/chat/completions"
    assert _chat_url("http://localhost:1234/v1") == "http://localhost:1234/v1/chat/completions"
    assert _chat_url("http://localhost:1234/v1/chat/completions") == (
        "http://localhost:1234/v1/chat/completions"
    )


def test_constructor_rejects_empty_endpoint_or_model():
    with pytest.raises(AdapterError):
        OpenAICompatAgent("", "model")
    with pytest.raises(AdapterError):
        OpenAICompatAgent("http://localhost:1234", "")


def test_simple_chat_records_steps_and_usage(server):
    server.responses.append(_assistant("Submittals are due 14 days before work begins."))
    agent = OpenAICompatAgent(f"http://127.0.0.1:{server.server_port}", "local-model")

    trace = agent.run([{"role": "user", "content": "When are submittals due?"}])

    assert isinstance(trace, Trace)
    assert trace.agent == "openai_compat"
    assert trace.model == "local-model"
    assert [s.type for s in trace.steps] == ["user", "assistant"]
    assert trace.steps[0].content == "When are submittals due?"
    assert "14 days" in trace.steps[1].content
    assert trace.steps[1].prompt_tokens == 42
    assert trace.steps[1].completion_tokens == 11
    assert trace.total_tokens == 53
    assert trace.steps[1].latency_ms >= 0
    sent = server.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["body"]["model"] == "local-model"
    assert sent["body"]["messages"][0]["content"] == "When are submittals due?"


def test_system_prompt_is_sent_first_and_not_recorded(server):
    server.responses.append(_assistant("OK"))
    agent = OpenAICompatAgent(
        f"http://127.0.0.1:{server.server_port}", "m", system_prompt="You are a spec assistant."
    )
    trace = agent.run([{"role": "user", "content": "Hi"}])
    sent = server.requests[0]["body"]["messages"]
    assert sent[0] == {"role": "system", "content": "You are a spec assistant."}
    assert sent[1]["role"] == "user"
    assert all(s.content != "You are a spec assistant." for s in trace.steps)


def test_api_key_is_sent_as_bearer_but_never_in_trace(server):
    server.responses.append(_assistant("OK"))
    agent = OpenAICompatAgent(
        f"http://127.0.0.1:{server.server_port}", "m", api_key="sk-secret-value"
    )
    trace = agent.run([{"role": "user", "content": "Hi"}])
    assert server.requests[0]["auth"] == "Bearer sk-secret-value"
    assert "sk-secret-value" not in trace.to_jsonl()


def test_tool_loop_dispatches_and_records_results(server):
    server.responses.append(
        _assistant(
            "",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "search_specs",
                        "arguments": json.dumps({"query": "submittal deadline"}),
                    },
                }
            ],
        )
    )
    server.responses.append(_assistant("Submittals are due 14 days before work begins."))
    agent = OpenAICompatAgent(f"http://127.0.0.1:{server.server_port}", "m")
    seen = []

    def dispatch(name, arguments):
        seen.append((name, arguments))
        return "spec-01: 14 days"

    trace = agent.run(
        [{"role": "user", "content": "When are submittals due?"}],
        tools=[{"type": "function", "function": {"name": "search_specs"}}],
        tool_dispatch=dispatch,
    )

    assert seen == [("search_specs", {"query": "submittal deadline"})]
    types = [s.type for s in trace.steps]
    assert types == ["user", "assistant", "tool_call", "tool_result", "assistant"]
    assert trace.tool_calls[0].name == "search_specs"
    assert trace.steps[3].content == "spec-01: 14 days"
    assert len(server.requests) == 2
    second_messages = server.requests[1]["body"]["messages"]
    assert any(m.get("role") == "tool" and m.get("content") == "spec-01: 14 days"
               for m in second_messages)


def test_tool_call_without_dispatcher_stops_after_one_turn(server):
    server.responses.append(
        _assistant("", tool_calls=[{"id": "c1", "type": "function",
                                    "function": {"name": "search_specs", "arguments": "{}"}}])
    )
    agent = OpenAICompatAgent(f"http://127.0.0.1:{server.server_port}", "m")
    trace = agent.run([{"role": "user", "content": "Hi"}])
    assert len(server.requests) == 1
    assert [s.type for s in trace.steps] == ["user", "assistant", "tool_call"]


def test_string_tool_arguments_that_are_not_json_are_preserved(server):
    server.responses.append(
        _assistant("", tool_calls=[{"id": "c1", "type": "function",
                                    "function": {"name": "weird", "arguments": "not json"}}])
    )
    agent = OpenAICompatAgent(f"http://127.0.0.1:{server.server_port}", "m")
    trace = agent.run([{"role": "user", "content": "Hi"}])
    assert trace.tool_calls[0].arguments == {"raw": "not json"}


def test_max_turns_caps_the_loop(server):
    for _ in range(6):
        server.responses.append(
            _assistant("", tool_calls=[{"id": "c1", "type": "function",
                                        "function": {"name": "loop", "arguments": "{}"}}])
        )
    agent = OpenAICompatAgent(f"http://127.0.0.1:{server.server_port}", "m")
    agent.run([{"role": "user", "content": "Hi"}], max_turns=3,
              tool_dispatch=lambda name, args: "again")
    assert len(server.requests) == 3


def test_http_error_raises_adapter_error(server):
    server.status = 500
    server.responses.append({"error": "boom"})
    agent = OpenAICompatAgent(f"http://127.0.0.1:{server.server_port}", "m")
    with pytest.raises(AdapterError) as exc:
        agent.run([{"role": "user", "content": "Hi"}])
    assert "HTTP 500" in str(exc.value)


def test_invalid_json_raises_adapter_error(server):
    class _Bad(_Handler):
        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"this is not json")

    httpd = HTTPServer(("127.0.0.1", 0), _Bad)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        agent = OpenAICompatAgent(f"http://127.0.0.1:{httpd.server_port}", "m")
        with pytest.raises(AdapterError) as exc:
            agent.run([{"role": "user", "content": "Hi"}])
        assert "invalid JSON" in str(exc.value)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_unreachable_endpoint_raises_adapter_error():
    # Port 1 is reserved and nothing listens there; connection refused fast.
    agent = OpenAICompatAgent("http://127.0.0.1:1", "m", timeout=2.0)
    with pytest.raises(AdapterError) as exc:
        agent.run([{"role": "user", "content": "Hi"}])
    assert "cannot reach" in str(exc.value) or "connection error" in str(exc.value)


def test_missing_choices_raises_adapter_error(server):
    server.responses.append({"id": "x"})
    agent = OpenAICompatAgent(f"http://127.0.0.1:{server.server_port}", "m")
    with pytest.raises(AdapterError) as exc:
        agent.run([{"role": "user", "content": "Hi"}])
    assert "no 'choices'" in str(exc.value)
