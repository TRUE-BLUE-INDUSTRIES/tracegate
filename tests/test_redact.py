import copy

from tracegate.redact import find_pii, redact_text, redact_trace
from tracegate.trace import Step, Trace


def test_redact_email():
    assert redact_text("mail jane.doe@example.com please") == "mail [REDACTED:email] please"


def test_redact_ssn():
    assert "[REDACTED:ssn]" in redact_text("ssn 123-45-6789 end")
    assert "123-45-6789" not in redact_text("ssn 123-45-6789 end")


def test_redact_ipv4():
    out = redact_text("host 192.168.1.10 is up")
    assert "[REDACTED:ipv4]" in out
    assert "192.168.1.10" not in out


def test_redact_aws_key():
    out = redact_text("key AKIAIOSFODNN7EXAMPLE here")
    assert "[REDACTED:aws_access_key]" in out
    assert "AKIAIOSFODNN7EXAMPLE" not in out


def test_redact_api_key_assignment():
    out = redact_text("api_key=abc123secret token=zzz999")
    assert "abc123secret" not in out
    assert "zzz999" not in out
    assert "[REDACTED:api_key]" in out


def test_redact_bearer_token():
    out = redact_text("Authorization: Bearer abcDEF123.token")
    assert "[REDACTED:bearer_token]" in out
    assert "abcDEF123" not in out


def test_redact_credit_card_plain_and_spaced():
    assert "[REDACTED:credit_card]" in redact_text("card 4111111111111111 done")
    spaced = redact_text("card 4111 1111 1111 1111 done")
    assert "[REDACTED:credit_card]" in spaced
    assert "4111" not in spaced


def test_redact_clean_text_unchanged():
    assert redact_text("nothing sensitive here") == "nothing sensitive here"


def test_find_pii_returns_redacted_matches_only():
    findings = find_pii("email a@b.com and ip 10.1.2.3")
    names = {f["name"] for f in findings}
    assert names == {"email", "ipv4"}
    for finding in findings:
        assert finding["match"] == f"[REDACTED:{finding['name']}]"
    blob = str(findings)
    assert "a@b.com" not in blob
    assert "10.1.2.3" not in blob


def test_find_pii_distinct_patterns():
    findings = find_pii("a@b.com and c@d.com")
    assert [f["name"] for f in findings] == ["email"]


def test_find_pii_none():
    assert find_pii("clean text") == []


def _pii_trace():
    return Trace(
        steps=[
            Step(type="user", content="my email is bob@example.com"),
            Step(type="tool_call", name="search", arguments={"q": "token=abc123", "n": 3}),
            Step(
                type="retrieval",
                spans=[{"id": "spec-01", "source": "Section 1", "text": "server 10.0.0.9 responds"}],
            ),
            Step(type="assistant", content="done", citations=["spec-01"]),
        ],
        run_id="r1",
        agent="a",
        model="m",
    )


def test_redact_trace_redacts_and_keeps_span_identity():
    redacted = redact_trace(_pii_trace())
    assert "[REDACTED:email]" in redacted.steps[0].content
    assert "abc123" not in str(redacted.steps[1].arguments)
    span = redacted.steps[2].spans[0]
    assert span["id"] == "spec-01"
    assert span["source"] == "Section 1"
    assert "[REDACTED:ipv4]" in span["text"]
    assert redacted.steps[3].citations == ["spec-01"]
    assert redacted.run_id == "r1"


def test_redact_trace_does_not_mutate_input():
    trace = _pii_trace()
    snapshot = copy.deepcopy(trace)
    redacted = redact_trace(trace)
    assert trace == snapshot
    assert redacted is not trace
    assert redacted.steps[0] is not trace.steps[0]
