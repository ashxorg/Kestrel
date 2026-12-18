"""Optional LLM hook: disabled by default, strict validation, graceful fallback (no network)."""

import io
import json

import pytest

from src import llm
from src.query_engine import parse_prompt

ENV = {"LLM_API_KEY": "test-key", "LLM_API_BASE": "https://llm.example.test/v1", "LLM_MODEL": "test-model"}


@pytest.fixture
def configured(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in (*ENV, "LLM_TIMEOUT_S"):
        monkeypatch.delenv(k, raising=False)


def _reply(content: str):
    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    return lambda req, timeout=None: Resp(body)


def test_disabled_without_full_configuration(monkeypatch):
    assert not llm.llm_enabled()
    monkeypatch.setenv("LLM_API_KEY", "only-a-key")
    assert not llm.llm_enabled()
    out = llm.interpret("show critical structuring above $9k")
    assert out.source == "rules"
    assert out.spec.to_dict() == parse_prompt("show critical structuring above $9k").to_dict()


def test_valid_llm_spec_is_used(configured, monkeypatch):
    seen = {}

    def fake(req, timeout=None):
        seen["url"], seen["body"] = req.full_url, json.loads(req.data)
        return _reply('```json\n{"tiers": ["critical"], "rules": ["structuring"], '
                      '"conditions": [["amount", ">", 9000]]}\n```')(req)
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    out = llm.interpret("anything")
    assert out.source == "llm"
    assert out.spec.tiers == ["Critical"] and out.spec.rules == ["structuring"]
    assert out.spec.conditions == [("amount", ">", 9000.0)]
    assert seen["url"] == "https://llm.example.test/v1/chat/completions"
    assert seen["body"]["model"] == "test-model" and seen["body"]["temperature"] == 0


@pytest.mark.parametrize("content", [
    "not json at all",
    '{"sql": "DROP TABLE scored"}',                       # off-schema field
    '{"conditions": [["amount; DROP", ">", 1]]}',          # invalid field name
    '{"intent": "delete"}',
])
def test_bad_llm_output_falls_back_to_parser(configured, monkeypatch, content):
    monkeypatch.setattr(llm.urllib.request, "urlopen", _reply(content))
    out = llm.interpret("top 10 accounts by velocity spikes")
    assert out.source == "rules" and out.spec.intent == "top_accounts"


def test_network_error_falls_back(configured, monkeypatch):
    def boom(req, timeout=None):
        raise llm.urllib.error.URLError("unreachable")
    monkeypatch.setattr(llm.urllib.request, "urlopen", boom)
    assert llm.interpret("compare rules vs ML recall").spec.intent == "compare"


def test_plain_http_endpoint_rejected(configured, monkeypatch):
    monkeypatch.setenv("LLM_API_BASE", "http://evil.example/v1")
    monkeypatch.setattr(llm.urllib.request, "urlopen", _reply('{"tiers": ["High"]}'))
    assert llm.interpret("show high").source == "rules"


def test_use_llm_false_never_calls_endpoint(configured, monkeypatch):
    def fail(*a, **k):
        raise AssertionError("endpoint must not be called")
    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)
    assert llm.interpret("show high", use_llm=False).source == "rules"
