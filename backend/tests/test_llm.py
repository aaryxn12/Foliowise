"""Where the Groq key comes from: .env locally, SSM Parameter Store on AWS."""

import sys
from types import SimpleNamespace

import pytest

from agent import llm


@pytest.fixture(autouse=True)
def fresh_cache():
    llm.load_groq_key_from_ssm.cache_clear()
    yield
    llm.load_groq_key_from_ssm.cache_clear()


def fake_boto3(value: str, calls: list) -> SimpleNamespace:
    """A stand-in for boto3 whose SSM client returns `value` and records each call."""

    class FakeSSM:
        def get_parameter(self, Name, WithDecryption):
            calls.append((Name, WithDecryption))
            return {"Parameter": {"Value": value}}

    return SimpleNamespace(client=lambda service: FakeSSM())


def test_local_key_is_used_and_ssm_is_not_called(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3("from-ssm", calls))
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    monkeypatch.setenv(llm.GROQ_KEY_PARAMETER, "/foliowise/groq-api-key")
    llm.load_groq_key_from_ssm()
    assert calls == []
    assert llm.os.environ["GROQ_API_KEY"] == "from-env"


def test_on_aws_the_key_comes_from_ssm_once_and_stripped(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3("gsk_secret\n", calls))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv(llm.GROQ_KEY_PARAMETER, "/foliowise/groq-api-key")
    llm.load_groq_key_from_ssm()
    llm.load_groq_key_from_ssm()  # cached: no second call
    assert calls == [("/foliowise/groq-api-key", True)]
    assert llm.os.environ["GROQ_API_KEY"] == "gsk_secret"
