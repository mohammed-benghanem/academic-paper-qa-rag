from unittest.mock import patch

import requests

from app.llm_providers import AnthropicProvider, OllamaProvider, OpenAIProvider


def test_openai_provider_unavailable_without_api_key():
    provider = OpenAIProvider(api_key=None, model="gpt-4o-mini", temperature=0.3, max_tokens=1024)
    assert provider.is_available() is False
    assert provider.model_name is None


def test_openai_provider_available_with_api_key():
    provider = OpenAIProvider(api_key="sk-fake", model="gpt-4o-mini", temperature=0.3, max_tokens=1024)
    assert provider.is_available() is True
    assert provider.model_name == "gpt-4o-mini"


def test_anthropic_provider_unavailable_without_api_key():
    provider = AnthropicProvider(api_key=None, model="claude-3-5-haiku-20241022", temperature=0.3, max_tokens=1024)
    assert provider.is_available() is False
    assert provider.model_name is None


def test_anthropic_provider_available_with_api_key():
    provider = AnthropicProvider(
        api_key="sk-ant-fake", model="claude-3-5-haiku-20241022", temperature=0.3, max_tokens=1024
    )
    assert provider.is_available() is True
    assert provider.model_name == "claude-3-5-haiku-20241022"


def _mock_response(status_code: int, json_data: dict | None = None):
    class _Resp:
        def __init__(self):
            self.status_code = status_code

        def json(self):
            return json_data or {}

    return _Resp()


def test_ollama_provider_available_when_models_are_pulled():
    with patch("app.llm_providers.requests.get", return_value=_mock_response(200, {"models": [{"name": "llama3"}]})):
        provider = OllamaProvider(
            host="http://localhost:11434", preferred_model=None, timeout_seconds=5, temperature=0.3, num_predict=1024
        )
    assert provider.is_available() is True
    assert provider.model_name == "llama3"


def test_ollama_provider_prefers_configured_model():
    models = {"models": [{"name": "llama3"}, {"name": "mistral"}]}
    with patch("app.llm_providers.requests.get", return_value=_mock_response(200, models)):
        provider = OllamaProvider(
            host="http://localhost:11434",
            preferred_model="mistral",
            timeout_seconds=5,
            temperature=0.3,
            num_predict=1024,
        )
    assert provider.model_name == "mistral"


def test_ollama_provider_unavailable_when_no_models_pulled():
    with patch("app.llm_providers.requests.get", return_value=_mock_response(200, {"models": []})):
        provider = OllamaProvider(
            host="http://localhost:11434", preferred_model=None, timeout_seconds=5, temperature=0.3, num_predict=1024
        )
    assert provider.is_available() is False


def test_ollama_provider_unavailable_when_unreachable():
    with patch("app.llm_providers.requests.get", side_effect=requests.RequestException("connection refused")):
        provider = OllamaProvider(
            host="http://localhost:11434", preferred_model=None, timeout_seconds=5, temperature=0.3, num_predict=1024
        )
    assert provider.is_available() is False
