import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator

import ollama
import requests
from anthropic import Anthropic
from openai import OpenAI

from .config import Settings

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """A generation backend. Implementations own their own availability check and streaming call."""

    @abstractmethod
    def is_available(self) -> bool: ...

    @property
    @abstractmethod
    def model_name(self) -> str | None: ...

    @abstractmethod
    def generate_stream(self, system_prompt: str, prompt: str) -> Iterator[str]:
        """Yield the generated answer incrementally."""
        ...


class OllamaProvider(LLMProvider):
    """Local generation via a running Ollama server."""

    def __init__(
        self, host: str, preferred_model: str | None, timeout_seconds: int, temperature: float, num_predict: int
    ):
        self.host = host
        self.temperature = temperature
        self.num_predict = num_predict
        self._client: ollama.Client | None = None
        self._resolved_model: str | None = None

        try:
            response = requests.get(f"{host}/api/tags", timeout=timeout_seconds)
            if response.status_code == 200:
                models = [m["name"] for m in response.json().get("models", [])]
                if models:
                    self._resolved_model = preferred_model if preferred_model in models else models[0]
                    self._client = ollama.Client(host=host)
                else:
                    logger.warning("Ollama is running but no models are pulled")
            else:
                logger.warning("Ollama did not respond with HTTP 200")
        except requests.RequestException as e:
            logger.warning(f"Ollama not available: {e}")

    def is_available(self) -> bool:
        return self._client is not None

    @property
    def model_name(self) -> str | None:
        return self._resolved_model

    def generate_stream(self, system_prompt: str, prompt: str) -> Iterator[str]:
        stream = self._client.generate(
            model=self._resolved_model,
            prompt=prompt,
            system=system_prompt,
            stream=True,
            options={
                "temperature": self.temperature,
                "top_k": 40,
                "top_p": 0.9,
                "num_predict": self.num_predict,
            },
        )
        for chunk in stream:
            text = chunk.get("response", "")
            if text:
                yield text


class OpenAIProvider(LLMProvider):
    """Generation via the OpenAI Chat Completions API."""

    def __init__(self, api_key: str | None, model: str, temperature: float, max_tokens: int):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(api_key=api_key) if api_key else None

    def is_available(self) -> bool:
        return self._client is not None

    @property
    def model_name(self) -> str | None:
        return self.model if self._client else None

    def generate_stream(self, system_prompt: str, prompt: str) -> Iterator[str]:
        stream = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class AnthropicProvider(LLMProvider):
    """Generation via the Anthropic Messages API."""

    def __init__(self, api_key: str | None, model: str, temperature: float, max_tokens: int):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = Anthropic(api_key=api_key) if api_key else None

    def is_available(self) -> bool:
        return self._client is not None

    @property
    def model_name(self) -> str | None:
        return self.model if self._client else None

    def generate_stream(self, system_prompt: str, prompt: str) -> Iterator[str]:
        with self._client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            yield from stream.text_stream


def create_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "openai":
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_num_predict,
        )
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_num_predict,
        )
    return OllamaProvider(
        host=settings.ollama_host,
        preferred_model=settings.ollama_default_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        temperature=settings.llm_temperature,
        num_predict=settings.llm_num_predict,
    )
