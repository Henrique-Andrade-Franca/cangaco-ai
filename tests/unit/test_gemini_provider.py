
from unittest.mock import MagicMock

import pytest

from ai.providers.gemini_provider import GeminiProvider
from core.exceptions import ConfigurationError, ProviderError


@pytest.fixture
def mock_client():
    return MagicMock()


@pytest.fixture
def provider(mock_client):
    return GeminiProvider(
        api_key="test-api-key",
        client=mock_client,
    )


def test_initialization_with_injected_client(mock_client):
    provider = GeminiProvider(
        api_key=None,
        client=mock_client,
    )

    assert provider.client is mock_client
    assert provider.model == "gemini-3.8-flash"


def test_initialization_without_api_key(monkeypatch):
    monkeypatch.setattr(
        "ai.providers.gemini_provider.settings.gemini_api_key",
        None,
    )

    with pytest.raises(ConfigurationError):
        GeminiProvider(api_key=None)


def test_initialization_with_empty_model():
    with pytest.raises(ConfigurationError):
        GeminiProvider(
            api_key="test-api-key",
            model=" ",
        )


def test_generate_success(provider, mock_client):
    mock_client.interactions.create.return_value.output_text = (
        "Resposta gerada pelo Gemini."
    )

    response = provider.generate("Pergunta de teste.")

    assert response == "Resposta gerada pelo Gemini."

    mock_client.interactions.create.assert_called_once_with(
        model="gemini-3.8-flash",
        input="Pergunta de teste.",
        timeout=120.0,
    )


def test_generate_with_system_prompt(provider, mock_client):
    mock_client.interactions.create.return_value.output_text = (
        "Resposta técnica."
    )

    response = provider.generate(
        prompt="Explique o funcionamento de um resistor.",
        system_prompt="Responda de maneira didática.",
    )

    assert response == "Resposta técnica."

    mock_client.interactions.create.assert_called_once_with(
        model="gemini-3.8-flash",
        input="Explique o funcionamento de um resistor.",
        system_instruction="Responda de maneira didática.",
        timeout=120.0,
    )


def test_generate_with_empty_prompt(provider):
    with pytest.raises(ValueError):
        provider.generate(" ")


def test_generate_with_empty_system_prompt(provider):
    with pytest.raises(ValueError):
        provider.generate(
            prompt="Pergunta de teste.",
            system_prompt=" ",
        )


def test_generate_empty_response(provider, mock_client):
    mock_client.interactions.create.return_value.output_text = None

    assert provider.generate("Pergunta de teste.") == ""


def test_generate_provider_error(provider, mock_client):
    mock_client.interactions.create.side_effect = RuntimeError(
        "Erro simulado."
    )

    with pytest.raises(ProviderError):
        provider.generate("Pergunta de teste.")
