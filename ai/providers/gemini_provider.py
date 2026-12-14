
from google import genai

from ai.base import LLMProvider
from config.settings import settings
from core.exceptions import ConfigurationError, ProviderError
from google.genai import types

REQUEST_TIMEOUT_SECONDS = 120.0

class GeminiProvider(LLMProvider):
    """Implementação de LLMProvider utilizando a API Gemini."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: genai.Client | None = None,
    ) -> None:
        selected_model = model or settings.gemini_model

        if not isinstance(selected_model, str) or not selected_model.strip():
            raise ConfigurationError(
                "O modelo Gemini não pode estar vazio."
            )

        selected_api_key = api_key

        if selected_api_key is None and settings.gemini_api_key is not None:
            selected_api_key = (
                settings.gemini_api_key.get_secret_value()
            )

        if client is None and (
            not isinstance(selected_api_key, str)
            or not selected_api_key.strip()
        ):
            raise ConfigurationError(
                "Uma chave de API Gemini válida é necessária."
            )

        self.model = selected_model

        try:
            self.client = (
                client
                if client is not None
                else genai.Client(
                    api_key=selected_api_key,
                    http_options=types.HttpOptions(
                        timeout=120_000,
                        retry_options=types.HttpRetryOptions(
                            attempts=3,
                            initial_delay=1.0,
                            max_delay=8.0,
                            exp_base=2.0,
                            jitter=1.0,
                            http_status_codes=[
                                408,
                                500,
                                502,
                                503,
                                504,
                                529,
                            ],
                        ),
                    ),
                )
            )
        except Exception as exc:
            raise ConfigurationError(
                "Não foi possível inicializar o cliente Gemini."
            ) from exc

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """Gera uma resposta utilizando a API Gemini."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("O prompt não pode estar vazio.")

        parameters = {
            "model": self.model,
            "input": prompt,
        }

        if system_prompt is not None:
            if (
                    not isinstance(system_prompt, str)
                    or not system_prompt.strip()
            ):
                raise ValueError("O system_prompt não pode estar vazio.")

            parameters["system_instruction"] = system_prompt

        try:
            response = self.client.interactions.create(
                **parameters,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            return response.output_text or ""

        except Exception as exc:
            cause = exc.__cause__ or exc
            response = getattr(cause, "response", None)

            status_code = (
                    getattr(cause, "code", None)
                    or getattr(response, "status_code", None)
            )

            api_message = getattr(cause, "message", None)
            message = "Falha na comunicação com a API Gemini."

            if status_code is not None:
                message += f" Código HTTP: {status_code}."

            if api_message:
                message += f" Detalhes: {api_message}"

            raise ProviderError(message) from exc
