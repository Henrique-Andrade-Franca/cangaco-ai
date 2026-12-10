
from ai.base import LLMProvider
from core.exceptions import ProviderError


class LLMService:
    """Serviço responsável por intermediar a geração de respostas."""

    def __init__(self, provider: LLMProvider) -> None:
        if not isinstance(provider, LLMProvider):
            raise TypeError(
                "O provedor deve implementar a interface LLMProvider."
            )

        self.provider = provider

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """Gera uma resposta utilizando o provedor configurado."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("O prompt não pode estar vazio.")

        if system_prompt is not None and not system_prompt.strip():
            raise ValueError("O system_prompt não pode estar vazio.")

        try:
            response = self.provider.generate(
                prompt=prompt,
                system_prompt=system_prompt,
            )
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                "Falha ao gerar resposta utilizando o provedor de IA."
            ) from exc

        if not isinstance(response, str) or not response.strip():
            raise ProviderError(
                "O provedor retornou uma resposta vazia ou inválida."
            )

        return response.strip()
