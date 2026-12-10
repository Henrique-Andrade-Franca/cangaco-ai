
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Interface abstrata para provedores de modelos de linguagem."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """Gera uma resposta a partir de um prompt.

        Args:
            prompt: Instrução ou pergunta enviada ao modelo.
            system_prompt: Instruções que definem o comportamento do modelo.

        Returns:
            Texto gerado pelo modelo.

        Raises:
            ProviderError: Caso ocorra uma falha na comunicação ou geração.
        """
        raise NotImplementedError
