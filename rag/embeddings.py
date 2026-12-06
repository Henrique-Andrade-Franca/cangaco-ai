
from typing import Any

from sentence_transformers import SentenceTransformer

from core.exceptions import ProviderError

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class EmbeddingService:
    """Gera embeddings multilíngues para consultas e documentos."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 4,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("O tamanho do lote deve ser positivo.")

        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any | None = None

    def _get_model(self) -> Any:
        """Carrega o modelo somente quando necessário."""

        if self._model is None:
            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                )
            except Exception as exc:
                raise ProviderError(
                    f"Falha ao carregar o modelo de embeddings: {exc}"
                ) from exc

        return self._model

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Gera embeddings para uma lista de trechos documentais."""

        if not texts:
            raise ValueError("A lista de documentos não pode estar vazia.")

        if any(not text.strip() for text in texts):
            raise ValueError("Os documentos não podem conter textos vazios.")

        prepared_texts = [
            f"passage: {text.strip()}" for text in texts
        ]

        try:
            model = self._get_model()

            embeddings = model.encode(
                prepared_texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            return embeddings.tolist()

        except Exception as exc:
            if isinstance(exc, ProviderError):
                raise

            raise ProviderError(
                f"Falha ao gerar embeddings dos documentos: {exc}"
            ) from exc

    def embed_query(self, query: str) -> list[float]:
        """Gera o embedding de uma consulta."""

        if not query.strip():
            raise ValueError("A consulta não pode estar vazia.")

        prepared_query = f"query: {query.strip()}"

        try:
            model = self._get_model()

            embeddings = model.encode(
                [prepared_query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            return embeddings[0].tolist()

        except Exception as exc:
            if isinstance(exc, ProviderError):
                raise

            raise ProviderError(
                f"Falha ao gerar embedding da consulta: {exc}"
            ) from exc
