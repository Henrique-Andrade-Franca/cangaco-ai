
from dataclasses import dataclass

from database.models import ChunkRecord
from database.repositories.chunk_repository import ChunkRepository
from rag.embeddings import EmbeddingService
from rag.vector_index import VectorIndexService


@dataclass(frozen=True)
class RetrievalResult:
    """Representa um chunk recuperado e sua pontuação de similaridade."""

    chunk: ChunkRecord
    score: float


class RetrievalService:
    """Coordena a busca semântica e a recuperação dos chunks no SQLite."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_index: VectorIndexService,
        chunk_repository: ChunkRepository,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_index = vector_index
        self.chunk_repository = chunk_repository

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Retorna os chunks mais relevantes para uma consulta."""

        if not query.strip():
            raise ValueError("A consulta não pode estar vazia.")

        if top_k <= 0:
            raise ValueError("top_k deve ser positivo.")

        query_embedding = self.embedding_service.embed_query(query.strip())

        vector_results = self.vector_index.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        if not vector_results:
            return []

        chunk_ids = [chunk_id for chunk_id, _ in vector_results]
        chunks = self.chunk_repository.get_by_ids(chunk_ids)

        chunks_by_id = {
            chunk.id: chunk
            for chunk in chunks
            if chunk.id is not None
        }

        results = []

        # Mantém a ordem de relevância retornada pelo FAISS.
        for chunk_id, score in vector_results:
            chunk = chunks_by_id.get(chunk_id)

            # Ignora IDs que não possuem mais registro no SQLite.
            if chunk is None:
                continue

            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                )
            )

        return results
