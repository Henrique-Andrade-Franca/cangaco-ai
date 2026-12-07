
import logging
import os
from pathlib import Path

import faiss
import numpy as np

from config.settings import settings
from core.exceptions import RetrievalError
from database.models import ChunkRecord

logger = logging.getLogger(__name__)


class VectorIndexService:
    """Gerencia o índice vetorial FAISS e sua persistência."""

    def __init__(
        self,
        dimension: int = 384,
        index_path: Path | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("A dimensão do índice deve ser positiva.")

        self.dimension = dimension
        self.index_path = (
            index_path
            if index_path is not None
            else settings.data_dir / "faiss.index"
        )
        self._index: faiss.IndexIDMap2 | None = None

    def _new_index(self) -> faiss.IndexIDMap2:
        base_index = faiss.IndexFlatIP(self.dimension)
        return faiss.IndexIDMap2(base_index)

    def _validate_chunk(self, chunk: ChunkRecord) -> None:
        if chunk.id is None:
            raise ValueError("O chunk precisa possuir um ID.")

        if len(chunk.embedding) != self.dimension:
            raise ValueError("Dimensão do embedding incompatível.")

        if chunk.embedding_dimension != self.dimension:
            raise ValueError(
                "Dimensão registrada do embedding incompatível."
            )

        if not np.isfinite(chunk.embedding).all():
            raise ValueError("O embedding contém valores não finitos.")

    def _get_index_ids(
        self,
        index: faiss.IndexIDMap2,
    ) -> set[int]:
        return set(
            faiss.vector_to_array(index.id_map).astype(np.int64).tolist()
        )

    def _save(self, index: faiss.IndexIDMap2) -> None:
        """Persiste um índice sem alterar o estado em memória."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = self.index_path.with_suffix(
            self.index_path.suffix + ".tmp"
        )

        try:
            faiss.write_index(index, str(temporary_path))
            os.replace(temporary_path, self.index_path)
        except (RuntimeError, ValueError, OSError) as exc:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.exception(
                    "Não foi possível remover o arquivo temporário do FAISS."
                )

            raise RetrievalError(
                f"Falha ao persistir o índice FAISS: {exc}"
            ) from exc

    def _build_index(self, chunks: list[ChunkRecord]) -> None:
        """Constrói e persiste um novo índice."""
        candidate = self._new_index()

        if chunks:
            for chunk in chunks:
                self._validate_chunk(chunk)

            ids = [chunk.id for chunk in chunks]

            if len(ids) != len(set(ids)):
                raise ValueError("Existem IDs de chunks duplicados.")

            vectors = np.asarray(
                [chunk.embedding for chunk in chunks],
                dtype=np.float32,
            )
            vector_ids = np.asarray(ids, dtype=np.int64)

            candidate.add_with_ids(vectors, vector_ids)

        self._save(candidate)
        self._index = candidate

    def load_or_rebuild(self, chunks: list[ChunkRecord]) -> None:
        """Carrega o índice existente ou o reconstrói usando o SQLite."""
        for chunk in chunks:
            self._validate_chunk(chunk)

        chunk_ids = [chunk.id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Existem IDs de chunks duplicados.")

        expected_ids = {
            chunk.id for chunk in chunks if chunk.id is not None
        }

        try:
            if self.index_path.exists():
                index = faiss.read_index(str(self.index_path))

                if not isinstance(index, faiss.IndexIDMap2):
                    raise ValueError("Tipo de índice FAISS incompatível.")

                if index.d != self.dimension:
                    raise ValueError("Dimensão do índice incompatível.")

                if self._get_index_ids(index) == expected_ids:
                    self._index = index
                    return

        except (RuntimeError, ValueError, OSError) as exc:
            logger.warning(
                "Índice FAISS inválido ou incompatível. "
                "Será reconstruído. Motivo: %s",
                exc,
            )

        self._build_index(chunks)

    def add_chunks(self, chunks: list[ChunkRecord]) -> None:
        """Adiciona chunks sem comprometer o índice atual em caso de falha."""
        if not chunks:
            raise ValueError("A lista de chunks não pode estar vazia.")

        if self._index is None:
            raise RetrievalError(
                "Inicialize o índice antes de adicionar chunks."
            )

        for chunk in chunks:
            self._validate_chunk(chunk)

        new_ids = [chunk.id for chunk in chunks]
        existing_ids = self._get_index_ids(self._index)

        if len(new_ids) != len(set(new_ids)):
            raise ValueError("Existem IDs de chunks duplicados.")

        if existing_ids.intersection(new_ids):
            raise ValueError("O índice já contém um ou mais chunks.")

        vectors = np.asarray(
            [chunk.embedding for chunk in chunks],
            dtype=np.float32,
        )
        vector_ids = np.asarray(new_ids, dtype=np.int64)

        try:
            candidate = faiss.clone_index(self._index)
            candidate.add_with_ids(vectors, vector_ids)
            self._save(candidate)
            self._index = candidate
        except (RuntimeError, RetrievalError, OSError) as exc:
            raise RetrievalError(
                f"Falha ao adicionar chunks ao índice: {exc}"
            ) from exc

    def remove_chunks(self, chunk_ids: list[int]) -> int:
        """Remove chunks preservando o índice atual em caso de falha."""
        if self._index is None:
            raise RetrievalError(
                "Inicialize o índice antes de remover chunks."
            )

        if not chunk_ids:
            return 0

        ids = np.asarray(chunk_ids, dtype=np.int64)

        try:
            candidate = faiss.clone_index(self._index)
            removed = candidate.remove_ids(ids)

            if removed:
                self._save(candidate)
                self._index = candidate

            return int(removed)

        except (RuntimeError, RetrievalError, OSError) as exc:
            raise RetrievalError(
                f"Falha ao remover chunks do índice: {exc}"
            ) from exc

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        if self._index is None:
            raise RetrievalError("O índice FAISS não foi inicializado.")

        if top_k <= 0:
            raise ValueError("top_k deve ser positivo.")

        if len(query_embedding) != self.dimension:
            raise ValueError("Dimensão da consulta incompatível.")

        if not np.isfinite(query_embedding).all():
            raise ValueError("A consulta contém valores não finitos.")

        if self._index.ntotal == 0:
            return []

        query = np.asarray(
            [query_embedding],
            dtype=np.float32,
        )

        scores, ids = self._index.search(
            query,
            min(top_k, self._index.ntotal),
        )

        return [
            (int(chunk_id), float(score))
            for chunk_id, score in zip(ids[0], scores[0], strict=True)
            if chunk_id != -1
        ]

    @property
    def total_vectors(self) -> int:
        return 0 if self._index is None else self._index.ntotal
