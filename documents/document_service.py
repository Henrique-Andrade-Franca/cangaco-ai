
import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from core.exceptions import DocumentProcessingError, RetrievalError
from core.security import validate_document
from database.document_persistence import DocumentPersistenceService
from database.models import ChunkRecord, DocumentRecord
from database.repositories.chunk_repository import ChunkRepository
from database.repositories.document_repository import DocumentRepository
from documents.metadata import calculate_file_hash
from rag.chunking import split_text_into_chunks
from rag.embeddings import EmbeddingService
from rag.extraction import extract_pdf_text
from rag.vector_index import VectorIndexService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    """Representa o resultado da ingestão de um documento."""

    document: DocumentRecord
    chunk_count: int
    indexed: bool
    indexing_error: str | None = None


class DocumentService:
    """Coordena a ingestão e a indexação de documentos PDF."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_index: VectorIndexService | None = None,
        document_repository: DocumentRepository | None = None,
        chunk_repository: ChunkRepository | None = None,
        persistence_service: DocumentPersistenceService | None = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("O tamanho do chunk deve ser positivo.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "A sobreposição deve ser não negativa e menor que o chunk."
            )

        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else EmbeddingService()
        )
        self.vector_index = (
            vector_index
            if vector_index is not None
            else VectorIndexService()
        )
        self.document_repository = (
            document_repository
            if document_repository is not None
            else DocumentRepository()
        )
        self.chunk_repository = (
            chunk_repository
            if chunk_repository is not None
            else ChunkRepository()
        )
        self.persistence_service = (
            persistence_service
            if persistence_service is not None
            else DocumentPersistenceService()
        )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._index_initialized = False

    @staticmethod
    def _get_page_count(file_path: Path) -> int:
        """Obtém a quantidade real de páginas do PDF."""

        try:
            with pymupdf.open(file_path) as document:
                return document.page_count
        except Exception as exc:
            raise DocumentProcessingError(
                f"Não foi possível obter a quantidade de páginas: {exc}"
            ) from exc

    def _prepare_chunks(
        self,
        pages: list[dict[str, str | int]],
    ) -> list[ChunkRecord]:
        """Gera chunks e seus respectivos embeddings."""

        text_chunks = split_text_into_chunks(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        if not text_chunks:
            raise DocumentProcessingError(
                "Não foi possível gerar chunks a partir do documento."
            )

        texts = [chunk["text"] for chunk in text_chunks]
        embeddings = self.embedding_service.embed_documents(texts)

        if len(embeddings) != len(text_chunks):
            raise DocumentProcessingError(
                "A quantidade de embeddings gerados é incompatível "
                "com a quantidade de chunks."
            )

        prepared_chunks = []

        for chunk, embedding in zip(
            text_chunks,
            embeddings,
            strict=True,
        ):
            if not embedding:
                raise DocumentProcessingError(
                    "Foi gerado um embedding vazio."
                )

            prepared_chunks.append(
                ChunkRecord(
                    id=None,
                    document_id="",
                    page_number=chunk["page"],
                    chunk_index=chunk["chunk_index"],
                    text=chunk["text"],
                    embedding=embedding,
                    embedding_dimension=len(embedding),
                )
            )

        return prepared_chunks

    def _update_index(self, document_id: str) -> tuple[bool, str | None]:
        """Atualiza o FAISS ou tenta reconstruí-lo em caso de falha."""

        try:
            if not self._index_initialized:
                self.vector_index.load_or_rebuild(
                    self.chunk_repository.list_all()
                )
                self._index_initialized = True
                return True, None

            new_chunks = self.chunk_repository.get_by_document(document_id)
            self.vector_index.add_chunks(new_chunks)

            return True, None

        except Exception as exc:
            logger.exception(
                "Falha na atualização incremental do índice FAISS."
            )

            # Se a carga inicial falhou, uma nova tentativa imediata
            # não acrescentaria informação: o SQLite continua íntegro.
            if not self._index_initialized:
                return False, str(exc)

            try:
                self.vector_index.load_or_rebuild(
                    self.chunk_repository.list_all()
                )
                self._index_initialized = True

                logger.info(
                    "Índice FAISS reconstruído após falha na atualização."
                )

                return True, None

            except Exception as rebuild_exc:
                self._index_initialized = False

                logger.exception(
                    "Falha ao reconstruir o índice FAISS."
                )

                return (
                    False,
                    (
                        f"Atualização incremental: {exc}. "
                        f"Reconstrução: {rebuild_exc}"
                    ),
                )

    def initialize_index(self) -> None:
        """Inicializa o índice FAISS caso ainda não esteja sincronizado."""

        if not self._index_initialized:
            self._synchronize_index()

    def list_documents(self) -> list[DocumentRecord]:
        """Retorna todos os documentos cadastrados."""

        return self.document_repository.list_all()

    def _synchronize_index(self) -> None:
        """Garante que o índice FAISS esteja sincronizado com o SQLite."""

        self.vector_index.load_or_rebuild(
            self.chunk_repository.list_all()
        )
        self._index_initialized = True

    def delete_document(self, document_id: str) -> bool:
        """Remove um documento e seus vetores associados com segurança."""

        if not document_id.strip():
            raise ValueError("O ID do documento não pode estar vazio.")

        document = self.document_repository.get_by_id(document_id)

        if document is None:
            return False

        # Garante que o FAISS esteja sincronizado antes da exclusão.
        if not self._index_initialized:
            self._synchronize_index()

        chunks = self.chunk_repository.get_by_document(document_id)
        chunk_ids = [
            chunk.id
            for chunk in chunks
            if chunk.id is not None
        ]

        if len(chunk_ids) != len(chunks):
            raise RetrievalError(
                "Um ou mais chunks não possuem IDs válidos."
            )

        # Remove primeiro os vetores do FAISS.
        removed_count = self.vector_index.remove_chunks(chunk_ids)

        if removed_count != len(chunk_ids):
            # A diferença indica inconsistência entre SQLite e FAISS.
            # Reconstrói o índice antes de interromper a exclusão.
            self._synchronize_index()

            raise RetrievalError(
                "A quantidade de vetores removidos do FAISS "
                "não corresponde à quantidade de chunks do documento."
            )

        try:
            deleted = self.document_repository.delete(document_id)

            if not deleted:
                # O documento não foi removido: restaura a representação
                # vetorial a partir dos registros ainda existentes.
                self._synchronize_index()
                return False

        except Exception:
            # A exclusão no SQLite falhou. Como o SQLite é a fonte
            # persistente de verdade, reconstruímos o FAISS a partir dele.
            try:
                self._synchronize_index()
            except Exception:
                self._index_initialized = False
                logger.exception(
                    "Falha ao restaurar o índice FAISS após "
                    "erro na exclusão do documento."
                )

            raise

        return True

    def ingest(self, file_path: Path) -> IngestionResult:
        """Valida, processa, persiste e indexa um documento PDF."""

        file_path = Path(file_path)

        if not file_path.exists() or not file_path.is_file():
            raise DocumentProcessingError(
                "O arquivo informado não existe ou não é um arquivo válido."
            )

        try:
            file_size = file_path.stat().st_size
        except OSError as exc:
            raise DocumentProcessingError(
                f"Não foi possível acessar o arquivo: {exc}"
            ) from exc

        validate_document(file_path.name, file_size)

        file_hash = calculate_file_hash(file_path)

        existing_document = self.document_repository.get_by_hash(file_hash)

        if existing_document is not None:
            raise DocumentProcessingError(
                f"Documento já cadastrado: {existing_document.filename}."
            )

        pages = extract_pdf_text(file_path)
        page_count = self._get_page_count(file_path)

        chunks = self._prepare_chunks(pages)

        document, _ = self.persistence_service.save_document(
            filename=file_path.name,
            file_hash=file_hash,
            file_size=file_size,
            page_count=page_count,
            chunks=chunks,
        )

        indexed, indexing_error = self._update_index(document.id)

        return IngestionResult(
            document=document,
            chunk_count=len(chunks),
            indexed=indexed,
            indexing_error=indexing_error,
        )
