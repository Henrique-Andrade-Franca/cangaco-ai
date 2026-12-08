
from pathlib import Path
from unittest.mock import Mock, call, patch

import pymupdf
import pytest

from core.exceptions import DocumentProcessingError
from database.models import ChunkRecord, DocumentRecord
from documents.document_service import DocumentService


def create_pdf(path: Path, page_count: int = 2) -> Path:
    """Cria um PDF simples para os testes."""

    document = pymupdf.open()

    for page_number in range(page_count):
        page = document.new_page()

        if page_number == 0:
            page.insert_text((72, 72), "Conteúdo de teste do documento.")

    document.save(path)
    document.close()

    return path


def create_document(
    document_id: str = "document-1",
) -> DocumentRecord:
    return DocumentRecord(
        id=document_id,
        filename="documento.pdf",
        file_hash=f"hash-{document_id}",
        file_size=1024,
        page_count=2,
        created_at="2026-01-01 10:00:00",
        updated_at="2026-01-01 10:00:00",
    )


def create_chunk(
    chunk_id: int = 1,
    document_id: str = "document-1",
) -> ChunkRecord:
    return ChunkRecord(
        id=chunk_id,
        document_id=document_id,
        page_number=1,
        chunk_index=0,
        text="Conteúdo de teste.",
        embedding=[0.1, 0.2],
        embedding_dimension=2,
    )


@pytest.fixture
def service_dependencies():
    return {
        "embedding_service": Mock(),
        "vector_index": Mock(),
        "document_repository": Mock(),
        "chunk_repository": Mock(),
        "persistence_service": Mock(),
    }


@pytest.fixture
def pdf_file(tmp_path):
    return create_pdf(tmp_path / "documento.pdf")


def configure_successful_ingestion(dependencies):
    document = create_document()
    chunk = create_chunk(document_id=document.id)

    dependencies["document_repository"].get_by_hash.return_value = None

    dependencies["embedding_service"].embed_documents.return_value = [
        [0.1, 0.2]
    ]

    dependencies["persistence_service"].save_document.return_value = (
        document,
        [chunk.id],
    )

    dependencies["chunk_repository"].list_all.return_value = [chunk]
    dependencies["chunk_repository"].get_by_document.return_value = [chunk]

    return document, chunk


def test_ingest_successfully_initializes_index(
    pdf_file,
    service_dependencies,
):
    document, chunk = configure_successful_ingestion(service_dependencies)

    service = DocumentService(**service_dependencies)

    with (
        patch(
            "documents.document_service.calculate_file_hash",
            return_value="test-hash",
        ),
        patch(
            "documents.document_service.extract_pdf_text",
            return_value=[
                {"page": 1, "text": "Conteúdo de teste do documento."}
            ],
        ),
    ):
        result = service.ingest(pdf_file)

    assert result.document == document
    assert result.chunk_count == 1
    assert result.indexed is True
    assert result.indexing_error is None

    service_dependencies["persistence_service"].save_document.assert_called_once()

    service_dependencies["vector_index"].load_or_rebuild.assert_called_once_with(
        [chunk]
    )

    service_dependencies["vector_index"].add_chunks.assert_not_called()


def test_ingest_preserves_real_pdf_page_count(
    pdf_file,
    service_dependencies,
):
    configure_successful_ingestion(service_dependencies)

    service = DocumentService(**service_dependencies)

    with (
        patch(
            "documents.document_service.calculate_file_hash",
            return_value="test-hash",
        ),
        patch(
            "documents.document_service.extract_pdf_text",
            return_value=[
                {"page": 1, "text": "Conteúdo de teste do documento."}
            ],
        ),
    ):
        service.ingest(pdf_file)

    saved_arguments = (
        service_dependencies["persistence_service"]
        .save_document.call_args.kwargs
    )

    assert saved_arguments["page_count"] == 2


def test_ingest_detects_duplicate_document(
    pdf_file,
    service_dependencies,
):
    existing_document = create_document()

    service_dependencies[
        "document_repository"
    ].get_by_hash.return_value = existing_document

    service = DocumentService(**service_dependencies)

    with (
        patch(
            "documents.document_service.calculate_file_hash",
            return_value=existing_document.file_hash,
        ),
        pytest.raises(
            DocumentProcessingError,
            match="Documento já cadastrado",
        ),
    ):
        service.ingest(pdf_file)

    service_dependencies[
        "persistence_service"
    ].save_document.assert_not_called()

    service_dependencies[
        "embedding_service"
    ].embed_documents.assert_not_called()


def test_ingest_uses_incremental_indexing_after_first_document(
    pdf_file,
    service_dependencies,
):
    document1 = create_document("document-1")
    document2 = create_document("document-2")

    chunk1 = create_chunk(1, document1.id)
    chunk2 = create_chunk(2, document2.id)

    dependencies = service_dependencies

    dependencies["document_repository"].get_by_hash.return_value = None
    dependencies["embedding_service"].embed_documents.return_value = [
        [0.1, 0.2]
    ]

    dependencies["persistence_service"].save_document.side_effect = [
        (document1, [1]),
        (document2, [2]),
    ]

    dependencies["chunk_repository"].list_all.return_value = [
        chunk1#,
        #chunk2,
    ]

    dependencies["chunk_repository"].get_by_document.return_value = [chunk2]

    service = DocumentService(**dependencies)

    with (
        patch(
            "documents.document_service.calculate_file_hash",
            side_effect=["hash-1", "hash-2"],
        ),
        patch(
            "documents.document_service.extract_pdf_text",
            return_value=[
                {"page": 1, "text": "Conteúdo de teste do documento."}
            ],
        ),
    ):
        service.ingest(pdf_file)
        result = service.ingest(pdf_file)

    assert result.document == document2
    assert result.indexed is True

    dependencies["vector_index"].load_or_rebuild.assert_called_once_with(
        [chunk1]
    )

    dependencies["vector_index"].add_chunks.assert_called_once_with(
        [chunk2]
    )


def test_ingest_rebuilds_index_after_incremental_failure(
    pdf_file,
    service_dependencies,
):
    document1 = create_document("document-1")
    document2 = create_document("document-2")

    chunk1 = create_chunk(1, document1.id)
    chunk2 = create_chunk(2, document2.id)

    dependencies = service_dependencies

    dependencies["document_repository"].get_by_hash.return_value = None
    dependencies["embedding_service"].embed_documents.return_value = [
        [0.1, 0.2]
    ]

    dependencies["persistence_service"].save_document.side_effect = [
        (document1, [1]),
        (document2, [2]),
    ]

    dependencies["chunk_repository"].list_all.return_value = [
        chunk1,
        chunk2,
    ]

    dependencies["chunk_repository"].get_by_document.return_value = [chunk2]

    dependencies["chunk_repository"].list_all.side_effect = [
        [chunk1],
        [chunk1, chunk2],
    ]

    dependencies["vector_index"].add_chunks.side_effect = RuntimeError(
        "Falha simulada."
    )

    service = DocumentService(**dependencies)

    with (
        patch(
            "documents.document_service.calculate_file_hash",
            side_effect=["hash-1", "hash-2"],
        ),
        patch(
            "documents.document_service.extract_pdf_text",
            return_value=[
                {"page": 1, "text": "Conteúdo de teste do documento."}
            ],
        ),
    ):
        service.ingest(pdf_file)
        result = service.ingest(pdf_file)

    assert result.indexed is True
    assert result.indexing_error is None

    assert dependencies["vector_index"].load_or_rebuild.call_count == 2

    dependencies["vector_index"].load_or_rebuild.assert_has_calls(
        [
            call([chunk1]),
            call([chunk1, chunk2]),
        ]
    )


def test_ingest_reports_pending_indexing_when_rebuild_fails(
    pdf_file,
    service_dependencies,
):
    document, _ = configure_successful_ingestion(service_dependencies)

    service_dependencies[
        "vector_index"
    ].load_or_rebuild.side_effect = RuntimeError(
        "Falha simulada no FAISS."
    )

    service = DocumentService(**service_dependencies)

    with (
        patch(
            "documents.document_service.calculate_file_hash",
            return_value="test-hash",
        ),
        patch(
            "documents.document_service.extract_pdf_text",
            return_value=[
                {"page": 1, "text": "Conteúdo de teste do documento."}
            ],
        ),
    ):
        result = service.ingest(pdf_file)

    assert result.document == document
    assert result.indexed is False
    assert result.indexing_error is not None
    assert "Falha simulada no FAISS." in result.indexing_error

    service_dependencies[
        "persistence_service"
    ].save_document.assert_called_once()


def test_ingest_rejects_missing_file(service_dependencies, tmp_path):
    service = DocumentService(**service_dependencies)

    with pytest.raises(
        DocumentProcessingError,
        match="não existe",
    ):
        service.ingest(tmp_path / "inexistente.pdf")


def test_constructor_rejects_invalid_chunk_configuration(
    service_dependencies,
):
    with pytest.raises(ValueError, match="tamanho do chunk"):
        DocumentService(
            **service_dependencies,
            chunk_size=0,
        )

    with pytest.raises(ValueError, match="sobreposição"):
        DocumentService(
            **service_dependencies,
            chunk_size=100,
            chunk_overlap=100,
        )
