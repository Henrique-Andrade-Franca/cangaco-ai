
import sqlite3

import pytest

from database.connection import Database
from database.document_persistence import DocumentPersistenceService
from database.models import ChunkRecord
from database.repositories.chunk_repository import ChunkRepository
from database.repositories.document_repository import DocumentRepository


@pytest.fixture
def persistence(tmp_path):
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()

    return DocumentPersistenceService(db), db


def make_chunk(
    page_number: int = 1,
    chunk_index: int = 0,
) -> ChunkRecord:
    return ChunkRecord(
        id=None,
        document_id="",
        page_number=page_number,
        chunk_index=chunk_index,
        text=f"Conteúdo da página {page_number}",
        embedding=[0.1, 0.2, 0.3],
        embedding_dimension=3,
    )


def test_save_document_persists_document_and_chunks(persistence):
    service, db = persistence

    document, chunk_ids = service.save_document(
        filename="manual.pdf",
        file_hash="hash-123",
        file_size=1024,
        page_count=2,
        chunks=[
            make_chunk(1, 0),
            make_chunk(2, 0),
        ],
    )

    document_repository = DocumentRepository(db)
    chunk_repository = ChunkRepository(db)

    saved_document = document_repository.get_by_id(document.id)
    saved_chunks = chunk_repository.get_by_document(document.id)

    assert saved_document is not None
    assert saved_document.filename == "manual.pdf"
    assert saved_document.file_hash == "hash-123"
    assert saved_document.page_count == 2

    assert len(chunk_ids) == 2
    assert len(saved_chunks) == 2
    assert all(chunk.document_id == document.id for chunk in saved_chunks)


def test_save_document_rolls_back_when_chunk_insertion_fails(persistence):
    service, db = persistence

    chunks = [
        make_chunk(1, 0),
        make_chunk(1, 0),
    ]

    with pytest.raises(sqlite3.IntegrityError):
        service.save_document(
            filename="manual.pdf",
            file_hash="hash-456",
            file_size=1024,
            page_count=1,
            chunks=chunks,
        )

    document_repository = DocumentRepository(db)
    chunk_repository = ChunkRepository(db)

    assert document_repository.get_by_hash("hash-456") is None
    assert chunk_repository.list_all() == []


def test_save_document_rejects_empty_chunks(persistence):
    service, _ = persistence

    with pytest.raises(ValueError, match="precisa possuir chunks"):
        service.save_document(
            filename="manual.pdf",
            file_hash="hash-789",
            file_size=1024,
            page_count=1,
            chunks=[],
        )


def test_save_document_rejects_invalid_metadata(persistence):
    service, _ = persistence

    with pytest.raises(ValueError, match="páginas deve ser positivo"):
        service.save_document(
            filename="manual.pdf",
            file_hash="hash-999",
            file_size=1024,
            page_count=0,
            chunks=[make_chunk()],
        )


def test_save_document_rejects_chunks_with_document_id(persistence):
    service, _ = persistence

    chunk = make_chunk()
    chunk = ChunkRecord(
        id=None,
        document_id="already-assigned",
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
        text=chunk.text,
        embedding=chunk.embedding,
        embedding_dimension=chunk.embedding_dimension,
    )

    with pytest.raises(ValueError, match="document_id previamente definido"):
        service.save_document(
            filename="manual.pdf",
            file_hash="hash-abc",
            file_size=1024,
            page_count=1,
            chunks=[chunk],
        )
