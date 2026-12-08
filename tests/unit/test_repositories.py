
import sqlite3

import pytest

from database.connection import Database
from database.models import ChunkRecord
from database.repositories.chunk_repository import ChunkRepository
from database.repositories.document_repository import DocumentRepository


@pytest.fixture
def repositories(tmp_path):
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()

    return (
        DocumentRepository(db),
        ChunkRepository(db),
    )


@pytest.fixture
def document(repositories):
    document_repository, _ = repositories

    return document_repository.create(
        filename="datasheet.pdf",
        file_hash="hash123",
        file_size=1024,
        page_count=5,
    )


def create_chunk(document_id, index=0):
    embedding = [0.1, 0.2, 0.3]

    return ChunkRecord(
        id=None,
        document_id=document_id,
        page_number=1,
        chunk_index=index,
        text=f"Texto do chunk {index}",
        embedding=embedding,
        embedding_dimension=len(embedding),
    )


def test_create_and_get_document(repositories):
    document_repository, _ = repositories

    created = document_repository.create(
        "datasheet.pdf", "hash123", 1024, 5
    )

    retrieved = document_repository.get_by_id(created.id)

    assert retrieved == created


def test_get_document_by_hash(repositories, document):
    document_repository, _ = repositories

    retrieved = document_repository.get_by_hash("hash123")

    assert retrieved == document


def test_list_documents(repositories, document):
    document_repository, _ = repositories

    assert document_repository.list_all() == [document]


def test_reject_duplicate_document_hash(repositories, document):
    document_repository, _ = repositories

    with pytest.raises(sqlite3.IntegrityError):
        document_repository.create(
            "outro.pdf", "hash123", 2048
        )


def test_delete_document(repositories, document):
    document_repository, _ = repositories

    assert document_repository.delete(document.id) is True
    assert document_repository.get_by_id(document.id) is None
    assert document_repository.delete(document.id) is False


def test_create_and_retrieve_chunks(repositories, document):
    _, chunk_repository = repositories

    chunks = [
        create_chunk(document.id, 0),
        create_chunk(document.id, 1),
    ]

    ids = chunk_repository.add_many(chunks)
    retrieved = chunk_repository.get_by_document(document.id)

    assert len(ids) == 2
    assert [chunk.text for chunk in retrieved] == [
        "Texto do chunk 0",
        "Texto do chunk 1",
    ]
    assert retrieved[0].embedding == pytest.approx([0.1, 0.2, 0.3])


def test_get_chunks_by_ids(repositories, document):
    _, chunk_repository = repositories

    ids = chunk_repository.add_many([
        create_chunk(document.id, 0),
        create_chunk(document.id, 1),
        create_chunk(document.id, 2),
    ])

    retrieved = chunk_repository.get_by_ids([ids[0], ids[2]])

    assert len(retrieved) == 2
    assert {chunk.id for chunk in retrieved} == {ids[0], ids[2]}


def test_get_chunks_by_ids_ignores_nonexistent_ids(
    repositories,
    document,
):
    _, chunk_repository = repositories

    ids = chunk_repository.add_many([
        create_chunk(document.id, 0),
        create_chunk(document.id, 1),
    ])

    retrieved = chunk_repository.get_by_ids([ids[0], 999999])

    assert len(retrieved) == 1
    assert retrieved[0].id == ids[0]


def test_get_chunks_by_ids_preserves_metadata(
    repositories,
    document,
):
    _, chunk_repository = repositories

    ids = chunk_repository.add_many([
        create_chunk(document.id, 0),
    ])

    retrieved = chunk_repository.get_by_ids(ids)

    assert retrieved[0].document_id == document.id
    assert retrieved[0].page_number == 1
    assert retrieved[0].chunk_index == 0
    assert retrieved[0].text == "Texto do chunk 0"
    assert retrieved[0].embedding == pytest.approx([0.1, 0.2, 0.3])


def test_get_chunks_by_empty_ids(repositories):
    _, chunk_repository = repositories

    assert chunk_repository.get_by_ids([]) == []


def test_list_all_chunks(repositories, document):
    _, chunk_repository = repositories

    chunk_repository.add_many([create_chunk(document.id)])

    assert len(chunk_repository.list_all()) == 1


def test_delete_chunks_by_document(repositories, document):
    _, chunk_repository = repositories

    chunk_repository.add_many([
        create_chunk(document.id, 0),
        create_chunk(document.id, 1),
    ])

    deleted = chunk_repository.delete_by_document(document.id)

    assert deleted == 2
    assert chunk_repository.get_by_document(document.id) == []


def test_reject_empty_chunk_text(repositories, document):
    _, chunk_repository = repositories

    chunk = create_chunk(document.id)
    chunk = ChunkRecord(
        **{
            **chunk.__dict__,
            "text": " ",
        }
    )

    with pytest.raises(ValueError):
        chunk_repository.add_many([chunk])


def test_reject_invalid_embedding_dimension(repositories, document):
    _, chunk_repository = repositories

    chunk = ChunkRecord(
        id=None,
        document_id=document.id,
        page_number=1,
        chunk_index=0,
        text="Texto válido",
        embedding=[0.1, 0.2],
        embedding_dimension=3,
    )

    with pytest.raises(ValueError):
        chunk_repository.add_many([chunk])


def test_add_many_chunks_rolls_back_on_failure(repositories, document):
    _, chunk_repository = repositories

    chunks = [
        create_chunk(document.id, 0),
        create_chunk(document.id, 0),
    ]

    with pytest.raises(sqlite3.IntegrityError):
        chunk_repository.add_many(chunks)

    assert chunk_repository.get_by_document(document.id) == []


def test_delete_document_removes_associated_chunks(
    repositories,
    document,
):
    document_repository, chunk_repository = repositories

    chunk_repository.add_many([
        create_chunk(document.id, 0),
    ])

    assert len(chunk_repository.get_by_document(document.id)) == 1

    assert document_repository.delete(document.id) is True

    assert chunk_repository.get_by_document(document.id) == []
