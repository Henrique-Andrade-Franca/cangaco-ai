
import pytest

from core.exceptions import RetrievalError
from database.models import ChunkRecord
from rag.vector_index import VectorIndexService


def create_chunk(
    chunk_id: int,
    embedding: list[float] | None = None,
) -> ChunkRecord:
    vector = embedding or [1.0, 0.0, 0.0]

    return ChunkRecord(
        id=chunk_id,
        document_id="document-1",
        page_number=1,
        chunk_index=chunk_id,
        text=f"Texto do chunk {chunk_id}",
        embedding=vector,
        embedding_dimension=len(vector),
    )


def test_build_and_persist_index(tmp_path):
    index_path = tmp_path / "faiss.index"
    service = VectorIndexService(3, index_path)

    chunks = [
        create_chunk(1),
        create_chunk(2, [0.0, 1.0, 0.0]),
    ]

    service.load_or_rebuild(chunks)

    assert service.total_vectors == 2
    assert index_path.exists()


def test_load_existing_index(tmp_path):
    index_path = tmp_path / "faiss.index"
    chunks = [create_chunk(1), create_chunk(2)]

    first_service = VectorIndexService(3, index_path)
    first_service.load_or_rebuild(chunks)

    second_service = VectorIndexService(3, index_path)
    second_service.load_or_rebuild(chunks)

    assert second_service.total_vectors == 2


def test_rebuild_when_index_is_inconsistent(tmp_path):
    index_path = tmp_path / "faiss.index"
    service = VectorIndexService(3, index_path)

    service.load_or_rebuild([create_chunk(1)])
    service.load_or_rebuild([
        create_chunk(1),
        create_chunk(2),
    ])

    assert service.total_vectors == 2


def test_add_and_remove_chunks(tmp_path):
    service = VectorIndexService(
        3,
        tmp_path / "faiss.index",
    )

    service.load_or_rebuild([create_chunk(1)])
    service.add_chunks([create_chunk(2)])

    assert service.total_vectors == 2

    removed = service.remove_chunks([1])

    assert removed == 1
    assert service.total_vectors == 1


def test_search_returns_similar_chunks(tmp_path):
    service = VectorIndexService(
        3,
        tmp_path / "faiss.index",
    )

    service.load_or_rebuild([
        create_chunk(1, [1.0, 0.0, 0.0]),
        create_chunk(2, [0.0, 1.0, 0.0]),
    ])

    results = service.search([1.0, 0.0, 0.0], top_k=2)

    assert results[0][0] == 1
    assert results[0][1] == pytest.approx(1.0)


def test_search_empty_index(tmp_path):
    service = VectorIndexService(
        3,
        tmp_path / "faiss.index",
    )

    service.load_or_rebuild([])

    assert service.search([1.0, 0.0, 0.0]) == []


def test_reject_invalid_query_dimension(tmp_path):
    service = VectorIndexService(
        3,
        tmp_path / "faiss.index",
    )
    service.load_or_rebuild([])

    with pytest.raises(ValueError):
        service.search([1.0, 0.0])


def test_reject_duplicate_chunk_ids(tmp_path):
    service = VectorIndexService(
        3,
        tmp_path / "faiss.index",
    )

    with pytest.raises(ValueError):
        service.load_or_rebuild([
            create_chunk(1),
            create_chunk(1),
        ])


def test_add_chunks_preserves_state_when_persistence_fails(
    tmp_path,
    monkeypatch,
):
    index_path = tmp_path / "faiss.index"
    service = VectorIndexService(3, index_path)

    service.load_or_rebuild([create_chunk(1)])
    original_file = index_path.read_bytes()

    def fail_save(index):
        raise RetrievalError("Falha simulada de persistência.")

    monkeypatch.setattr(service, "_save", fail_save)

    with pytest.raises(RetrievalError):
        service.add_chunks([create_chunk(2)])

    assert service.total_vectors == 1
    assert service.search([1.0, 0.0, 0.0])[0][0] == 1
    assert index_path.read_bytes() == original_file


def test_remove_chunks_preserves_state_when_persistence_fails(
    tmp_path,
    monkeypatch,
):
    index_path = tmp_path / "faiss.index"
    service = VectorIndexService(3, index_path)

    service.load_or_rebuild([
        create_chunk(1),
        create_chunk(2, [0.0, 1.0, 0.0]),
    ])
    original_file = index_path.read_bytes()

    def fail_save(index):
        raise RetrievalError("Falha simulada de persistência.")

    monkeypatch.setattr(service, "_save", fail_save)

    with pytest.raises(RetrievalError):
        service.remove_chunks([1])

    assert service.total_vectors == 2
    assert service.search([1.0, 0.0, 0.0])[0][0] == 1
    assert index_path.read_bytes() == original_file


def test_build_index_preserves_state_when_persistence_fails(
    tmp_path,
    monkeypatch,
):
    index_path = tmp_path / "faiss.index"
    service = VectorIndexService(3, index_path)

    service.load_or_rebuild([create_chunk(1)])
    original_file = index_path.read_bytes()

    def fail_save(index):
        raise RetrievalError("Falha simulada de persistência.")

    monkeypatch.setattr(service, "_save", fail_save)

    with pytest.raises(RetrievalError):
        service.load_or_rebuild([create_chunk(2)])

    assert service.total_vectors == 1
    assert service.search([1.0, 0.0, 0.0])[0][0] == 1
    assert index_path.read_bytes() == original_file
