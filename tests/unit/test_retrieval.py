
from unittest.mock import Mock

import pytest

from database.models import ChunkRecord
from rag.retrieval import RetrievalResult, RetrievalService


@pytest.fixture
def dependencies():
    embedding_service = Mock()
    vector_index = Mock()
    chunk_repository = Mock()

    embedding_service.embed_query.return_value = [0.1, 0.2, 0.3]

    service = RetrievalService(
        embedding_service=embedding_service,
        vector_index=vector_index,
        chunk_repository=chunk_repository,
    )

    return service, embedding_service, vector_index, chunk_repository


def make_chunk(
    chunk_id: int,
    document_id: str = "document-1",
    page_number: int = 1,
) -> ChunkRecord:
    return ChunkRecord(
        id=chunk_id,
        document_id=document_id,
        page_number=page_number,
        chunk_index=0,
        text=f"Conteúdo do chunk {chunk_id}",
        embedding=[0.1, 0.2, 0.3],
        embedding_dimension=3,
    )


def test_retrieve_returns_results_in_faiss_order(dependencies):
    service, embedding, vector_index, repository = dependencies

    chunk_1 = make_chunk(1, page_number=1)
    chunk_2 = make_chunk(2, page_number=2)

    vector_index.search.return_value = [
        (2, 0.95),
        (1, 0.82),
    ]

    # O SQLite não precisa retornar os registros na ordem do FAISS.
    repository.get_by_ids.return_value = [chunk_1, chunk_2]

    results = service.retrieve("Como funciona o componente?")

    assert len(results) == 2
    assert results[0] == RetrievalResult(chunk=chunk_2, score=0.95)
    assert results[1] == RetrievalResult(chunk=chunk_1, score=0.82)

    embedding.embed_query.assert_called_once_with(
        "Como funciona o componente?"
    )
    vector_index.search.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=5,
    )
    repository.get_by_ids.assert_called_once_with([2, 1])


def test_retrieve_respects_custom_top_k(dependencies):
    service, _, vector_index, _ = dependencies

    vector_index.search.return_value = []

    service.retrieve("Consulta de teste", top_k=3)

    vector_index.search.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=3,
    )


def test_retrieve_ignores_chunks_missing_from_database(dependencies):
    service, _, vector_index, repository = dependencies

    chunk_1 = make_chunk(1)

    vector_index.search.return_value = [
        (1, 0.91),
        (2, 0.85),
    ]

    # O chunk 2 existe no índice FAISS, mas não no SQLite.
    repository.get_by_ids.return_value = [chunk_1]

    results = service.retrieve("Consulta")

    assert len(results) == 1
    assert results[0].chunk.id == 1
    assert results[0].score == 0.91


def test_retrieve_returns_empty_when_faiss_finds_nothing(dependencies):
    service, embedding, vector_index, repository = dependencies

    vector_index.search.return_value = []

    results = service.retrieve("Consulta")

    assert results == []
    embedding.embed_query.assert_called_once()
    repository.get_by_ids.assert_not_called()


def test_retrieve_rejects_empty_query(dependencies):
    service, embedding, vector_index, repository = dependencies

    with pytest.raises(ValueError, match="consulta não pode estar vazia"):
        service.retrieve("   ")

    embedding.embed_query.assert_not_called()
    vector_index.search.assert_not_called()
    repository.get_by_ids.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1])
def test_retrieve_rejects_invalid_top_k(dependencies, top_k):
    service, embedding, vector_index, repository = dependencies

    with pytest.raises(ValueError, match="top_k deve ser positivo"):
        service.retrieve("Consulta", top_k=top_k)

    embedding.embed_query.assert_not_called()
    vector_index.search.assert_not_called()
    repository.get_by_ids.assert_not_called()


def test_retrieve_preserves_chunk_metadata(dependencies):
    service, _, vector_index, repository = dependencies

    chunk = make_chunk(
        chunk_id=10,
        document_id="document-abc",
        page_number=7,
    )

    vector_index.search.return_value = [(10, 0.88)]
    repository.get_by_ids.return_value = [chunk]

    results = service.retrieve("Consulta")

    result = results[0]

    assert result.chunk.text == "Conteúdo do chunk 10"
    assert result.chunk.document_id == "document-abc"
    assert result.chunk.page_number == 7
    assert result.chunk.chunk_index == 0
    assert result.score == 0.88
