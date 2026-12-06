
import numpy as np
import pytest

from rag.embeddings import EmbeddingService


class FakeEmbeddingModel:
    """Modelo simulado para testes sem download."""

    def __init__(self):
        self.received_texts = []
        self.received_options = {}

    def encode(self, texts, **kwargs):
        self.received_texts = texts
        self.received_options = kwargs

        return np.ones((len(texts), 384), dtype=float)


def create_service():
    service = EmbeddingService()
    fake_model = FakeEmbeddingModel()
    service._get_model = lambda: fake_model

    return service, fake_model


def test_embed_documents_success():
    service, model = create_service()

    result = service.embed_documents([
        "Datasheet de um microcontrolador.",
        "Electronic component specifications.",
    ])

    assert len(result) == 2
    assert len(result[0]) == 384
    assert model.received_texts[0].startswith("passage: ")
    assert model.received_texts[1].startswith("passage: ")


def test_embed_query_success():
    service, model = create_service()

    result = service.embed_query("Qual a tensão de operação?")

    assert len(result) == 384
    assert model.received_texts[0].startswith("query: ")


def test_embed_documents_empty_list():
    service, _ = create_service()

    with pytest.raises(ValueError):
        service.embed_documents([])


def test_embed_documents_with_empty_text():
    service, _ = create_service()

    with pytest.raises(ValueError):
        service.embed_documents(["Texto válido", "   "])


def test_embed_query_empty():
    service, _ = create_service()

    with pytest.raises(ValueError):
        service.embed_query("   ")


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        EmbeddingService(batch_size=0)


def test_embeddings_are_normalized():
    service, model = create_service()

    service.embed_documents(["Teste de normalização."])

    assert model.received_options["normalize_embeddings"] is True
