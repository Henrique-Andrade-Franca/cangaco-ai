from unittest.mock import Mock

import pytest

from database.models import ChunkRecord, DocumentRecord
from rag.pipeline import RAGPipeline


@pytest.fixture
def dependencies():
    retrieval_service = Mock()
    llm_service = Mock()
    document_repository = Mock()

    pipeline = RAGPipeline(
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        document_repository=document_repository,
    )

    return {
        "pipeline": pipeline,
        "retrieval_service": retrieval_service,
        "llm_service": llm_service,
        "document_repository": document_repository,
    }


def create_chunk(
    chunk_id: int,
    document_id: str,
    page_number: int,
    chunk_index: int,
    text: str,
) -> ChunkRecord:
    return ChunkRecord(
        id=chunk_id,
        document_id=document_id,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        embedding=[0.1] * 384,
        embedding_dimension=384,
    )


def create_document(document_id: str, filename: str) -> DocumentRecord:
    return DocumentRecord(
        id=document_id,
        filename=filename,
        file_hash=f"hash-{document_id}",
        file_size=1024,
        page_count=10,
        created_at="2026-01-01",
        updated_at="2026-01-01",
    )


def test_query_without_results_does_not_call_llm(dependencies):
    pipeline = dependencies["pipeline"]
    llm_service = dependencies["llm_service"]

    dependencies["retrieval_service"].retrieve.return_value = []

    response = pipeline.query("Como funciona o componente?")

    assert response.answer == pipeline.NO_CONTEXT_MESSAGE
    assert response.sources == ()
    assert response.retrieved_count == 0
    llm_service.generate.assert_not_called()


def test_query_with_one_result(dependencies):
    pipeline = dependencies["pipeline"]
    retrieval_service = dependencies["retrieval_service"]
    llm_service = dependencies["llm_service"]
    document_repository = dependencies["document_repository"]

    chunk = create_chunk(
        chunk_id=1,
        document_id="doc-1",
        page_number=5,
        chunk_index=0,
        text="O componente opera com alimentação de 5 V.",
    )

    retrieval_service.retrieve.return_value = [
        Mock(chunk=chunk, score=0.92)
    ]
    document_repository.get_by_id.return_value = create_document(
        "doc-1", "datasheet.pdf"
    )
    llm_service.generate.return_value = "O componente utiliza 5 V. [1]"

    response = pipeline.query("Qual é a tensão de alimentação?")

    assert response.answer == "O componente utiliza 5 V. [1]"
    assert response.retrieved_count == 1
    assert len(response.sources) == 1

    source = response.sources[0]

    assert source.reference_id == 1
    assert source.document_id == "doc-1"
    assert source.filename == "datasheet.pdf"
    assert source.page_number == 5
    assert source.chunk_index == 0
    assert source.score == 0.92

    llm_service.generate.assert_called_once()
    prompt = llm_service.generate.call_args.kwargs["prompt"]

    assert "[1]" in prompt
    assert "datasheet.pdf" in prompt
    assert "O componente opera com alimentação de 5 V." in prompt


def test_multiple_chunks_from_same_document_use_one_lookup(dependencies):
    pipeline = dependencies["pipeline"]
    retrieval_service = dependencies["retrieval_service"]
    document_repository = dependencies["document_repository"]

    chunks = [
        create_chunk(1, "doc-1", 1, 0, "Primeiro trecho."),
        create_chunk(2, "doc-1", 2, 1, "Segundo trecho."),
    ]

    retrieval_service.retrieve.return_value = [
        Mock(chunk=chunks[0], score=0.95),
        Mock(chunk=chunks[1], score=0.90),
    ]
    document_repository.get_by_id.return_value = create_document(
        "doc-1", "manual.pdf"
    )

    pipeline.query("Pergunta sobre o manual")

    document_repository.get_by_id.assert_called_once_with("doc-1")


def test_multiple_documents_receive_distinct_references(dependencies):
    pipeline = dependencies["pipeline"]
    retrieval_service = dependencies["retrieval_service"]
    document_repository = dependencies["document_repository"]
    llm_service = dependencies["llm_service"]

    chunks = [
        create_chunk(1, "doc-1", 3, 0, "Informação do primeiro documento."),
        create_chunk(2, "doc-2", 7, 0, "Informação do segundo documento."),
    ]

    retrieval_service.retrieve.return_value = [
        Mock(chunk=chunks[0], score=0.95),
        Mock(chunk=chunks[1], score=0.89),
    ]

    document_repository.get_by_id.side_effect = [
        create_document("doc-1", "primeiro.pdf"),
        create_document("doc-2", "segundo.pdf"),
    ]

    llm_service.generate.return_value = "Resposta com fontes [1] e [2]."

    response = pipeline.query("Compare os documentos.")

    assert response.retrieved_count == 2
    assert response.sources[0].reference_id == 1
    assert response.sources[0].filename == "primeiro.pdf"
    assert response.sources[0].page_number == 3

    assert response.sources[1].reference_id == 2
    assert response.sources[1].filename == "segundo.pdf"
    assert response.sources[1].page_number == 7


@pytest.mark.parametrize(
    ("question", "top_k"),
    [
        ("", 5),
        ("   ", 5),
        ("Pergunta válida", 0),
        ("Pergunta válida", -1),
    ],
)
def test_query_rejects_invalid_arguments(dependencies, question, top_k):
    pipeline = dependencies["pipeline"]

    with pytest.raises(ValueError):
        pipeline.query(question, top_k=top_k)


def test_generation_error_is_propagated(dependencies):
    pipeline = dependencies["pipeline"]
    retrieval_service = dependencies["retrieval_service"]
    document_repository = dependencies["document_repository"]
    llm_service = dependencies["llm_service"]

    chunk = create_chunk(1, "doc-1", 1, 0, "Trecho documental.")

    retrieval_service.retrieve.return_value = [
        Mock(chunk=chunk, score=0.90)
    ]
    document_repository.get_by_id.return_value = create_document(
        "doc-1", "manual.pdf"
    )
    llm_service.generate.side_effect = RuntimeError("Erro simulado")

    with pytest.raises(RuntimeError, match="Erro simulado"):
        pipeline.query("Pergunta válida")


def test_missing_document_uses_fallback_filename(dependencies):
    pipeline = dependencies["pipeline"]
    retrieval_service = dependencies["retrieval_service"]
    document_repository = dependencies["document_repository"]

    chunk = create_chunk(1, "doc-inexistente", 4, 0, "Trecho recuperado.")

    retrieval_service.retrieve.return_value = [
        Mock(chunk=chunk, score=0.85)
    ]
    document_repository.get_by_id.return_value = None

    response = pipeline.query("Pergunta válida")

    assert response.sources[0].filename == (
        "Documento não encontrado (doc-inexistente)"
    )


def test_format_conversation_history():
    history = [
        {"role": "user", "content": "Qual é a função do componente?"},
        {"role": "assistant", "content": "Ele controla o processamento."},
        {"role": "user", "content": "Pode explicar melhor?"},
    ]

    formatted = RAGPipeline._format_conversation_history(history)

    assert "Usuário: Qual é a função do componente?" in formatted
    assert "Assistente: Ele controla o processamento." in formatted
    assert "Usuário: Pode explicar melhor?" in formatted


def test_format_empty_conversation_history():
    formatted = RAGPipeline._format_conversation_history([])

    assert formatted == "Nenhum histórico conversacional disponível."


def test_query_includes_conversation_history_in_prompt(dependencies):
    pipeline = dependencies["pipeline"]
    retrieval_service = dependencies["retrieval_service"]
    document_repository = dependencies["document_repository"]
    llm_service = dependencies["llm_service"]

    chunk = create_chunk(
        1,
        "doc-1",
        1,
        0,
        "O componente possui comunicação serial.",
    )

    retrieval_service.retrieve.return_value = [
        Mock(chunk=chunk, score=0.90)
    ]
    document_repository.get_by_id.return_value = create_document(
        "doc-1", "manual.pdf"
    )
    llm_service.generate.return_value = "Resposta de teste."

    history = [
        {"role": "user", "content": "Estou estudando comunicação serial."},
        {"role": "assistant", "content": "Podemos estudar esse assunto."},
    ]

    pipeline.query(
        "Quais são as características?",
        conversation_history=history,
    )

    prompt = llm_service.generate.call_args.kwargs["prompt"]

    assert "HISTÓRICO CONVERSACIONAL:" in prompt
    assert "Usuário: Estou estudando comunicação serial." in prompt
    assert "Assistente: Podemos estudar esse assunto." in prompt
    assert "PERGUNTA ATUAL:" in prompt
    assert "Quais são as características?" in prompt


@pytest.mark.parametrize("history", [None, []])
def test_query_accepts_empty_or_missing_history(dependencies, history):
    pipeline = dependencies["pipeline"]
    retrieval_service = dependencies["retrieval_service"]
    document_repository = dependencies["document_repository"]
    llm_service = dependencies["llm_service"]

    chunk = create_chunk(1, "doc-1", 1, 0, "Trecho documental.")

    retrieval_service.retrieve.return_value = [
        Mock(chunk=chunk, score=0.90)
    ]
    document_repository.get_by_id.return_value = create_document(
        "doc-1", "manual.pdf"
    )
    llm_service.generate.return_value = "Resposta de teste."

    pipeline.query(
        "Pergunta válida",
        conversation_history=history,
    )

    prompt = llm_service.generate.call_args.kwargs["prompt"]

    assert "Nenhum histórico conversacional disponível." in prompt


def test_query_rejects_non_list_conversation_history(dependencies):
    pipeline = dependencies["pipeline"]

    with pytest.raises(TypeError, match="deve ser uma lista"):
        pipeline.query(
            "Pergunta válida",
            conversation_history="histórico inválido",
        )


@pytest.mark.parametrize(
    "history",
    [
        [{"role": "system", "content": "Mensagem inválida."}],
        [{"role": "user", "content": ""}],
        [{"role": "assistant", "content": "   "}],
        [{"role": "user"}],
        [{"content": "Mensagem sem papel."}],
        ["mensagem inválida"],
        [None],
    ],
)
def test_query_rejects_invalid_conversation_history(dependencies, history):
    pipeline = dependencies["pipeline"]

    with pytest.raises(ValueError, match="histórico conversacional é inválido"):
        pipeline.query(
            "Pergunta válida",
            conversation_history=history,
        )


def test_query_limits_conversation_history(dependencies):
    pipeline = dependencies["pipeline"]
    retrieval_service = dependencies["retrieval_service"]
    document_repository = dependencies["document_repository"]
    llm_service = dependencies["llm_service"]

    chunk = create_chunk(1, "doc-1", 1, 0, "Trecho documental.")

    retrieval_service.retrieve.return_value = [
        Mock(chunk=chunk, score=0.90)
    ]
    document_repository.get_by_id.return_value = create_document(
        "doc-1", "manual.pdf"
    )
    llm_service.generate.return_value = "Resposta de teste."

    history = [
        {"role": "user", "content": f"Mensagem {i}"}
        for i in range(15)
    ]

    pipeline.query(
        "Pergunta atual",
        conversation_history=history,
    )

    prompt = llm_service.generate.call_args.kwargs["prompt"]

    assert "Mensagem 0" not in prompt
    assert "Mensagem 4" not in prompt
    assert "Mensagem 5" in prompt
    assert "Mensagem 14" in prompt


def test_query_preserves_chronological_history_order(dependencies):
    pipeline = dependencies["pipeline"]
    retrieval_service = dependencies["retrieval_service"]
    document_repository = dependencies["document_repository"]
    llm_service = dependencies["llm_service"]

    chunk = create_chunk(1, "doc-1", 1, 0, "Trecho documental.")

    retrieval_service.retrieve.return_value = [
        Mock(chunk=chunk, score=0.90)
    ]
    document_repository.get_by_id.return_value = create_document(
        "doc-1", "manual.pdf"
    )
    llm_service.generate.return_value = "Resposta de teste."

    history = [
        {"role": "user", "content": "Primeira mensagem"},
        {"role": "assistant", "content": "Segunda mensagem"},
        {"role": "user", "content": "Terceira mensagem"},
    ]

    pipeline.query(
        "Pergunta atual",
        conversation_history=history,
    )

    prompt = llm_service.generate.call_args.kwargs["prompt"]

    first = prompt.index("Primeira mensagem")
    second = prompt.index("Segunda mensagem")
    third = prompt.index("Terceira mensagem")

    assert first < second < third
