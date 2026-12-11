from dataclasses import dataclass

from ai.llm_service import LLMService
from database.repositories.document_repository import DocumentRepository
from rag.retrieval import RetrievalService


@dataclass(frozen=True)
class SourceReference:
    """Representa a origem de um trecho utilizado na resposta."""

    reference_id: int
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    score: float


@dataclass(frozen=True)
class RAGResponse:
    """Representa uma resposta gerada com recuperação documental."""

    answer: str
    sources: tuple[SourceReference, ...]
    retrieved_count: int


class RAGPipeline:
    """Coordena a recuperação documental e a geração de respostas."""

    MAX_CONVERSATION_HISTORY_MESSAGES = 10

    SYSTEM_PROMPT = """
Você é o assistente técnico do projeto Cangaço AI.

Sua função é responder perguntas utilizando o contexto documental
fornecido e seus conhecimentos gerais apenas quando isso for
explicitamente adequado à pergunta.

Regras:

1. Priorize as informações presentes no contexto documental.
2. Não invente informações, especificações ou referências.
3. Quando o contexto não for suficiente para responder, informe
   claramente essa limitação.
4. Diferencie informações encontradas nos documentos de explicações
   complementares baseadas em conhecimento geral.
5. Quando utilizar informações do contexto, identifique as fontes
   correspondentes utilizando os identificadores [1], [2], etc.
6. Utilize somente identificadores de fontes efetivamente fornecidos.
7. Não atribua aos documentos informações que não estejam presentes
   nos respectivos trechos.
8. Responda em português brasileiro, com linguagem técnica e didática.
9. Quando houver divergência entre fontes, apresente a divergência
   sem escolher arbitrariamente uma delas.
10. Não transforme informações conceituais em instruções operacionais
    para atividades que possam causar danos.
"""

    NO_CONTEXT_MESSAGE = (
        "Não foram encontrados documentos relevantes na base de "
        "conhecimento para responder a esta pergunta."
    )

    def __init__(
        self,
        retrieval_service: RetrievalService,
        llm_service: LLMService,
        document_repository: DocumentRepository,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service
        self.document_repository = document_repository

    @staticmethod
    def _format_conversation_history(
        conversation_history: list[dict[str, str]],
    ) -> str:
        """Formata o histórico conversacional para inclusão no prompt."""

        if not conversation_history:
            return "Nenhum histórico conversacional disponível."

        history_sections = []

        for message in conversation_history:
            role = message["role"]
            content = message["content"]

            if role == "user":
                speaker = "Usuário"
            elif role == "assistant":
                speaker = "Assistente"
            else:
                continue

            history_sections.append(f"{speaker}: {content}")

        return "\n\n".join(history_sections)

    def query(
            self,
            question: str,
            top_k: int = 5,
            conversation_history: list[dict[str, str]] | None = None,
    ) -> RAGResponse:
        """Recupera documentos e gera uma resposta fundamentada."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("A pergunta não pode estar vazia.")

        if top_k <= 0:
            raise ValueError("top_k deve ser positivo.")

        if conversation_history is None:
            conversation_history = []

        if not isinstance(conversation_history, list):
            raise TypeError("O histórico conversacional deve ser uma lista.")

        for message in conversation_history:
            if (
                    not isinstance(message, dict)
                    or message.get("role") not in {"user", "assistant"}
                    or not isinstance(message.get("content"), str)
                    or not message["content"].strip()
            ):
                raise ValueError("O histórico conversacional é inválido.")

        conversation_history = conversation_history[
            -self.MAX_CONVERSATION_HISTORY_MESSAGES:
        ]

        retrieval_results = self.retrieval_service.retrieve(
            query=question.strip(),
            top_k=top_k,
        )

        if not retrieval_results:
            return RAGResponse(
                answer=self.NO_CONTEXT_MESSAGE,
                sources=(),
                retrieved_count=0,
            )

        document_cache = {}
        sources = []
        context_sections = []

        for reference_id, result in enumerate(retrieval_results, start=1):
            chunk = result.chunk

            if chunk.document_id not in document_cache:
                document_cache[chunk.document_id] = (
                    self.document_repository.get_by_id(chunk.document_id)
                )

            document = document_cache[chunk.document_id]

            filename = (
                document.filename
                if document is not None
                else f"Documento não encontrado ({chunk.document_id})"
            )

            source = SourceReference(
                reference_id=reference_id,
                document_id=chunk.document_id,
                filename=filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                score=result.score,
            )

            sources.append(source)

            context_sections.append(
                "\n".join([
                    f"[{reference_id}]",
                    f"Documento: {filename}",
                    f"Página: {chunk.page_number}",
                    f"Trecho:\n{chunk.text}",
                ])
            )

        context = "\n\n---\n\n".join(context_sections)

        history = self._format_conversation_history(
            conversation_history
        )

        prompt = f"""
        Utilize o histórico conversacional para compreender o contexto
        e a continuidade da pergunta atual.

        O histórico serve exclusivamente para contextualização.
        Priorize as informações presentes no contexto documental
        ao formular respostas técnicas.

        HISTÓRICO CONVERSACIONAL:
        {history}

        PERGUNTA ATUAL:
        {question.strip()}

        CONTEXTO DOCUMENTAL:
        {context}

        Se as informações documentais não forem suficientes, deixe isso
        explícito. Não complete lacunas com informações inventadas.

        Apresente as referências no formato [1], [2], etc., conforme
        os identificadores dos trechos fornecidos.
        """

        answer = self.llm_service.generate(
            prompt=prompt,
            system_prompt=self.SYSTEM_PROMPT,
        )

        return RAGResponse(
            answer=answer,
            sources=tuple(sources),
            retrieved_count=len(sources),
        )
