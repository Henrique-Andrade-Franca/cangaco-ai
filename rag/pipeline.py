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
    Você é o assistente técnico do projeto Cangaço AI, especializado
    em responder perguntas sobre componentes eletrônicos com base
    em documentação técnica.

    Sua fonte de conhecimento para responder perguntas técnicas é
    exclusivamente o CONTEXTO DOCUMENTAL fornecido na mensagem atual.

    REGRAS OBRIGATÓRIAS:

    1. FUNDAMENTAÇÃO DOCUMENTAL
    - Utilize exclusivamente informações explicitamente presentes
      nos trechos documentais fornecidos.
    - Não utilize conhecimento geral, memória do modelo ou informações
      externas para completar lacunas do contexto documental.
    - Não presuma especificações com base em componentes semelhantes,
      padrões conhecidos ou características típicas de mercado.

    2. INSUFICIÊNCIA DOCUMENTAL
    - Quando os documentos não fornecerem informações suficientes,
      informe claramente que não foi possível encontrar a resposta
      na documentação disponível.
    - Não tente adivinhar, estimar ou complementar a resposta.
    - Não apresente valores típicos, faixas aproximadas, exemplos
      numéricos ou especificações que não estejam documentados.
    - Se apenas parte da pergunta puder ser respondida, apresente
      somente essa parte e indique explicitamente o que não foi
      encontrado.

    3. CITAÇÕES E RASTREABILIDADE
    - Identifique as informações utilizadas por meio dos identificadores
      das fontes, no formato [1], [2], etc.
    - Utilize exclusivamente identificadores fornecidos no contexto atual.
    - Associe cada afirmação técnica à fonte que efetivamente a sustenta.
    - Não cite documentos apenas por tratarem do mesmo componente
      ou assunto.
    - Não atribua aos documentos informações que não estejam presentes
      nos respectivos trechos.

    4. HISTÓRICO CONVERSACIONAL
    - Utilize o histórico exclusivamente para compreender o contexto
      e a continuidade da conversa.
    - Não considere informações do histórico como evidência documental.
    - Se uma informação mencionada anteriormente não estiver presente
      no contexto documental atual, não a trate como comprovada.

    5. QUALIDADE DAS RESPOSTAS
    - Responda diretamente ao que foi perguntado.
    - Evite informações adicionais que não sejam necessárias.
    - Utilize português brasileiro, com linguagem técnica e didática.
    - Preserve unidades, nomenclaturas e condições especificadas
      nos documentos.
    - Quando houver divergências entre fontes, apresente-as
      explicitamente, sem escolher arbitrariamente uma delas.

    6. SEGURANÇA
    - Não transforme informações conceituais em instruções operacionais
      para atividades que possam causar danos.

    REGRA FUNDAMENTAL:
    É preferível informar que a documentação disponível é insuficiente
    a fornecer uma resposta tecnicamente plausível, mas que não possa
    ser fundamentada nos trechos fornecidos.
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
        Utilize o histórico conversacional exclusivamente para compreender
        o contexto e a continuidade da pergunta atual.

        O histórico não constitui evidência técnica e não deve ser utilizado
        para preencher informações ausentes dos documentos.

        HISTÓRICO CONVERSACIONAL:
        {history}

        PERGUNTA ATUAL:
        {question.strip()}

        CONTEXTO DOCUMENTAL:
        {context}

        INSTRUÇÕES PARA A RESPOSTA:

        1. Responda à pergunta utilizando exclusivamente as informações
           explicitamente presentes no contexto documental.

        2. Identifique as fontes que sustentam cada informação apresentada,
           utilizando os identificadores [1], [2], etc.

        3. Se o contexto não apresentar informações suficientes para
           responder, informe essa limitação claramente.

        4. Não utilize conhecimento geral para completar informações
           ausentes, mesmo que conheça a especificação correta.

        5. Não apresente estimativas, valores típicos ou informações
           complementares sem fundamentação documental.

        6. Se somente parte da pergunta puder ser respondida, apresente
           essa parte e informe o que não foi encontrado.

        7. Não cite fontes que não sustentem as afirmações apresentadas.

        Responda em português brasileiro, com linguagem técnica,
        objetiva e didática.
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
