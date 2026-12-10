
import streamlit as st

from ai.llm_service import LLMService
from ai.providers.gemini_provider import GeminiProvider
from database.connection import database
from database.document_persistence import DocumentPersistenceService
from database.repositories.chunk_repository import ChunkRepository
from database.repositories.document_repository import DocumentRepository
from documents.document_service import DocumentService
from rag.embeddings import EmbeddingService
from rag.pipeline import RAGPipeline
from rag.retrieval import RetrievalService
from rag.vector_index import VectorIndexService


@st.cache_resource(show_spinner=False)
def get_document_service() -> DocumentService:
    """
    Inicializa o banco de dados e retorna a instância
    compartilhada do serviço de documentos.
    """

    database.initialize()

    embedding_service = EmbeddingService()
    vector_index = VectorIndexService()
    document_repository = DocumentRepository()
    chunk_repository = ChunkRepository()
    persistence_service = DocumentPersistenceService(db=database)

    return DocumentService(
        embedding_service=embedding_service,
        vector_index=vector_index,
        document_repository=document_repository,
        chunk_repository=chunk_repository,
        persistence_service=persistence_service,
    )


@st.cache_resource(show_spinner=False)
def get_rag_pipeline() -> RAGPipeline:
    """
    Cria o pipeline RAG utilizando as dependências compartilhadas
    pelo serviço de documentos.
    """

    document_service = get_document_service()

    document_service.initialize_index()

    retrieval_service = RetrievalService(
        embedding_service=document_service.embedding_service,
        vector_index=document_service.vector_index,
        chunk_repository=document_service.chunk_repository,
    )

    llm_provider = GeminiProvider()
    llm_service = LLMService(provider=llm_provider)

    return RAGPipeline(
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        document_repository=document_service.document_repository,
    )
