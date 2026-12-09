
import streamlit as st

from database.connection import database
from documents.document_service import DocumentService


@st.cache_resource(show_spinner=False)
def get_document_service() -> DocumentService:
    """
    Inicializa o banco de dados e retorna a instância
    compartilhada do serviço de documentos.
    """

    database.initialize()

    return DocumentService()
