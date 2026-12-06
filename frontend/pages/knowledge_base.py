import streamlit as st

from frontend.components import render_page_header


def render() -> None:
    render_page_header(
        title="Base de conhecimento",
        description="Gerenciamento e consulta de documentos técnicos.",
        icon="📚",
    )

    st.info("O gerenciamento de documentos será implementado futuramente.")