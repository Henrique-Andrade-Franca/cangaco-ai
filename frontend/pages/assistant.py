import streamlit as st

from frontend.components import render_page_header


def render() -> None:
    render_page_header(
        title="Assistente de IA",
        description="Assistente técnico do projeto Cangaço no Espaço.",
        icon="🤖",
    )

    st.info("O assistente técnico será implementado em uma etapa futura.")