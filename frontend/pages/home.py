
import streamlit as st

from frontend.components import (
    render_info_card,
    render_page_header,
)


def render() -> None:
    render_page_header(
        title="Cangaço AI",
        description="Assistente técnico do projeto Cangaço no Espaço.",
        icon="🚀",
    )

    st.markdown(
        """
        Bem-vindo à plataforma de apoio à pesquisa, consulta técnica
        e desenvolvimento de projetos educacionais em eletrônica.
        """
    )

    st.subheader("Áreas da plataforma")

    col1, col2, col3 = st.columns(3)

    with col1:
        render_info_card(
            title="Assistente de IA",
            description="Interaja com o assistente técnico.",
            icon="🤖",
        )

    with col2:
        render_info_card(
            title="Base de conhecimento",
            description="Consulte documentos técnicos e datasheets.",
            icon="📚",
        )

    with col3:
        render_info_card(
            title="Componentes",
            description="Pesquise informações sobre componentes eletrônicos.",
            icon="🔧",
        )
