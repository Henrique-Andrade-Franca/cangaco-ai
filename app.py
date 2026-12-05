
import streamlit as st

from frontend.pages import (
    assistant,
    components,
    home,
    knowledge_base,
)

st.set_page_config(
    page_title="Cangaço AI",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = {
    "Início": home,
    "Assistente": assistant,
    "Base de conhecimento": knowledge_base,
    "Componentes": components,
}

with st.sidebar:
    st.title("🚀 Cangaço AI")
    st.caption("Assistente técnico do projeto")
    st.divider()

    selected_page = st.radio(
        "Navegação",
        options=list(PAGES.keys()),
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("Versão 0.1.0")

PAGES[selected_page].render()
