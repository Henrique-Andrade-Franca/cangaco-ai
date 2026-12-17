from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
LOGO_PATH = PROJECT_ROOT / "frontend" / "assets" / "logo.jpg"
CSS_PATH = PROJECT_ROOT / "frontend" / "styles" / "style.css"


st.set_page_config(
    page_title="Cangaço AI",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Carrega a identidade visual global.
if CSS_PATH.exists():
    css = CSS_PATH.read_text(encoding="utf-8")
    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True,
    )


# Importa as páginas após a configuração inicial do Streamlit.
from frontend.pages import (
    assistant,
    components,
    home,
    knowledge_base,
)

PAGES = {
    "Início": home,
    "Assistente": assistant,
    "Base de conhecimento": knowledge_base,
    "Componentes": components,
}


with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=120)

    st.title("Cangaço AI")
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