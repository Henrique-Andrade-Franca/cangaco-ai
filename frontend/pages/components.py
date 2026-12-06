import streamlit as st

from frontend.components import render_page_header


def render() -> None:
    render_page_header(
        title="Pesquisa de componentes",
        description="Consulta de informações técnicas sobre componentes eletrônicos.",
        icon="🔧",
    )

    st.info("A pesquisa de componentes será implementada futuramente.")