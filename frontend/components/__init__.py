import streamlit as st


def render_page_header(
    title: str,
    description: str,
    icon: str | None = None,
) -> None:
    """
    Renderiza o cabeçalho padronizado de uma página.
    """

    heading = f"{icon} {title}" if icon else title

    with st.container(key="page-header"):
        st.title(heading)
        st.caption(description)


def render_info_card(
    title: str,
    description: str,
    icon: str | None = None,
) -> None:
    """
    Renderiza um card informativo padronizado.
    """

    heading = f"{icon} {title}" if icon else title

    with st.container(border=True):
        st.markdown(f"#### {heading}")
        st.write(description)