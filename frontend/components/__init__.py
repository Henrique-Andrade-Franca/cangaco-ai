
import streamlit as st


def render_page_header(
    title: str,
    description: str,
    icon: str | None = None,
) -> None:
    heading = f"{icon} {title}" if icon else title

    st.title(heading)
    st.caption(description)
    st.divider()


def render_info_card(
    title: str,
    description: str,
    icon: str | None = None,
) -> None:
    heading = f"{icon} {title}" if icon else title

    with st.container(border=True):
        st.markdown(f"#### {heading}")
        st.write(description)
