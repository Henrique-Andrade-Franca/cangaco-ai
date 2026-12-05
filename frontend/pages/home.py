
import streamlit as st


def render() -> None:
    st.title("Cangaço AI")
    st.subheader("Assistente técnico do projeto Cangaço no Espaço")

    st.write(
        """
        Plataforma de apoio à pesquisa, consulta técnica e desenvolvimento
        de projetos educacionais em eletrônica.
        """
    )

    st.divider()

    st.markdown("### Bem-vindo!")

    st.write(
        """
        Utilize a navegação lateral para acessar as funcionalidades
        da plataforma.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### Assistente")
        st.write("Interaja com o assistente técnico de IA.")

    with col2:
        st.markdown("#### Base de conhecimento")
        st.write("Consulte documentos técnicos e datasheets.")

    with col3:
        st.markdown("#### Componentes")
        st.write("Pesquise e consulte informações sobre componentes.")
