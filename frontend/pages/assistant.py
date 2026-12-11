import streamlit as st

from core.exceptions import ConfigurationError, ProviderError
from frontend.components import render_page_header
from frontend.services import get_rag_pipeline


def render() -> None:
    render_page_header(
        title="Assistente de IA",
        description="Assistente técnico do projeto Cangaço no Espaço.",
        icon="🤖",
    )

    # Inicializa o histórico da conversa.
    if "assistant_messages" not in st.session_state:
        st.session_state.assistant_messages = []

    if st.button("Nova conversa", icon=":material/add_comment:"):
        st.session_state.assistant_messages = []
        st.rerun()

    # Exibe o histórico existente.
    for message in st.session_state.assistant_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("Fontes consultadas"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**[{source.reference_id}] "
                            f"{source.filename}**"
                        )
                        st.caption(
                            f"Página: {source.page_number} | "
                            f"Trecho: {source.chunk_index} | "
                            f"Similaridade: {source.score:.4f}"
                        )

    # Campo de entrada da pergunta.
    question = st.chat_input(
        "Digite sua pergunta técnica..."
    )

    if not question:
        return

    # Registra e exibe a pergunta do usuário.
    st.session_state.assistant_messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Processa a pergunta utilizando o pipeline RAG.
    with st.chat_message("assistant"), st.spinner(
            "Consultando a base de conhecimento..."
    ):
        try:
            pipeline = get_rag_pipeline()

            conversation_history = (
                st.session_state.assistant_messages[:-1]
            )

            response = pipeline.query(
                question=question,
                conversation_history=conversation_history,
            )

            st.markdown(response.answer)

            if response.sources:
                with st.expander("Fontes consultadas"):
                    for source in response.sources:
                        st.markdown(
                            f"**[{source.reference_id}] "
                            f"{source.filename}**"
                        )
                        st.caption(
                            f"Página: {source.page_number} | "
                            f"Trecho: {source.chunk_index} | "
                            f"Similaridade: {source.score:.4f}"
                        )

            st.session_state.assistant_messages.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "sources": response.sources,
                }
            )

        except ConfigurationError:
            error_message = (
                "O provedor de IA não está configurado. "
                "Verifique a chave de API do Gemini no arquivo "
                "`.env`."
            )
            st.error(error_message)

        except ProviderError:
            error_message = (
                "Não foi possível gerar a resposta utilizando "
                "o provedor de IA. Verifique sua conexão e "
                "a configuração do Gemini."
            )
            st.error(error_message)