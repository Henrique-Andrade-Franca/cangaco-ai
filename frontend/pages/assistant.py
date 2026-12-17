
import streamlit as st
import streamlit.components.v1 as components

from core.exceptions import ConfigurationError, ProviderError
from frontend.components import render_page_header
from frontend.services import get_rag_pipeline


def render_sources(sources: list) -> None:
    """Renderiza as fontes utilizadas na geração da resposta."""

    if not sources:
        return

    with st.expander("Fontes consultadas"):
        for source in sources:
            st.markdown(
                f"**[{source.reference_id}] {source.filename}**"
            )
            st.caption(
                f"Página: {source.page_number} | "
                f"Trecho: {source.chunk_index} | "
                f"Similaridade: {source.score:.4f}"
            )


def render_message(message: dict) -> None:
    """Renderiza uma mensagem e suas respectivas fontes."""

    with st.chat_message(message["role"]):
        if message.get("is_error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])

        render_sources(message.get("sources"))

def scroll_to_bottom() -> None:
    """Rola a página até a interação mais recente."""

    if "assistant_scroll_counter" not in st.session_state:
        st.session_state.assistant_scroll_counter = 0

    st.session_state.assistant_scroll_counter += 1

    counter = st.session_state.assistant_scroll_counter

    components.html(
        f"""
        <script>
            const scrollVersion = {counter};

            setTimeout(() => {{
                const main = window.parent.document.querySelector(
                    '[data-testid="stMain"]'
                );

                if (main) {{
                    main.scrollTo({{
                        top: main.scrollHeight,
                        behavior: "smooth"
                    }});
                }}
            }}, 150);
        </script>
        """,
        height=0,
        width=0,
    )

def render() -> None:
    render_page_header(
        title="Assistente de IA",
        description=(
            "Assistente técnico do projeto Cangaço no Espaço."
        ),
        icon="🤖",
    )

    # Inicializa o histórico da conversa.
    if "assistant_messages" not in st.session_state:
        st.session_state.assistant_messages = []

    # Contêiner único para tod0 o historico
    # A altura fixa habilita a rolagem interna.
    # O autoscroll acompanha automaticamente novas mensagens.
    messages_container = st.container(
        key="assistant-messages",
        autoscroll=True,
    )

    # Renderiza as mensagens anteriores.
    with messages_container:
        for message in st.session_state.assistant_messages:
            render_message(message)

    # Compositor fixado ao rodapé.
    with st.bottom:
        with st.container(key="assistant-composer"):
            new_chat_col, input_col = st.columns(
                [1.25, 5],
                vertical_alignment="bottom",
            )

            with new_chat_col:
                if st.button(
                    "Nova conversa",
                    icon=":material/add_comment:",
                    key="new-assistant-conversation",
                    use_container_width=True,
                    help="Limpar o histórico da conversa atual",
                ):
                    st.session_state.assistant_messages = []
                    st.rerun()

            with input_col:
                question = st.chat_input(
                    "Digite sua pergunta técnica...",
                    key="assistant-chat-input",
                )

    if not question:
        return

    # Registra a pergunta do usuário.
    user_message = {
        "role": "user",
        "content": question,
    }

    st.session_state.assistant_messages.append(user_message)

    # Adiciona a pergunta ao mesmo contêiner do histórico.
    with messages_container:
        render_message(user_message)
        scroll_to_bottom()

        # Abre o bloco da IA antes de iniciar o processamento.
        with st.chat_message("assistant"):
            try:
                with st.spinner(
                    "Consultando a base de conhecimento..."
                ):
                    pipeline = get_rag_pipeline()

                    # Exclui a pergunta atual do histórico enviado
                    # como contexto, pois ela já é passada separadamente.
                    conversation_history = (
                        st.session_state.assistant_messages[:-1]
                    )

                    response = pipeline.query(
                        question=question,
                        conversation_history=conversation_history,
                    )

                # Apresenta a resposta.
                st.markdown(response.answer)

                # Apresenta as fontes consultadas.
                render_sources(response.sources)

                # Armazena a resposta no histórico.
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
                    "Verifique a chave de API do Gemini no arquivo `.env`."
                )

                st.error(error_message)

                st.session_state.assistant_messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "is_error": True,
                    }
                )

            except ProviderError:
                error_message = (
                    "Não foi possível gerar a resposta utilizando "
                    "o provedor de IA. Verifique sua conexão e "
                    "tente novamente."
                )

                st.error(error_message)

                st.session_state.assistant_messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "is_error": True,
                    }
                )

    scroll_to_bottom()
