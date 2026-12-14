
import logging
import tempfile
from pathlib import Path

import streamlit as st

from core.exceptions import CangacoAIError
from frontend.components import render_page_header
from frontend.services import get_document_service

logger = logging.getLogger(__name__)


def render() -> None:
    render_page_header(
        title="Base de conhecimento",
        description="Gerenciamento e consulta de documentos técnicos.",
        icon="📚",
    )

    notice = st.session_state.pop("knowledge_base_notice", None)

    if notice:
        st.success(notice)

    document_service = get_document_service()

    st.subheader("Adicionar documento")

    st.write(
        "Envie um arquivo PDF para extração, processamento "
        "e indexação na base de conhecimento."
    )

    uploaded_file = st.file_uploader(
        "Selecione um documento PDF",
        type=["pdf"],
        accept_multiple_files=False,
        key="knowledge_base_uploader",
    )

    if uploaded_file is not None:
        st.caption(
            f"Arquivo selecionado: {uploaded_file.name} "
            f"({uploaded_file.size / 1024:.1f} KB)"
        )

        if st.button(
            "Adicionar à base de conhecimento",
            type="primary",
            disabled=uploaded_file.size == 0,
        ):
            safe_filename = Path(
                uploaded_file.name.replace("\\", "/")
            ).name

            if not safe_filename:
                st.error("Nome de arquivo inválido.")
            else:
                try:
                    with tempfile.TemporaryDirectory(
                        prefix="cangaco_ai_upload_"
                    ) as temporary_directory:
                        file_path = (
                            Path(temporary_directory) / safe_filename
                        )

                        file_path.write_bytes(uploaded_file.getvalue())

                        with st.spinner(
                            "Processando documento e gerando embeddings..."
                        ):
                            result = document_service.ingest(file_path)

                    st.success(
                        f"Documento '{result.document.filename}' "
                        "cadastrado com sucesso."
                    )

                    st.write(
                        f"**Páginas:** {result.document.page_count}"
                    )
                    st.write(
                        f"**Chunks gerados:** {result.chunk_count}"
                    )

                    if result.indexed:
                        st.success(
                            "Documento indexado no FAISS com sucesso."
                        )
                    else:
                        st.warning(
                            "O documento foi salvo no banco de dados, "
                            "mas não foi possível concluir sua indexação."
                        )

                        if result.indexing_error:
                            st.caption(
                                f"Detalhes técnicos: {result.indexing_error}"
                            )

                except CangacoAIError as exc:
                    st.error(str(exc))

                except Exception:
                    logger.exception(
                        "Erro inesperado durante o upload de um documento."
                    )
                    st.error(
                        "Ocorreu um erro inesperado ao processar "
                        "o documento. Consulte os registros da aplicação."
                    )

    st.divider()

    st.subheader("Documentos cadastrados")

    try:
        documents = document_service.list_documents()

        if not documents:
            st.info("Ainda não existem documentos cadastrados.")

        else:
            document_data = [
                {
                    "Nome": document.filename,
                    "Páginas": document.page_count,
                    "Tamanho (KB)": round(
                        document.file_size / 1024, 1
                    ),
                    "Data de cadastro": document.created_at,
                    "ID": document.id,
                }
                for document in documents
            ]

            st.caption(
                f"Total de documentos cadastrados: {len(documents)}"
            )

            st.dataframe(
                document_data,
                width="stretch",
                hide_index=True,
            )

            st.divider()

            st.subheader("Remover documento")

            document_options = {
                document.id: (
                    f"{document.filename} "
                    f"({document.id[:8]})"
                )
                for document in documents
            }

            selected_document_id = st.selectbox(
                "Selecione o documento que deseja remover",
                options=list(document_options.keys()),
                format_func=lambda document_id: (
                    document_options[document_id]
                ),
                key="knowledge_base_delete_selection",
            )

            selected_document = next(
                document
                for document in documents
                if document.id == selected_document_id
            )

            st.warning(
                f"O documento selecionado é "
                f"**{selected_document.filename}**. "
                "A remoção excluirá também seus chunks e embeddings "
                "associados à base de conhecimento."
            )

            confirmation = st.checkbox(
                "Confirmo que desejo remover este documento.",
                key=f"confirm_delete_{selected_document_id}",
            )

            if st.button(
                "Remover documento",
                type="secondary",
                disabled=not confirmation,
                key="knowledge_base_delete_button",
            ):
                try:
                    with st.spinner("Removendo documento e sincronizando índice..."):
                        deleted = document_service.delete_document(
                            selected_document_id
                        )

                    if deleted:
                        st.session_state["knowledge_base_notice"] = (
                            f"Documento '{selected_document.filename}' "
                            "removido com sucesso."
                        )
                        st.rerun()

                    else:
                        st.warning(
                            "O documento não foi encontrado ou já foi removido."
                        )

                except CangacoAIError as exc:
                    st.error(str(exc))

                except Exception:
                    logger.exception(
                        "Erro inesperado durante a exclusão de um documento."
                    )
                    st.error(
                        "Não foi possível remover o documento. "
                        "Consulte os registros da aplicação."
                    )

    except CangacoAIError as exc:
        logger.exception(
            "Falha ao carregar documentos da base de conhecimento."
        )
        st.error(str(exc))

    except Exception:
        logger.exception(
            "Erro inesperado ao carregar documentos da base de conhecimento."
        )
        st.error(
            "Não foi possível carregar a lista de documentos. "
            "Consulte os registros da aplicação."
        )
