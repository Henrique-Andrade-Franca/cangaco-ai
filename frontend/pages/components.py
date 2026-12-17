
import streamlit as st

from components.offer_service import get_local_offers, search_offers
from frontend.components import render_info_card, render_page_header
from frontend.component_results import render_offer_groups


def render() -> None:
    render_page_header(
        title="Catálogo de componentes",
        description=(
            "Consulte o cadastro de componentes eletrônicos, "
            "suas referências documentais e informações comerciais."
        ),
        icon="🔎",
    )

    try:
        offers = get_local_offers()
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
        st.error(
            "Não foi possível carregar o catálogo. "
            "Verifique o arquivo components/data/offers.json."
        )
        return

    st.subheader("Consulta ao catálogo")

    st.caption(
        "Pesquise componentes cadastrados por nome, fabricante, "
        "código ou categoria."
    )

    query = st.text_input(
        "Pesquisar componente",
        placeholder="Ex.: fabricante, modelo ou código",
        key="component-search-query",
    )

    filtered_offers = search_offers(offers, query)

    st.divider()

    if not offers:
        st.info(
            "O catálogo ainda não possui registros. "
            "Os componentes cadastrados serão exibidos aqui."
        )

    elif not filtered_offers:
        st.info(
            "Nenhum registro foi encontrado para a pesquisa informada."
        )

    else:
        st.subheader("Componentes cadastrados")

        st.caption(
            f"{len(filtered_offers)} registro(s) encontrado(s)."
        )

        render_offer_groups(filtered_offers)

    st.divider()
    st.subheader("Informações disponíveis")

    catalog_col, documentation_col = st.columns(2)
    supplier_col, history_col = st.columns(2)

    with catalog_col:
        render_info_card(
            title="Identificação",
            description=(
                "Fabricante, modelo, código e categoria "
                "dos componentes cadastrados."
            ),
            icon="🔍",
        )

    with documentation_col:
        render_info_card(
            title="Documentação",
            description=(
                "Datasheets, manuais e referências documentais "
                "associadas aos registros."
            ),
            icon="📋",
        )

    with supplier_col:
        render_info_card(
            title="Fornecedores",
            description=(
                "Identificação das lojas, endereços, contatos "
                "e informações comerciais registradas."
            ),
            icon="🏪",
        )

    with history_col:
        render_info_card(
            title="Histórico comercial",
            description=(
                "Registro de preços, disponibilidade e datas "
                "das consultas realizadas."
            ),
            icon="📊",
        )
