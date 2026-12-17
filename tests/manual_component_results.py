from pathlib import Path

import streamlit as st

from components.offer_service import search_offers
from components.repository import load_offers
from frontend.component_results import render_offer


st.title("Teste dos resultados de componentes")
st.warning("Dados fictícios — apenas para validação visual.")

fixture_path = Path(__file__).resolve().parent / "fixtures" / "offers.json"
offers = load_offers(fixture_path)

query = st.text_input(
    "Nome ou código do componente",
    placeholder="Ex.: memória ou TESTE-001",
)

results = search_offers(offers, query)
st.caption(f"{len(results)} de {len(offers)} oferta(s) encontrada(s).")

if not results:
    st.warning("Nenhuma oferta corresponde à pesquisa.")
else:
    for offer in results:
        render_offer(offer)