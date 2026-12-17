
from decimal import Decimal
from urllib.parse import urlparse

import streamlit as st

from components.grouping import group_offers
from components.models import Offer


def format_price(price: Decimal | None) -> str:
    if price is None:
        return "Não informado"

    formatted = f"{price:,.2f}"
    return "R$ " + formatted.translate(str.maketrans(",.", ".,"))


def is_valid_http_url(url: str) -> bool:
    try:
        parsed = urlparse(url)

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
        )
    except ValueError:
        return False


def render_offer(offer: Offer) -> None:
    product = offer.product
    store = offer.store

    with st.container(border=True):
        st.subheader(f"{product.manufacturer} — {product.part_number}")
        st.caption(product.category)

        if product.description:
            st.write(product.description)

        st.markdown(
            f"**Preço registrado na consulta:** "
            f"{format_price(offer.unit_price)}"
        )

        quantity = offer.available_quantity
        st.write(
            "Disponibilidade informada:",
            quantity if quantity is not None else "Não informado",
        )

        st.write("Condição de pagamento:", offer.payment_condition)

        if product.documents:
            with st.expander("Documentação e referências"):
                for index, document in enumerate(product.documents, start=1):
                    if is_valid_http_url(document):
                        st.link_button(
                            f"Consultar documento {index}",
                            document,
                        )
                    else:
                        st.caption(
                            f"Referência {index}: endereço não reconhecido."
                        )

        st.markdown(f"**Fornecedor:** {store.name}")
        st.write(f"{store.address} — {store.city}, {store.state}")

        if store.contact:
            st.write("Contato:", store.contact)

        if store.opening_hours:
            with st.expander("Horário de funcionamento"):
                for days, hours in store.opening_hours.items():
                    st.write(f"{days}: {hours}")

        st.caption(
            f"Fonte: {offer.source} · "
            f"Consultado em {offer.checked_at:%d/%m/%Y às %H:%M %z}"
        )


def render_offer_groups(offers: list[Offer]) -> None:
    for group in group_offers(offers):
        product = group[0].product

        st.subheader(f"{product.manufacturer} — {product.part_number}")
        st.caption(f"{product.category} · {len(group)} registro(s)")

        for offer in group:
            render_offer(offer)
