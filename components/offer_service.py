from pathlib import Path
import unicodedata

from components.models import Offer
from components.repository import load_offers


OFFERS_PATH = Path(__file__).resolve().parent / "data" / "offers.json"


def get_local_offers() -> list[Offer]:
    return load_offers(OFFERS_PATH)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def search_offers(offers: list[Offer], query: str) -> list[Offer]:
    terms = _normalize(query).split()
    if not terms:
        return list(offers)

    results = []

    for offer in offers:
        product = offer.product
        searchable = _normalize(
            f"{product.manufacturer} {product.part_number} "
            f"{product.category} {product.description}"
        )

        if all(term in searchable for term in terms):
            results.append(offer)

    return results