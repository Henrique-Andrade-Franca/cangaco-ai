from components.models import Offer


def group_offers(offers: list[Offer]) -> list[list[Offer]]:
    groups: dict[tuple[str, str], list[Offer]] = {}

    for offer in offers:
        product = offer.product
        key = (
            product.manufacturer.strip().casefold(),
            product.part_number.strip().casefold(),
        )
        groups.setdefault(key, []).append(offer)

    return list(groups.values())