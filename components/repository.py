
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from components.models import Offer, Product, Store


def load_offers(path: str | Path) -> list[Offer]:
    with Path(path).open(encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("O JSON deve conter uma lista de ofertas.")

    offers = []

    for record in records:
        product_data = record["product"]

        documents = product_data.get("documents", [])

        if not isinstance(documents, list):
            raise ValueError("A lista de documentos deve ser válida.")

        product = Product(
            manufacturer=product_data["manufacturer"],
            part_number=product_data["part_number"],
            category=product_data["category"],
            description=product_data.get("description", ""),
            documents=tuple(documents),
        )

        store = Store(**record["store"])
        price = record.get("unit_price")

        offers.append(
            Offer(
                product=product,
                store=store,
                unit_price=Decimal(str(price)) if price is not None else None,
                available_quantity=record.get("available_quantity"),
                checked_at=datetime.fromisoformat(record["checked_at"]),
                source=record["source"],
                payment_condition=record.get(
                    "payment_condition", "Não informada"
                ),
            )
        )

    return offers
