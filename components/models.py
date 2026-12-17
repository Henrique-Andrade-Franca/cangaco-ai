
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class Product:
    manufacturer: str
    part_number: str
    category: str
    description: str
    documents: tuple[str, ...]


@dataclass(frozen=True)
class Store:
    name: str
    address: str
    city: str
    state: str
    opening_hours: dict[str, str]
    contact: str | None = None


@dataclass(frozen=True)
class Offer:
    product: Product
    store: Store
    unit_price: Decimal | None
    available_quantity: int | None
    checked_at: datetime
    source: str
    payment_condition: str = "Não informada"
