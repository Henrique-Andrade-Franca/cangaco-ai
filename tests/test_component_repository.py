
import unittest
from decimal import Decimal
from pathlib import Path

from components.repository import load_offers


class TestOfferRepository(unittest.TestCase):

    def test_load_offers(self):
        path = Path(__file__).parent / "fixtures" / "offers.json"
        offers = load_offers(path)

        self.assertEqual(len(offers), 1)

        offer = offers[0]

        self.assertEqual(offer.product.part_number, "TESTE-001")
        self.assertEqual(offer.product.manufacturer, "Fabricante fictício")
        self.assertEqual(offer.product.category, "Memória RAM")
        self.assertEqual(
            offer.product.description,
            "Registro fictício para testes de interface e pesquisa.",
        )
        self.assertEqual(
            offer.product.documents,
            ("https://example.com/teste-001",),
        )

        self.assertEqual(offer.unit_price, Decimal("249.90"))
        self.assertEqual(offer.available_quantity, 3)

        self.assertEqual(offer.store.name, "Loja fictícia")
        self.assertEqual(offer.store.city, "João Pessoa")
        self.assertEqual(offer.store.state, "PB")

    def test_rejects_non_list_json(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid.json"
            path.write_text('{"product": {}}', encoding="utf-8")

            with self.assertRaises(ValueError):
                load_offers(path)

    def test_rejects_invalid_documents(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid.json"
            path.write_text(
                '[{"product": {"documents": "documento inválido"}}]',
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                load_offers(path)