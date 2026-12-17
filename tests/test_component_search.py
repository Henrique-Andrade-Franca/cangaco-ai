import unittest
from pathlib import Path

from components.offer_service import search_offers
from components.repository import load_offers


class TestOfferSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "fixtures" / "offers.json"
        cls.offers = load_offers(path)

    def test_search_ignores_accents_and_case(self):
        self.assertEqual(
            search_offers(self.offers, "MEMORIA"),
            self.offers,
        )

    def test_search_by_part_number(self):
        self.assertEqual(
            search_offers(self.offers, "teste-001"),
            self.offers,
        )

    def test_search_requires_all_terms(self):
        self.assertEqual(
            search_offers(self.offers, "RAM inexistente"),
            [],
        )

    def test_empty_query_returns_all_offers(self):
        self.assertEqual(search_offers(self.offers, "   "), self.offers)

    def test_search_by_description(self):
        self.assertEqual(
            search_offers(self.offers, "interface"),
            self.offers,
        )

if __name__ == "__main__":
    unittest.main()