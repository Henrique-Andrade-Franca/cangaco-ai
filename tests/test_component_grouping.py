import unittest
from dataclasses import replace
from pathlib import Path

from components.grouping import group_offers
from components.repository import load_offers


class TestOfferGrouping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "fixtures" / "offers.json"
        cls.offer = load_offers(path)[0]

    def test_same_product_in_different_stores(self):
        other_store = replace(self.offer.store, name="Outra loja fictícia")
        other_offer = replace(self.offer, store=other_store)

        self.assertEqual(
            group_offers([self.offer, other_offer]),
            [[self.offer, other_offer]],
        )

    def test_different_part_numbers_stay_separate(self):
        other_product = replace(self.offer.product, part_number="TESTE-002")
        other_offer = replace(self.offer, product=other_product)

        self.assertEqual(
            group_offers([self.offer, other_offer]),
            [[self.offer], [other_offer]],
        )

    def test_different_manufacturers_stay_separate(self):
        other_product = replace(
            self.offer.product, manufacturer="Outro fabricante fictício"
        )
        other_offer = replace(self.offer, product=other_product)

        self.assertEqual(len(group_offers([self.offer, other_offer])), 2)

    def test_empty_list(self):
        self.assertEqual(group_offers([]), [])

    def test_grouping_ignores_case_and_outer_spaces(self):
        other_product = replace(
            self.offer.product,
            manufacturer=f" {self.offer.product.manufacturer.upper()} ",
            part_number=f" {self.offer.product.part_number.lower()} ",
        )
        other_offer = replace(self.offer, product=other_product)

        self.assertEqual(
            group_offers([self.offer, other_offer]),
            [[self.offer, other_offer]],
        )


if __name__ == "__main__":
    unittest.main()