import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from components.offer_service import get_local_offers


class TestOfferService(unittest.TestCase):
    def test_returns_empty_list_when_no_offers_are_registered(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "offers.json"
            path.write_text("[]", encoding="utf-8")

            with patch("components.offer_service.OFFERS_PATH", path):
                self.assertEqual(get_local_offers(), [])


if __name__ == "__main__":
    unittest.main()