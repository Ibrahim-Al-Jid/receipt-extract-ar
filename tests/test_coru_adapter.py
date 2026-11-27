import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract.coru_adapter import line_items_from_ie_rows


class TestCoruAdapter(unittest.TestCase):
    """SYNTHETIC rows in the publisher's IE format (schema verified against
    the real IE/train.csv header on 2026-11-28; values invented for tests)."""

    ROWS = [
        {"Item_Name": "synthetic item a", "class": "X", "Brand": "b",
         "Weight": "", "Number of units": "2", "Size of units": "",
         "Price": "4.95", "T.Price": "9.9", "Pack": "", "Unit": ""},
        {"Item_Name": "synthetic item b", "class": "Y", "Brand": "",
         "Weight": "", "Number of units": "1", "Size of units": "",
         "Price": "", "T.Price": "", "Pack": "", "Unit": ""},
    ]

    def test_prefers_total_price(self):
        items = line_items_from_ie_rows(self.ROWS)
        self.assertEqual(items[0].name, "synthetic item a")
        self.assertEqual(items[0].qty, 2.0)
        self.assertEqual(items[0].price, 9.9)

    def test_falls_back_to_unit_price_and_handles_empty(self):
        rows = [dict(self.ROWS[0], **{"T.Price": ""})]
        self.assertEqual(line_items_from_ie_rows(rows)[0].price, 4.95)
        items = line_items_from_ie_rows(self.ROWS)
        self.assertIsNone(items[1].price)


if __name__ == "__main__":
    unittest.main()
