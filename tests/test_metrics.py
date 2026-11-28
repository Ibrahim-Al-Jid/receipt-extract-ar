import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract.schema import Receipt, LineItem
from eval.metrics import field_scores


def gold_receipt():
    return Receipt(
        merchant="Koshary El Tahrir",
        date="2026-11-28",
        total=125.5,
        tax=15.5,
        currency="EGP",
        line_items=[LineItem("koshary large", 1, 60.0),
                    LineItem("rice pudding", 2, 32.75)],
    )


class TestFieldScores(unittest.TestCase):
    def test_perfect_prediction(self):
        g = gold_receipt()
        p = Receipt.from_dict(g.to_dict())
        s = field_scores([g], [p])
        for f in s.values():
            if f["n"] == 0:  # field absent from the gold fixture (e.g. receipt_no)
                continue
            self.assertEqual(f["exact"], 1.0)
            self.assertEqual(f["normalized"], 1.0)
            self.assertEqual(f["n"], 1)

    def test_normalization_recovers_nonexact(self):
        g = gold_receipt()
        p = Receipt(
            merchant="كشرى التحرير",      # different string: not exact, not normalized
            date="٢٨/١١/٢٠٢٦",            # Arabic-Indic date: normalized match
            total=125.5,
            tax=15.5,
            currency="ج.م",               # normalized to EGP
            line_items=[LineItem("Rice Pudding", 2.0, 32.75),
                        LineItem("Koshary Large", 1.0, 60.0)],  # reordered, case
        )
        s = field_scores([g], [p])
        self.assertEqual(s["date"]["exact"], 0.0)
        self.assertEqual(s["date"]["normalized"], 1.0)
        self.assertEqual(s["currency"]["normalized"], 1.0)
        self.assertEqual(s["line_items"]["normalized"], 1.0)
        self.assertEqual(s["merchant"]["normalized"], 0.0)

    def test_missing_prediction_is_wrong(self):
        g = gold_receipt()
        p = Receipt()
        s = field_scores([g], [p])
        for f in s.values():
            if f["n"] == 0:
                continue
            self.assertEqual(f["normalized"], 0.0)

    def test_gold_absent_field_skipped(self):
        g = Receipt(merchant="a")
        p = Receipt(merchant="a")
        s = field_scores([g], [p])
        self.assertIsNone(s["total"]["exact"])
        self.assertEqual(s["total"]["n"], 0)

    def test_alignment_check(self):
        with self.assertRaises(ValueError):
            field_scores([gold_receipt()], [])


if __name__ == "__main__":
    unittest.main()
