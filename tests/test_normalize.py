import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract.normalize import (
    normalize_text, normalize_amount, normalize_currency, normalize_date,
)


class TestNormalizeText(unittest.TestCase):
    def test_arabic_indic_digits(self):
        self.assertEqual(normalize_text("المجموع ١٢٣٤"), "المجموع 1234")

    def test_tatweel_and_whitespace(self):
        self.assertEqual(normalize_text("  كـشـرى   التحرير "), "كشرى التحرير")

    def test_casefold_latin(self):
        self.assertEqual(normalize_text("  KFC Egypt "), "kfc egypt")

    def test_none(self):
        self.assertEqual(normalize_text(None), "")


class TestNormalizeAmount(unittest.TestCase):
    def test_arabic_indic_with_arabic_decimal(self):
        self.assertEqual(normalize_amount("١٢٥٫٥٠"), 125.5)

    def test_comma_decimal(self):
        self.assertEqual(normalize_amount("125,50"), 125.5)

    def test_thousands(self):
        self.assertEqual(normalize_amount("1,234.50"), 1234.5)

    def test_currency_stripped(self):
        self.assertEqual(normalize_amount("125.50 ج.م"), 125.5)

    def test_garbage(self):
        self.assertIsNone(normalize_amount("abc"))
        self.assertIsNone(normalize_amount(None))
        self.assertIsNone(normalize_amount(""))


class TestNormalizeCurrency(unittest.TestCase):
    def test_egyptian_pound_spellings(self):
        for v in ["ج.م", "جنيه", "EGP", "L.E", "E£"]:
            self.assertEqual(normalize_currency(v), "EGP", v)

    def test_dollar(self):
        self.assertEqual(normalize_currency("$"), "USD")

    def test_none(self):
        self.assertIsNone(normalize_currency(None))


class TestNormalizeDate(unittest.TestCase):
    def test_iso(self):
        self.assertEqual(normalize_date("2026-11-28"), "2026-11-28")

    def test_day_first_slash(self):
        self.assertEqual(normalize_date("28/11/2026"), "2026-11-28")

    def test_two_digit_year(self):
        self.assertEqual(normalize_date("28/11/26"), "2026-11-28")

    def test_arabic_indic(self):
        self.assertEqual(normalize_date("٢٨/١١/٢٠٢٦"), "2026-11-28")

    def test_invalid(self):
        self.assertIsNone(normalize_date("99/99/2026"))
        self.assertIsNone(normalize_date("no date"))
        self.assertIsNone(normalize_date(None))


if __name__ == "__main__":
    unittest.main()
