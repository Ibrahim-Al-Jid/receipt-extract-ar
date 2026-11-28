"""Tests for the Phase 2-5 free-path modules. All fixtures are SYNTHETIC."""
import os
import sys
import unittest
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract import fields, rules
from src.extract.coru_ocr_adapter import ROLES, iter_crops, parse_entry
from src.extract.features import build_vocab, featurize
from src.extract.line_tagger import LineTagger
from src.extract.normalize import align_rtl_words, arabic_letter_ratio
from src.extract.ocr import OcrConfig, _parse_tsv, _parse_tsv_lines
from eval.metrics import (char_error_rate, classification_metrics,
                          word_error_rate)


class TestNormalizeRtl(unittest.TestCase):
    def test_arabic_ratio(self):
        self.assertGreater(arabic_letter_ratio("السورى انس"), 0.9)
        self.assertEqual(arabic_letter_ratio("TOTAL 37.97"), 0.0)

    def test_align_reverses_arabic_only(self):
        self.assertEqual(align_rtl_words("ابو انس السورى"), "السورى انس ابو")
        self.assertEqual(align_rtl_words("TOTAL DUE 37.97"), "TOTAL DUE 37.97")


class TestOcrParsing(unittest.TestCase):
    TSV = ("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\t"
           "width\theight\tconf\ttext\n"
           "5\t1\t1\t1\t1\t1\t10\t10\t50\t20\t90.5\tTOTAL\n"
           "5\t1\t1\t1\t1\t2\t70\t10\t60\t20\t80.0\t37.97\n"
           "5\t1\t1\t1\t2\t1\t10\t40\t60\t20\t50.0\tsecondline\n")

    def test_parse_tsv_words(self):
        text, conf, n = _parse_tsv(self.TSV)
        self.assertEqual(text, "TOTAL 37.97 secondline")
        self.assertEqual(n, 3)
        self.assertAlmostEqual(conf, (0.905 + 0.8 + 0.5) / 3)

    def test_parse_tsv_lines(self):
        lines = _parse_tsv_lines(self.TSV)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["text"], "TOTAL 37.97")
        self.assertEqual(lines[0]["box"], [10, 10, 120, 20])
        self.assertEqual(lines[1]["text"], "secondline")

    def test_negative_confidence_words_skipped(self):
        tsv = self.TSV.replace("50.0\tsecondline", "-1\tsecondline")
        text, conf, n = _parse_tsv(tsv)
        self.assertEqual(n, 2)
        self.assertEqual(len(_parse_tsv_lines(tsv)), 1)

    def test_config_defaults(self):
        cfg = OcrConfig()
        self.assertEqual(cfg.lang, "ara+eng")


class TestFeaturesAndTagger(unittest.TestCase):
    def test_featurize_shapes(self):
        d = featurize("الإجمالى 148.00")
        self.assertIn("k:total", d)
        self.assertIn("s:has_decimal", d)
        self.assertTrue(any(k.startswith("c:") for k in d))

    def test_tagger_learns_toy_problem(self):
        # SYNTHETIC toy corpus
        texts = (["total 100.00 egp", "grand total 55.50"] * 8 +
                 ["12/05/2024 date", "01-01-2023"] * 8)
        labels = ["total"] * 16 + ["date"] * 16
        docs = [featurize(t) for t in texts]
        vocab = build_vocab(docs, min_count=1)
        model = LineTagger(epochs=30, seed=1).fit(docs, labels, vocab)
        probs = model.predict_proba([featurize("total 200.00")])[0]
        pred = model.classes[int(probs.argmax())]
        self.assertEqual(pred, "total")

    def test_vocab_min_count(self):
        docs = [{"a": 1.0, "b": 1.0}, {"a": 1.0}]
        vocab = build_vocab(docs, min_count=2)
        self.assertIn("a", vocab)
        self.assertNotIn("b", vocab)


class TestFieldsAndRules(unittest.TestCase):
    def test_pick_total_prefers_decimals(self):
        self.assertEqual(fields.extract_value("total", "3 items 37.97"), "37.97")

    def test_total_arabic(self):
        v = fields.extract_value("total", "الإجمالى ١٤٨٫٠٠")
        self.assertEqual(v, "148.00")

    def test_date_value(self):
        self.assertEqual(fields.extract_value("date", "التاريخ 10/09/2022"),
                         "2022-09-10")

    def test_values_match_amount_tolerance(self):
        self.assertTrue(fields.values_match("total", "148.0", "148.00"))
        self.assertFalse(fields.values_match("total", "149.0", "148.00"))
        self.assertIsNone(fields.values_match("item", "x", "y"))

    def test_rules_predict(self):
        role, probs = rules.predict("TOTAL DUE 37.97")
        self.assertEqual(role, "total")
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        role2, _ = rules.predict("10/09/2022")
        self.assertEqual(role2, "date")


class TestCoruAdapterParsing(unittest.TestCase):
    def test_parse_entry(self):
        self.assertEqual(parse_entry("val/abc_line_3.jpg"),
                         ("val", "val/abc", "line_3", 3))
        self.assertEqual(parse_entry("val/abc_total.jpg"),
                         ("val", "val/abc", "total", None))
        self.assertEqual(parse_entry("val/abc.jpg"),
                         ("val", "val/abc", "", None))
        self.assertIsNone(parse_entry("val/abc.txt"))

    def test_iter_crops_synthetic_zip(self):
        # SYNTHETIC in-memory zip in CORU's layout
        import io
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("val/u1_total.jpg", b"\xff\xd8")  # not a real jpeg; never decoded
            z.writestr("val/u1_total.txt", '["TOTAL", "37.97"]')
            z.writestr("val/u1_line_0.jpg", b"\xff\xd8")
            z.writestr("val/u1_line_0.txt", '["مياه", "10.00"]')
        path = "/tmp/test_coru_synth.zip"
        with open(path, "wb") as f:
            f.write(buf.getvalue())
        crops = list(iter_crops(path, "val"))
        self.assertEqual(len(crops), 2)
        by_role = {c.role: c for c in crops}
        self.assertEqual(by_role["total"].gt_tokens, ["TOTAL", "37.97"])
        self.assertEqual(by_role["item"].line_index, 0)
        self.assertEqual(fields.gold_value("total", by_role["total"].gt_tokens),
                         "37.97")


class TestTextMetrics(unittest.TestCase):
    def test_cer_wer(self):
        self.assertEqual(char_error_rate("abc", "abc"), 0.0)
        self.assertAlmostEqual(char_error_rate("abd", "abc"), 1 / 3)
        self.assertEqual(word_error_rate("a b", "a b"), 0.0)
        self.assertEqual(word_error_rate("a c", "a b"), 0.5)

    def test_classification_metrics(self):
        m = classification_metrics(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
        self.assertAlmostEqual(m["accuracy"], 2 / 3)
        self.assertEqual(m["per_class"]["a"]["support"], 2)


if __name__ == "__main__":
    unittest.main()
