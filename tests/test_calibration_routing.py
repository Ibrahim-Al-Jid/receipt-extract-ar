import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.calibration import (
    expected_calibration_error, reliability_table, temperature_scale,
    find_temperature,
)
from eval.routing import review_curve


# SYNTHETIC pairs, invented for tests only; not a measured result.
PERFECT = [(0.9, True)] * 90 + [(0.9, False)] * 10   # 90% acc at 0.9 conf
OVERCONFIDENT = [(0.9, True)] * 50 + [(0.9, False)] * 50


class TestCalibration(unittest.TestCase):
    def test_perfect_calibration_low_ece(self):
        self.assertAlmostEqual(expected_calibration_error(PERFECT), 0.0, places=6)

    def test_overconfidence_ece(self):
        self.assertAlmostEqual(expected_calibration_error(OVERCONFIDENT), 0.4, places=6)

    def test_reliability_table(self):
        t = reliability_table(PERFECT)
        self.assertEqual(len(t), 1)
        self.assertEqual(t[0]["n"], 100)
        self.assertAlmostEqual(t[0]["accuracy"], 0.9)

    def test_temperature_scale(self):
        p = temperature_scale([1.0, 0.0], 1.0)
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertGreater(p[0], p[1])
        # higher T -> flatter
        p2 = temperature_scale([1.0, 0.0], 5.0)
        self.assertLess(p2[0], p[0])

    def test_find_temperature_prefers_sharp_when_correct(self):
        rows = [[2.0, 0.0]] * 10
        idx = [0] * 10
        t = find_temperature(rows, idx)
        self.assertLessEqual(t, 1.0)

    def test_bad_confidence_rejected(self):
        with self.assertRaises(ValueError):
            expected_calibration_error([(1.5, True)])


class TestRouting(unittest.TestCase):
    def test_curve_endpoints(self):
        pairs = PERFECT + OVERCONFIDENT
        curve = review_curve(pairs)
        self.assertEqual(len(curve), 21)
        self.assertEqual(curve[0]["auto_accept_fraction"], 1.0)
        self.assertEqual(curve[-1]["auto_accept_fraction"], 0.0)
        self.assertIsNone(curve[-1]["auto_accept_accuracy"])
        self.assertEqual(curve[-1]["review_fraction"], 1.0)

    def test_monotone_shape_on_clean_signal(self):
        # low-confidence wrong, high-confidence right: stricter threshold
        # must not reduce auto-accept accuracy
        pairs = [(0.2, False)] * 50 + [(0.95, True)] * 50
        curve = review_curve(pairs)
        accs = [c["auto_accept_accuracy"] for c in curve
                if c["auto_accept_accuracy"] is not None]
        self.assertEqual(accs[-1], 1.0)
        self.assertAlmostEqual(accs[0], 0.5)


if __name__ == "__main__":
    unittest.main()
