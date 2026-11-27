import json
import os
import subprocess
import sys
import unittest

REPO = os.path.join(os.path.dirname(__file__), "..")


class TestScorePredictions(unittest.TestCase):
    """Runner works on a tiny SYNTHETIC fixture (not a real result)."""

    def test_runner_on_synthetic_fixture(self):
        gold = os.path.join(REPO, "tests", "fixtures", "gold_synthetic.jsonl")
        pred = os.path.join(REPO, "tests", "fixtures", "pred_synthetic.jsonl")
        r = subprocess.run(
            [sys.executable,
             os.path.join(REPO, "scripts", "score_predictions.py"),
             gold, pred, "--label", "synthetic_selftest"],
            capture_output=True, text=True, cwd=REPO,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout[: r.stdout.rindex("written:")])
        self.assertEqual(out["label"], "synthetic_selftest")
        self.assertEqual(out["n_receipts"], 2)
        # normalisation recovers Arabic-Indic date/amount and ج.م currency
        self.assertEqual(out["fields"]["date"]["normalized"], 1.0)
        self.assertEqual(out["fields"]["total"]["normalized"], 1.0)
        self.assertEqual(out["fields"]["currency"]["normalized"], 1.0)
        self.assertEqual(out["fields"]["date"]["exact"], 0.5)
        # clean up the results file the runner wrote (it is a self-test artifact)
        for f in os.listdir(os.path.join(REPO, "results")):
            if f.startswith("field_scores_synthetic_selftest_"):
                os.remove(os.path.join(REPO, "results", f))


if __name__ == "__main__":
    unittest.main()
