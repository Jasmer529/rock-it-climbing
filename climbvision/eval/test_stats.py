"""Checks for the paired bootstrap helper."""
import unittest

from climbvision.eval import stats


def row(tp: int, fp: int, fn: int) -> dict:
    return {"f1@0.5": {"tp": tp, "fp": fp, "fn": fn}}


class PairedBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.attempts = [("p4", "green"), ("p4", "orange"), ("p5", "green"), ("p5", "orange")]
        self.base = {a: row(10, 2, 2) for a in self.attempts}

    def test_identical_reports_have_zero_delta(self):
        result = stats.paired(self.base, self.base, self.attempts, boot=200)
        self.assertEqual(result["delta"], 0.0)
        self.assertEqual(result["ci95"], [0.0, 0.0])

    def test_worse_variant_has_negative_delta(self):
        variant = {a: row(5, 5, 5) for a in self.attempts}
        result = stats.paired(self.base, variant, self.attempts, boot=200)
        self.assertLess(result["delta"], 0.0)
        self.assertGreater(result["p_delta_le_0"], 0.9)


if __name__ == "__main__":
    unittest.main()
