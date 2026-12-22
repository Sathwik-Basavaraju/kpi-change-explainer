"""Guardrail tests: significance, Simpson's paradox, completeness."""

import unittest

import pandas as pd

from data.generate_data import generate_daily_kpi
from src.explain import slice_period
from src.guardrails import (
    classify_effect,
    completeness_check,
    simpsons_paradox,
    two_proportion_test,
)


class TestTwoProportion(unittest.TestCase):
    def test_large_real_drop_is_significant(self):
        result = two_proportion_test(5000, 100_000, 4000, 100_000)
        self.assertTrue(result["significant"])
        self.assertTrue(result["sufficient_sample"])
        self.assertAlmostEqual(result["diff_pp"], -1.0, places=9)

    def test_tiny_sample_flagged_insufficient(self):
        result = two_proportion_test(5, 100, 2, 100)
        self.assertFalse(result["sufficient_sample"])

    def test_no_change_not_significant(self):
        result = two_proportion_test(5000, 100_000, 5010, 100_000)
        self.assertFalse(result["significant"])


class TestSimpsonsParadox(unittest.TestCase):
    def test_mix_illusion_flagged(self):
        # Both channels improve, but traffic shifts to the weak channel,
        # so overall conversion falls.
        before = pd.DataFrame(
            {
                "channel": ["strong", "weak"],
                "sessions": [90_000, 10_000],
                "orders": [9_000, 200],
                "revenue": [900_000.0, 20_000.0],
            }
        )
        after = pd.DataFrame(
            {
                "channel": ["strong", "weak"],
                "sessions": [10_000, 90_000],
                "orders": [1_100, 2_700],
                "revenue": [110_000.0, 270_000.0],
            }
        )
        result = simpsons_paradox(before, after, "channel")
        self.assertTrue(result["paradox"])
        self.assertEqual(result["segments_opposite"], 2)


class TestCompleteness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_daily_kpi()
        cls.expected = {
            dim: sorted(cls.df[dim].unique())
            for dim in ["channel", "region", "device", "category"]
        }

    def test_missing_paid_search_day_flagged(self):
        week = slice_period(self.df, "2026-06-08", "2026-06-14")
        result = completeness_check(week, self.expected)
        self.assertFalse(result["is_complete"])
        self.assertIn(
            {"date": "2026-06-10", "dimension": "channel",
             "missing_value": "paid_search"},
            result["missing"],
        )

    def test_clean_week_is_complete(self):
        week = slice_period(self.df, "2026-06-01", "2026-06-07")
        result = completeness_check(week, self.expected)
        self.assertTrue(result["is_complete"])
        self.assertEqual(result["missing"], [])


class TestClassifyEffect(unittest.TestCase):
    def test_small_effect_is_normal_variation(self):
        verdict = classify_effect(0.002, 0.01, True, True)
        self.assertIn("normal variation", verdict)

    def test_insufficient_sample(self):
        verdict = classify_effect(0.20, 1.0, True, False)
        self.assertIn("insufficient sample", verdict)


if __name__ == "__main__":
    unittest.main()
