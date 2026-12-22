"""Reconciliation and injected-shock recovery tests.

Run with either:
    python -m unittest discover -s tests -v
    pytest -q
"""

import unittest

import pandas as pd

from data.generate_data import generate_daily_kpi
from src.decomposition import (
    funnel_decomposition,
    mix_rate_decomposition,
    segment_contribution,
    shapley_product,
    totals,
)
from src.explain import explain_change, slice_period


class TestShapley(unittest.TestCase):
    def test_product_reconciles(self):
        before = [1000.0, 0.05, 80.0]
        after = [1100.0, 0.045, 90.0]
        contributions = shapley_product(before, after)
        expected = 1100 * 0.045 * 90 - 1000 * 0.05 * 80
        self.assertAlmostEqual(sum(contributions), expected, places=9)

    def test_single_factor_gets_all_change(self):
        contributions = shapley_product([10.0, 2.0], [15.0, 2.0])
        self.assertAlmostEqual(contributions[0], 10.0)
        self.assertAlmostEqual(contributions[1], 0.0)


class TestOnSyntheticData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_daily_kpi()

    def test_generator_is_deterministic(self):
        again = generate_daily_kpi()
        pd.testing.assert_frame_equal(self.df, again)

    def test_segment_contributions_reconcile_and_shares_sum(self):
        before = slice_period(self.df, "2026-02-23", "2026-03-01")
        after = slice_period(self.df, "2026-03-02", "2026-03-08")
        total_delta = totals(after)["revenue"] - totals(before)["revenue"]
        for dim in ["channel", "region", "device", "category"]:
            table = segment_contribution(before, after, dim)
            self.assertAlmostEqual(
                table["delta"].sum(), total_delta, places=6
            )
            self.assertAlmostEqual(
                table["contribution_share"].sum(), 1.0, places=9
            )

    def test_funnel_reconciles(self):
        before = slice_period(self.df, "2026-03-30", "2026-04-05")
        after = slice_period(self.df, "2026-04-06", "2026-04-12")
        funnel = funnel_decomposition(totals(before), totals(after))
        total_delta = totals(after)["revenue"] - totals(before)["revenue"]
        self.assertAlmostEqual(
            funnel["contribution"].sum(), total_delta, places=6
        )

    def test_mix_rate_reconciles(self):
        before = slice_period(self.df, "2026-04-27", "2026-05-03")
        after = slice_period(self.df, "2026-05-04", "2026-05-10")
        result = mix_rate_decomposition(before, after, "channel")
        self.assertAlmostEqual(
            result["mix_effect"] + result["rate_effect"],
            result["total_delta"],
            places=12,
        )

    def test_shock1_true_drivers_rank_first(self):
        before = slice_period(self.df, "2026-02-23", "2026-03-01")
        after = slice_period(self.df, "2026-03-02", "2026-03-08")
        expected = {
            "channel": "paid_social",
            "device": "mobile",
            "region": "europe",
        }
        for dim, segment in expected.items():
            top = segment_contribution(before, after, dim).iloc[0]
            self.assertEqual(top["segment"], segment, dim)
            self.assertLess(top["delta"], 0, dim)

    def test_shock2_electronics_and_aov_rank_first(self):
        before = slice_period(self.df, "2026-03-30", "2026-04-05")
        after = slice_period(self.df, "2026-04-06", "2026-04-12")
        top_category = segment_contribution(
            before, after, "category"
        ).iloc[0]
        self.assertEqual(top_category["segment"], "electronics")
        self.assertGreater(top_category["delta"], 0)
        top_funnel = funnel_decomposition(
            totals(before), totals(after)
        ).iloc[0]
        self.assertEqual(top_funnel["driver"], "aov")
        self.assertGreater(top_funnel["contribution"], 0)

    def test_shock3_pure_mix_shift_attributed_to_mix(self):
        before = slice_period(self.df, "2026-04-27", "2026-05-03")
        after = slice_period(self.df, "2026-05-04", "2026-05-10")
        result = mix_rate_decomposition(before, after, "channel")
        self.assertLess(result["mix_effect"], 0)
        self.assertGreater(result["mix_share"], 0.70)

    def test_explain_change_narrative_mentions_top_driver(self):
        result = explain_change(
            self.df,
            "2026-02-23", "2026-03-01", "2026-03-02", "2026-03-08",
            dimension="channel",
        )
        self.assertIn("paid_social", result["narrative"])
        self.assertIn("not proof of cause", result["narrative"])


if __name__ == "__main__":
    unittest.main()
