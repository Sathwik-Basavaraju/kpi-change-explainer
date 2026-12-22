"""End-to-end explanation of a KPI change between two periods."""

from __future__ import annotations

import pandas as pd

from .decomposition import (
    funnel_decomposition,
    mix_rate_decomposition,
    segment_contribution,
    totals,
)
from .guardrails import (
    classify_effect,
    completeness_check,
    simpsons_paradox,
    two_proportion_test,
)
from .narrative import generate_narrative

DIMENSIONS = ["channel", "region", "device", "category"]


def slice_period(
    df: pd.DataFrame, start: str, end: str
) -> pd.DataFrame:
    """Inclusive date slice. `df['date']` must be datetime-like."""
    dates = pd.to_datetime(df["date"])
    return df[(dates >= start) & (dates <= end)]


def explain_change(
    df: pd.DataFrame,
    before_start: str,
    before_end: str,
    after_start: str,
    after_end: str,
    dimension: str = "channel",
    period_label: str = "vs. the prior period",
) -> dict:
    """Run all decompositions + guardrails and build the narrative."""
    before = slice_period(df, before_start, before_end)
    after = slice_period(df, after_start, after_end)
    if before.empty or after.empty:
        raise ValueError("Both periods must contain data")

    before_totals, after_totals = totals(before), totals(after)
    segments = {
        dim: segment_contribution(before, after, dim)
        for dim in DIMENSIONS
    }
    funnel = funnel_decomposition(before_totals, after_totals)
    mix_rate = mix_rate_decomposition(before, after, "channel")
    significance = two_proportion_test(
        before_totals["orders"], before_totals["sessions"],
        after_totals["orders"], after_totals["sessions"],
    )
    expected_values = {
        dim: sorted(df[dim].unique()) for dim in DIMENSIONS
    }
    completeness_after = completeness_check(after, expected_values)
    completeness_before = completeness_check(before, expected_values)
    paradox = simpsons_paradox(before, after, "channel")
    revenue_pct = (
        (after_totals["revenue"] - before_totals["revenue"])
        / before_totals["revenue"]
        if before_totals["revenue"] else 0.0
    )
    verdict = classify_effect(
        revenue_pct,
        significance["diff_pp"],
        significance["significant"],
        significance["sufficient_sample"],
    )
    narrative = generate_narrative(
        period_label=period_label,
        before_totals=before_totals,
        after_totals=after_totals,
        segment_table=segments[dimension],
        dimension=dimension,
        funnel_table=funnel,
        mix_rate=mix_rate,
        significance=significance,
        completeness=completeness_after,
        paradox=paradox,
        verdict=verdict,
    )
    return {
        "before_totals": before_totals,
        "after_totals": after_totals,
        "revenue_delta": after_totals["revenue"] - before_totals["revenue"],
        "revenue_pct_change": revenue_pct,
        "segments": segments,
        "funnel": funnel,
        "mix_rate": mix_rate,
        "significance": significance,
        "completeness_before": completeness_before,
        "completeness_after": completeness_after,
        "paradox": paradox,
        "verdict": verdict,
        "narrative": narrative,
    }
