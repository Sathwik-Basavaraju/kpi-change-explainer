"""Guardrails: is the move real, misleading, or a data problem?

These checks run before/with the explanation so the tool does not invent
business drivers for noise, mix illusions, or missing data.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import pandas as pd

MIN_SESSIONS = 1_000


def two_proportion_test(
    orders_before: float,
    sessions_before: float,
    orders_after: float,
    sessions_after: float,
    alpha: float = 0.05,
    min_sessions: int = MIN_SESSIONS,
) -> dict:
    """Two-proportion z-test for a conversion-rate change.

    Reports the effect size (percentage points and relative) next to the
    p-value: with large samples, trivial effects can be "significant".
    """
    if sessions_before <= 0 or sessions_after <= 0:
        return {
            "cvr_before": 0.0, "cvr_after": 0.0, "diff_pp": 0.0,
            "relative_change": 0.0, "z": 0.0, "p_value": 1.0,
            "significant": False, "sufficient_sample": False,
        }
    p0 = orders_before / sessions_before
    p1 = orders_after / sessions_after
    pooled = (orders_before + orders_after) / (
        sessions_before + sessions_after
    )
    se = math.sqrt(
        pooled * (1 - pooled) * (1 / sessions_before + 1 / sessions_after)
    )
    z = (p1 - p0) / se if se > 0 else 0.0
    p_value = math.erfc(abs(z) / math.sqrt(2))
    return {
        "cvr_before": p0,
        "cvr_after": p1,
        "diff_pp": (p1 - p0) * 100,
        "relative_change": (p1 - p0) / p0 if p0 else 0.0,
        "z": z,
        "p_value": p_value,
        "significant": p_value < alpha,
        "sufficient_sample": (
            sessions_before >= min_sessions
            and sessions_after >= min_sessions
        ),
    }


def simpsons_paradox(
    before: pd.DataFrame,
    after: pd.DataFrame,
    dimension: str = "channel",
    min_sessions: int = MIN_SESSIONS,
) -> dict:
    """Flag when overall CVR moves opposite to most segments' CVR.

    Classic mix illusion: every segment improves, but the total worsens
    because traffic shifted to weaker segments (or vice versa).
    """

    def rates(df: pd.DataFrame) -> pd.DataFrame:
        grouped = df.groupby(dimension)[["sessions", "orders"]].sum()
        grouped["cvr"] = grouped["orders"] / grouped["sessions"]
        return grouped

    b, a = rates(before), rates(after)
    table = pd.concat(
        [b.add_suffix("_before"), a.add_suffix("_after")], axis=1
    ).dropna()
    table = table[
        (table["sessions_before"] >= min_sessions)
        & (table["sessions_after"] >= min_sessions)
    ]
    overall_before = before["orders"].sum() / before["sessions"].sum()
    overall_after = after["orders"].sum() / after["sessions"].sum()
    overall_delta = overall_after - overall_before
    segment_deltas = table["cvr_after"] - table["cvr_before"]
    opposite = int(
        ((segment_deltas * overall_delta) < 0).sum()
    ) if overall_delta != 0 else 0
    total_segments = int(len(table))
    return {
        "dimension": dimension,
        "overall_delta_pp": overall_delta * 100,
        "segments_opposite": opposite,
        "segments_total": total_segments,
        "paradox": bool(
            total_segments > 0 and opposite > total_segments / 2
        ),
    }


def completeness_check(
    df: pd.DataFrame,
    expected_values: Mapping[str, Sequence[str]],
    expected_rows_per_day: int | None = None,
) -> dict:
    """Flag missing dimension values / short days in a period slice.

    `expected_values` maps each dimension to the values that should be
    present on every date (e.g. all channels). A missing channel on one
    day is a data-quality incident, not a business drop.
    """
    if expected_rows_per_day is None:
        expected_rows_per_day = 1
        for values in expected_values.values():
            expected_rows_per_day *= len(values)

    missing: list[dict] = []
    short_days: list[dict] = []
    for date, day in df.groupby("date"):
        if len(day) < expected_rows_per_day:
            short_days.append(
                {
                    "date": str(pd.Timestamp(date).date()),
                    "rows": int(len(day)),
                    "expected_rows": int(expected_rows_per_day),
                }
            )
        for dimension, values in expected_values.items():
            present = set(day[dimension].unique())
            for value in values:
                if value not in present:
                    missing.append(
                        {
                            "date": str(pd.Timestamp(date).date()),
                            "dimension": dimension,
                            "missing_value": value,
                        }
                    )
    return {
        "is_complete": not missing and not short_days,
        "missing": missing,
        "short_days": short_days,
        "expected_rows_per_day": int(expected_rows_per_day),
    }


def classify_effect(
    revenue_pct_change: float,
    cvr_diff_pp: float,
    significant: bool,
    sufficient_sample: bool,
) -> str:
    """Plain-language verdict on whether a move deserves an explanation."""
    if not sufficient_sample:
        return "insufficient sample — do not over-interpret"
    if abs(revenue_pct_change) < 0.01 and abs(cvr_diff_pp) < 0.10:
        return "within normal variation — small effect"
    if not significant:
        return "not statistically significant — treat as noise until confirmed"
    return "material move — explanation warranted"
