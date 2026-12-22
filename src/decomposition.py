"""Exact KPI change decompositions.

Every decomposition here reconciles exactly: the parts sum to the total
change (within floating-point tolerance), with no residual/"other" bucket.
Attribution is arithmetic, not causal.
"""

from __future__ import annotations

import itertools
import math
from typing import Mapping, Sequence

import pandas as pd

TOL = 1e-6


def totals(df: pd.DataFrame) -> dict[str, float]:
    """Aggregate sessions/orders/revenue and derived CVR and AOV."""
    sessions = float(df["sessions"].sum())
    orders = float(df["orders"].sum())
    revenue = float(df["revenue"].sum())
    return {
        "sessions": sessions,
        "orders": orders,
        "revenue": revenue,
        "cvr": orders / sessions if sessions else 0.0,
        "aov": revenue / orders if orders else 0.0,
    }


def _assert_reconciles(parts_sum: float, total: float, label: str) -> None:
    scale = max(1.0, abs(total))
    if abs(parts_sum - total) > TOL * scale:
        raise AssertionError(
            f"{label} does not reconcile: parts sum to {parts_sum}, "
            f"total change is {total}"
        )


def segment_contribution(
    before: pd.DataFrame,
    after: pd.DataFrame,
    dimension: str,
    metric: str = "revenue",
) -> pd.DataFrame:
    """Additive contribution of each segment to the total metric change.

    Returns a DataFrame sorted by absolute contribution with columns:
    segment, before, after, delta, contribution_share (delta / total
    delta; shares sum to 1 when the total delta is non-zero), pct_change.
    """
    b = before.groupby(dimension)[metric].sum().rename("before")
    a = after.groupby(dimension)[metric].sum().rename("after")
    table = pd.concat([b, a], axis=1).fillna(0.0).reset_index()
    table = table.rename(columns={dimension: "segment"})
    table["delta"] = table["after"] - table["before"]
    total_delta = float(table["delta"].sum())
    if total_delta != 0:
        table["contribution_share"] = table["delta"] / total_delta
    else:
        table["contribution_share"] = 0.0
    table["pct_change"] = [
        (d / v) if v != 0 else math.nan
        for d, v in zip(table["delta"], table["before"])
    ]
    _assert_reconciles(
        float(table["delta"].sum()),
        float(after[metric].sum() - before[metric].sum()),
        f"segment_contribution[{dimension}]",
    )
    return table.reindex(
        table["delta"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)


def shapley_product(
    before: Sequence[float], after: Sequence[float]
) -> list[float]:
    """Exact Shapley allocation of a product change to its factors.

    For f = x1 * x2 * ... * xn, each factor's contribution is its average
    marginal effect over all orderings of switching factors from before
    to after values. Contributions sum exactly to f(after) - f(before).
    """
    if len(before) != len(after) or not before:
        raise ValueError("before/after must be non-empty and equal length")
    n = len(before)
    contributions = [0.0] * n
    permutations = list(itertools.permutations(range(n)))
    for perm in permutations:
        current = list(before)
        value = math.prod(current)
        for idx in perm:
            current[idx] = after[idx]
            new_value = math.prod(current)
            contributions[idx] += new_value - value
            value = new_value
    contributions = [c / len(permutations) for c in contributions]
    _assert_reconciles(
        sum(contributions),
        math.prod(after) - math.prod(before),
        "shapley_product",
    )
    return contributions


def funnel_decomposition(
    before: pd.DataFrame | Mapping[str, float],
    after: pd.DataFrame | Mapping[str, float],
) -> pd.DataFrame:
    """Decompose revenue change into sessions x CVR x AOV (Shapley).

    Accepts either raw period DataFrames or totals dicts from `totals()`.
    """
    b = totals(before) if isinstance(before, pd.DataFrame) else dict(before)
    a = totals(after) if isinstance(after, pd.DataFrame) else dict(after)
    drivers = ["sessions", "cvr", "aov"]
    contributions = shapley_product(
        [b[d] for d in drivers], [a[d] for d in drivers]
    )
    total_delta = a["revenue"] - b["revenue"]
    rows = []
    for driver, contribution in zip(drivers, contributions):
        rows.append(
            {
                "driver": driver,
                "before": b[driver],
                "after": a[driver],
                "contribution": contribution,
                "contribution_share": (
                    contribution / total_delta if total_delta != 0 else 0.0
                ),
            }
        )
    table = pd.DataFrame(rows)
    _assert_reconciles(
        float(table["contribution"].sum()), total_delta,
        "funnel_decomposition",
    )
    return table.reindex(
        table["contribution"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)


def mix_rate_decomposition(
    before: pd.DataFrame,
    after: pd.DataFrame,
    dimension: str = "channel",
) -> dict:
    """Mix vs. rate decomposition of the overall conversion-rate change.

    Overall CVR = sum_i w_i * r_i, where w_i is segment i's session share
    and r_i its conversion rate. Bennet (symmetric) allocation:
      mix  = sum_i (w_i1 - w_i0) * (r_i0 + r_i1) / 2
      rate = sum_i (r_i1 - r_i0) * (w_i0 + w_i1) / 2
    mix + rate equals the total CVR change exactly. Mix captures "who
    showed up"; rate captures within-segment performance.
    """

    def segment_stats(df: pd.DataFrame) -> pd.DataFrame:
        grouped = df.groupby(dimension)[["sessions", "orders"]].sum()
        grouped["weight"] = grouped["sessions"] / grouped["sessions"].sum()
        grouped["rate"] = grouped["orders"] / grouped["sessions"]
        return grouped

    b = segment_stats(before).add_suffix("_before")
    a = segment_stats(after).add_suffix("_after")
    table = pd.concat([b, a], axis=1).fillna(0.0).reset_index()
    table = table.rename(columns={dimension: "segment"})
    table["mix_effect"] = (table["weight_after"] - table["weight_before"]) * (
        table["rate_before"] + table["rate_after"]
    ) / 2
    table["rate_effect"] = (table["rate_after"] - table["rate_before"]) * (
        table["weight_before"] + table["weight_after"]
    ) / 2

    cvr_before = totals(before)["cvr"]
    cvr_after = totals(after)["cvr"]
    total_delta = cvr_after - cvr_before
    mix_effect = float(table["mix_effect"].sum())
    rate_effect = float(table["rate_effect"].sum())
    _assert_reconciles(mix_effect + rate_effect, total_delta,
                       "mix_rate_decomposition")
    return {
        "dimension": dimension,
        "cvr_before": cvr_before,
        "cvr_after": cvr_after,
        "total_delta": total_delta,
        "mix_effect": mix_effect,
        "rate_effect": rate_effect,
        "mix_share": mix_effect / total_delta if total_delta != 0 else 0.0,
        "rate_share": rate_effect / total_delta if total_delta != 0 else 0.0,
        "segments": table.sort_values(
            "mix_effect", key=lambda s: s.abs(), ascending=False
        ).reset_index(drop=True),
    }
