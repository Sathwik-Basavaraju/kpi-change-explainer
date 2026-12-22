"""Template narrative built only from computed decomposition values.

No generated/free-text claims: every number in the output comes from the
decomposition and guardrail results passed in. Language is attributive
("largest contributor"), never causal.
"""

from __future__ import annotations

import pandas as pd


def _money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def _signed_money(value: float) -> str:
    return f"+{_money(value)}" if value >= 0 else _money(value)


def generate_narrative(
    *,
    period_label: str,
    before_totals: dict,
    after_totals: dict,
    segment_table: pd.DataFrame,
    dimension: str,
    funnel_table: pd.DataFrame,
    mix_rate: dict,
    significance: dict,
    completeness: dict | None = None,
    paradox: dict | None = None,
    verdict: str | None = None,
) -> str:
    """Build a 3-6 sentence explanation from computed values only."""
    revenue_before = before_totals["revenue"]
    revenue_after = after_totals["revenue"]
    delta = revenue_after - revenue_before
    pct = delta / revenue_before if revenue_before else 0.0
    direction = "rose" if delta > 0 else "fell" if delta < 0 else "was flat"

    sentences = [
        f"Revenue {direction} {_money(abs(delta))} ({pct:+.1%}) "
        f"{period_label}, from {_money(revenue_before)} to "
        f"{_money(revenue_after)}."
    ]

    if not segment_table.empty and delta != 0:
        top = segment_table.iloc[0]
        sentences.append(
            f"By {dimension}, the largest contributor was "
            f"{top['segment']} ({_signed_money(top['delta'])}, "
            f"{top['contribution_share']:.0%} of the total change)."
        )
        if len(segment_table) > 1:
            second = segment_table.iloc[1]
            sentences.append(
                f"The next largest was {second['segment']} "
                f"({_signed_money(second['delta'])}, "
                f"{second['contribution_share']:.0%})."
            )

    if not funnel_table.empty:
        top_funnel = funnel_table.iloc[0]
        driver_names = {
            "sessions": "session volume",
            "cvr": "conversion rate",
            "aov": "average order value",
        }
        sentences.append(
            f"In funnel terms (sessions x conversion x AOV), "
            f"{driver_names.get(top_funnel['driver'], top_funnel['driver'])} "
            f"accounted for {_signed_money(top_funnel['contribution'])} "
            f"of the change."
        )

    sentences.append(
        f"Conversion moved {mix_rate['total_delta'] * 100:+.2f}pp; "
        f"mix shift explains {mix_rate['mix_effect'] * 100:+.2f}pp and "
        f"within-{mix_rate['dimension']} performance explains "
        f"{mix_rate['rate_effect'] * 100:+.2f}pp."
    )

    if completeness is not None and not completeness["is_complete"]:
        missing = completeness["missing"]
        if missing:
            first = missing[0]
            sentences.append(
                f"Warning: data is incomplete — {first['missing_value']} "
                f"({first['dimension']}) is missing on {first['date']}; "
                f"treat this period as a data-quality incident, not a "
                f"business move."
            )
        else:
            sentences.append(
                "Warning: some days have fewer rows than expected; "
                "check data completeness before acting."
            )

    if paradox is not None and paradox["paradox"]:
        sentences.append(
            f"Note: overall conversion moved opposite to "
            f"{paradox['segments_opposite']} of "
            f"{paradox['segments_total']} {paradox['dimension']} segments "
            f"(Simpson's paradox pattern) — check mix before concluding "
            f"performance changed."
        )

    if verdict:
        sentences.append(
            f"Guardrail verdict: {verdict} "
            f"(conversion {significance['diff_pp']:+.2f}pp, "
            f"p={significance['p_value']:.3g})."
        )

    sentences.append(
        "This is arithmetic attribution of the change, not proof of cause."
    )
    return " ".join(sentences)
