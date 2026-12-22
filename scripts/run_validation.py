"""Validation against injected ground-truth shocks.

Writes outputs/validation_results.md, outputs/validation_results.csv and
outputs/example_explanation.md using only measured results from this run.
Run from the repo root:  python scripts/run_validation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.generate_data import generate_daily_kpi  # noqa: E402
from src.decomposition import (  # noqa: E402
    funnel_decomposition,
    mix_rate_decomposition,
    segment_contribution,
    totals,
)
from src.explain import explain_change, slice_period  # noqa: E402
from src.guardrails import completeness_check  # noqa: E402

# (label, before_start, before_end, after_start, after_end)
SHOCK1 = ("2026-02-23", "2026-03-01", "2026-03-02", "2026-03-08")
SHOCK2 = ("2026-03-30", "2026-04-05", "2026-04-06", "2026-04-12")
SHOCK3 = ("2026-04-27", "2026-05-03", "2026-05-04", "2026-05-10")
SHOCK4 = ("2026-06-01", "2026-06-07", "2026-06-08", "2026-06-14")


def run_validation(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows: list[dict] = []

    def record(check: str, expected: str, observed: str, passed: bool,
               detail: str = "") -> None:
        rows.append(
            {
                "check": check,
                "expected": expected,
                "observed": observed,
                "passed": bool(passed),
                "detail": detail,
            }
        )

    # Shock 1: true driver ranked #1 on each affected dimension.
    before = slice_period(df, SHOCK1[0], SHOCK1[1])
    after = slice_period(df, SHOCK1[2], SHOCK1[3])
    for dimension, expected in [
        ("channel", "paid_social"),
        ("device", "mobile"),
        ("region", "europe"),
    ]:
        table = segment_contribution(before, after, dimension)
        top = table.iloc[0]
        record(
            f"shock1_top_driver_{dimension}",
            expected,
            str(top["segment"]),
            top["segment"] == expected and top["delta"] < 0,
            f"delta=${top['delta']:,.0f}, "
            f"share={top['contribution_share']:.1%} of total change",
        )

    # Shock 2: electronics top category driver; AOV top funnel driver.
    before = slice_period(df, SHOCK2[0], SHOCK2[1])
    after = slice_period(df, SHOCK2[2], SHOCK2[3])
    table = segment_contribution(before, after, "category")
    top = table.iloc[0]
    record(
        "shock2_top_driver_category", "electronics", str(top["segment"]),
        top["segment"] == "electronics" and top["delta"] > 0,
        f"delta=${top['delta']:,.0f}, "
        f"share={top['contribution_share']:.1%} of total change",
    )
    funnel = funnel_decomposition(totals(before), totals(after))
    top_funnel = funnel.iloc[0]
    record(
        "shock2_top_funnel_driver", "aov", str(top_funnel["driver"]),
        top_funnel["driver"] == "aov" and top_funnel["contribution"] > 0,
        f"contribution=${top_funnel['contribution']:,.0f}",
    )

    # Shock 3: pure mix shift attributed mostly to mix.
    before = slice_period(df, SHOCK3[0], SHOCK3[1])
    after = slice_period(df, SHOCK3[2], SHOCK3[3])
    mix_rate = mix_rate_decomposition(before, after, "channel")
    record(
        "shock3_mix_attribution",
        "mix share > 70% of CVR change, mix effect negative",
        f"mix share={mix_rate['mix_share']:.1%}, "
        f"mix={mix_rate['mix_effect'] * 100:+.3f}pp, "
        f"rate={mix_rate['rate_effect'] * 100:+.3f}pp",
        mix_rate["mix_share"] > 0.70 and mix_rate["mix_effect"] < 0,
        f"total CVR change={mix_rate['total_delta'] * 100:+.3f}pp",
    )

    # Shock 4: missing paid_search day flagged as incomplete.
    after = slice_period(df, SHOCK4[2], SHOCK4[3])
    expected_values = {
        dim: sorted(df[dim].unique())
        for dim in ["channel", "region", "device", "category"]
    }
    completeness = completeness_check(after, expected_values)
    missing_values = {
        (m["date"], m["missing_value"]) for m in completeness["missing"]
    }
    record(
        "shock4_data_quality_flag",
        "paid_search missing on 2026-06-10 flagged",
        f"is_complete={completeness['is_complete']}, "
        f"missing={sorted(missing_values)}",
        (not completeness["is_complete"])
        and ("2026-06-10", "paid_search") in missing_values,
    )

    # Reconciliation across many week-over-week pairs in 2025 (no shocks).
    max_error = 0.0
    pairs = 0
    week_starts = pd.date_range("2025-01-06", "2025-12-15", freq="7D")
    for start in week_starts:
        b = slice_period(
            df, str(start.date()), str((start + pd.Timedelta(days=6)).date())
        )
        a = slice_period(
            df,
            str((start + pd.Timedelta(days=7)).date()),
            str((start + pd.Timedelta(days=13)).date()),
        )
        if b.empty or a.empty:
            continue
        pairs += 1
        total_delta = totals(a)["revenue"] - totals(b)["revenue"]
        for dim in ["channel", "region", "device", "category"]:
            err = abs(
                segment_contribution(b, a, dim)["delta"].sum()
                - total_delta
            )
            max_error = max(max_error, float(err))
        funnel_err = abs(
            funnel_decomposition(totals(b), totals(a))["contribution"].sum()
            - total_delta
        )
        max_error = max(max_error, float(funnel_err))
        mr = mix_rate_decomposition(b, a, "channel")
        max_error = max(
            max_error,
            abs(mr["mix_effect"] + mr["rate_effect"] - mr["total_delta"]),
        )
    record(
        "reconciliation_week_pairs",
        "parts sum to total change (error < $0.01 / 1e-9 CVR)",
        f"max abs error={max_error:.2e} over {pairs} week pairs x "
        f"6 decompositions",
        max_error < 0.01,
    )

    results = pd.DataFrame(rows)
    summary = {
        "checks_passed": int(results["passed"].sum()),
        "checks_total": int(len(results)),
        "shock_checks_passed": int(
            results[results["check"].str.startswith("shock")]["passed"].sum()
        ),
        "shock_checks_total": int(
            results["check"].str.startswith("shock").sum()
        ),
        "reconciliation_pairs": pairs,
        "max_reconciliation_error": max_error,
        "rows": int(len(df)),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
    }
    return results, summary


def _markdown_table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for _, row in frame.iterrows():
        cells = []
        for col in cols:
            value = row[col]
            cells.append(
                f"{value:,.4g}" if isinstance(value, float) else str(value)
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    df = generate_daily_kpi()
    results, summary = run_validation(df)

    outputs = REPO_ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    results.to_csv(outputs / "validation_results.csv", index=False)

    lines = [
        "# Validation results (measured, seeded synthetic data)",
        "",
        f"- Data: {summary['rows']:,} rows, "
        f"{summary['date_min']} to {summary['date_max']}, seed 42.",
        f"- Shock-recovery checks passed: "
        f"{summary['shock_checks_passed']}/{summary['shock_checks_total']}.",
        f"- All checks passed: {summary['checks_passed']}/"
        f"{summary['checks_total']}.",
        f"- Reconciliation: max absolute error "
        f"{summary['max_reconciliation_error']:.2e} across "
        f"{summary['reconciliation_pairs']} week-over-week pairs "
        f"x 6 decompositions.",
        "",
        "| Check | Expected | Observed | Passed | Detail |",
        "|---|---|---|---|---|",
    ]
    for _, row in results.iterrows():
        lines.append(
            f"| {row['check']} | {row['expected']} | {row['observed']} "
            f"| {'yes' if row['passed'] else 'NO'} | {row['detail']} |"
        )
    lines += [
        "",
        "Method: each shock's first week is compared with the immediately",
        "preceding week (same weekdays). Data is synthetic with injected",
        "ground-truth shocks; attribution is arithmetic, not causal.",
        "",
    ]
    (outputs / "validation_results.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    example = explain_change(
        df, *SHOCK1, dimension="channel",
        period_label="week-over-week (2026-03-02 to 2026-03-08 vs. "
                     "2026-02-23 to 2026-03-01)",
    )
    example_lines = [
        "# Example explanation — injected paid-social mobile Europe "
        "conversion drop",
        "",
        example["narrative"],
        "",
        "## Driver table (channel)",
        "",
        _markdown_table(example["segments"]["channel"]),
        "",
        "## Funnel decomposition (sessions x CVR x AOV)",
        "",
        _markdown_table(example["funnel"]),
        "",
    ]
    (outputs / "example_explanation.md").write_text(
        "\n".join(example_lines), encoding="utf-8"
    )

    print(results.to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
