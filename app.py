"""Streamlit dashboard for the KPI Change Explainer.

Run:  streamlit run app.py
Data is generated deterministically in-memory if data/daily_kpi.csv
does not exist (generate it with: python data/generate_data.py).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

try:
    import streamlit as st
except ModuleNotFoundError:  # keep `import app` clean without streamlit
    st = None

from data.generate_data import generate_daily_kpi
from src.explain import DIMENSIONS, explain_change

REPO_ROOT = Path(__file__).resolve().parent
DATA_CSV = REPO_ROOT / "data" / "daily_kpi.csv"


def load_data() -> pd.DataFrame:
    if DATA_CSV.exists():
        df = pd.read_csv(DATA_CSV, parse_dates=["date"])
    else:
        df = generate_daily_kpi()
    df["date"] = pd.to_datetime(df["date"])
    return df


def period_bounds(
    end: date, comparison: str
) -> tuple[str, str, str, str, str]:
    """Return (before_start, before_end, after_start, after_end, label)."""
    after_start = end - timedelta(days=6)
    if comparison == "Same week last year":
        before_end = end - timedelta(days=364)
        before_start = before_end - timedelta(days=6)
        label = f"vs. the same week last year ({before_start} to {before_end})"
    else:
        before_end = after_start - timedelta(days=1)
        before_start = before_end - timedelta(days=6)
        label = f"week-over-week ({after_start} to {end} vs. " \
                f"{before_start} to {before_end})"
    return (
        str(before_start), str(before_end),
        str(after_start), str(end), label,
    )


def waterfall_figure(segment_table: pd.DataFrame, dimension: str,
                     before_revenue: float, after_revenue: float):
    """Plotly waterfall: prior revenue -> segment deltas -> current."""
    import plotly.graph_objects as go

    labels = ["Prior period"] + list(segment_table["segment"]) + [
        "Current period"
    ]
    values = [before_revenue] + list(segment_table["delta"]) + [
        after_revenue
    ]
    measures = ["absolute"] + ["relative"] * len(segment_table) + ["total"]
    fig = go.Figure(
        go.Waterfall(
            x=labels,
            y=values,
            measure=measures,
            connector={"line": {"color": "rgba(120,120,120,0.5)"}},
        )
    )
    fig.update_layout(
        title=f"Revenue bridge by {dimension}",
        yaxis_title="Revenue ($)",
        showlegend=False,
    )
    return fig


def main() -> None:
    if st is None:
        raise SystemExit(
            "Streamlit is not installed. Install dependencies with "
            "`pip install -r requirements.txt`, then run "
            "`streamlit run app.py`."
        )

    st.set_page_config(page_title="KPI Change Explainer", layout="wide")
    st.title("KPI Change Explainer")
    st.caption(
        "Why did revenue move? Segment, funnel and mix-vs-rate "
        "decomposition with exact reconciliation. Synthetic data; "
        "attribution is arithmetic, not causal."
    )

    df = load_data()
    min_date = df["date"].min().date() + timedelta(days=13)
    max_date = df["date"].max().date()

    with st.sidebar:
        st.header("Comparison")
        comparison = st.radio(
            "Compare against",
            ["Prior week", "Same week last year"],
        )
        end = st.date_input(
            "Current week ending",
            value=date(2026, 3, 8),
            min_value=min_date,
            max_value=max_date,
        )
        dimension = st.selectbox("Driver dimension", DIMENSIONS)
        st.caption(
            "Try 2026-03-08 (paid-social mobile Europe conversion drop), "
            "2026-04-12 (electronics price rise), 2026-05-10 "
            "(traffic-mix shift), or 2026-06-14 (missing-data day)."
        )

    before_start, before_end, after_start, after_end, label = period_bounds(
        end, comparison
    )
    result = explain_change(
        df, before_start, before_end, after_start, after_end,
        dimension=dimension, period_label=label,
    )
    before, after = result["before_totals"], result["after_totals"]

    cols = st.columns(4)
    cols[0].metric(
        "Revenue", f"${after['revenue']:,.0f}",
        f"{result['revenue_pct_change']:+.1%}",
    )
    cols[1].metric(
        "Sessions", f"{after['sessions']:,.0f}",
        f"{after['sessions'] / before['sessions'] - 1:+.1%}",
    )
    cols[2].metric(
        "Conversion rate", f"{after['cvr']:.2%}",
        f"{(after['cvr'] - before['cvr']) * 100:+.2f}pp",
    )
    cols[3].metric(
        "AOV", f"${after['aov']:,.0f}",
        f"{after['aov'] / before['aov'] - 1:+.1%}",
    )

    if not result["completeness_after"]["is_complete"]:
        st.warning(
            "Data-quality warning: the current period is incomplete "
            f"({result['completeness_after']['missing']}). "
            "Treat this as a data incident, not a business move."
        )
    st.info(result["narrative"])

    segment_table = result["segments"][dimension]
    st.plotly_chart(
        waterfall_figure(
            segment_table, dimension,
            before["revenue"], after["revenue"],
        ),
        use_container_width=True,
    )

    left, right = st.columns(2)
    with left:
        st.subheader(f"Ranked drivers by {dimension}")
        st.dataframe(segment_table, use_container_width=True)
    with right:
        st.subheader("Funnel: sessions x CVR x AOV")
        st.dataframe(result["funnel"], use_container_width=True)
        mix_rate = result["mix_rate"]
        st.subheader("Conversion: mix vs. rate (by channel)")
        st.write(
            f"Total {mix_rate['total_delta'] * 100:+.3f}pp = "
            f"mix {mix_rate['mix_effect'] * 100:+.3f}pp + "
            f"rate {mix_rate['rate_effect'] * 100:+.3f}pp"
        )
        st.dataframe(mix_rate["segments"], use_container_width=True)


if __name__ == "__main__":
    main()
