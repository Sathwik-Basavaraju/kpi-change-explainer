"""Seeded synthetic e-commerce KPI data with injected ground-truth shocks.

Grain: one row per day x channel x region x device x category.
The data is synthetic. The injected shocks are the point: they provide
ground truth against which the explainer's driver recovery is validated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = "2025-01-01"
END = "2026-06-30"
BASE_DAILY_SESSIONS = 180_000

CHANNEL_SHARE = {
    "organic": 0.30,
    "paid_search": 0.22,
    "paid_social": 0.20,
    "email": 0.10,
    "direct": 0.18,
}
REGION_SHARE = {
    "north_america": 0.42,
    "europe": 0.28,
    "apac": 0.20,
    "latam": 0.10,
}
DEVICE_SHARE = {"mobile": 0.58, "desktop": 0.34, "tablet": 0.08}
CATEGORY_SHARE = {
    "electronics": 0.28,
    "apparel": 0.30,
    "home": 0.22,
    "beauty": 0.20,
}

CHANNEL_CVR = {
    "organic": 0.045,
    "paid_search": 0.060,
    "paid_social": 0.025,
    "email": 0.070,
    "direct": 0.050,
}
DEVICE_CVR_MULT = {"mobile": 0.85, "desktop": 1.25, "tablet": 1.00}
REGION_CVR_MULT = {
    "north_america": 1.05,
    "europe": 1.00,
    "apac": 0.95,
    "latam": 0.90,
}
CATEGORY_CVR_MULT = {
    "electronics": 0.80,
    "apparel": 1.10,
    "home": 0.90,
    "beauty": 1.20,
}
CATEGORY_AOV = {
    "electronics": 180.0,
    "apparel": 75.0,
    "home": 120.0,
    "beauty": 55.0,
}
CHANNEL_AOV_MULT = {
    "organic": 1.00,
    "paid_search": 1.05,
    "paid_social": 0.90,
    "email": 1.10,
    "direct": 1.00,
}

# Ground-truth shocks. Validation compares the first shock week with the
# immediately preceding week (same weekdays, so weekly seasonality cancels).
SHOCKS = [
    {
        "name": "paid_social_mobile_europe_cvr_drop",
        "start": "2026-03-02",
        "end": "2026-03-15",
        "description": (
            "Conversion rate x0.35 for paid_social + mobile + europe only."
        ),
        "expected_drivers": {
            "channel": "paid_social",
            "device": "mobile",
            "region": "europe",
        },
    },
    {
        "name": "electronics_price_rise",
        "start": "2026-04-06",
        "end": "2026-04-19",
        "description": (
            "Electronics AOV x1.25 with conversion rate x0.92 "
            "(price rise, fewer orders, higher basket)."
        ),
        "expected_drivers": {"category": "electronics", "funnel": "aov"},
    },
    {
        "name": "traffic_mix_shift",
        "start": "2026-05-04",
        "end": "2026-05-17",
        "description": (
            "Session mix shifts toward low-converting paid_social "
            "(x1.80) away from email (x0.55), organic (x0.75) and "
            "paid_search (x0.82); within-channel conversion unchanged, "
            "total sessions approximately unchanged. Pure mix effect."
        ),
        "expected_drivers": {"mix_vs_rate": "mix"},
    },
    {
        "name": "missing_paid_search_day",
        "start": "2026-06-10",
        "end": "2026-06-10",
        "description": (
            "All paid_search rows missing for one day (data-quality "
            "incident; must be flagged, not explained as a business drop)."
        ),
        "expected_drivers": {"completeness": "paid_search"},
    },
]


def _seasonality(dates: pd.DatetimeIndex) -> np.ndarray:
    """Weekly + annual seasonality, holiday peak and a gradual trend."""
    dow_factor = np.array([0.96, 0.97, 0.99, 1.00, 1.03, 1.08, 1.05])
    weekly = dow_factor[dates.dayofweek.to_numpy()]
    day_of_year = dates.dayofyear.to_numpy(dtype=float)
    annual = 1.0 + 0.025 * np.sin(2 * np.pi * (day_of_year - 30) / 365.25)
    holiday = np.where(
        (dates.month == 11) | (dates.month == 12), 1.18, 1.0
    )
    trend = 1.0 + 0.0001 * np.arange(len(dates), dtype=float)
    return weekly * annual * holiday * trend


def generate_daily_kpi(
    seed: int = SEED,
    start: str = START,
    end: str = END,
    apply_shocks: bool = True,
) -> pd.DataFrame:
    """Generate the synthetic daily KPI table deterministically."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")

    combos = pd.MultiIndex.from_product(
        [
            list(CHANNEL_SHARE),
            list(REGION_SHARE),
            list(DEVICE_SHARE),
            list(CATEGORY_SHARE),
        ],
        names=["channel", "region", "device", "category"],
    )
    combo_frame = combos.to_frame(index=False)
    share = (
        combo_frame["channel"].map(CHANNEL_SHARE).to_numpy()
        * combo_frame["region"].map(REGION_SHARE).to_numpy()
        * combo_frame["device"].map(DEVICE_SHARE).to_numpy()
        * combo_frame["category"].map(CATEGORY_SHARE).to_numpy()
    )
    base_cvr = (
        combo_frame["channel"].map(CHANNEL_CVR).to_numpy()
        * combo_frame["device"].map(DEVICE_CVR_MULT).to_numpy()
        * combo_frame["region"].map(REGION_CVR_MULT).to_numpy()
        * combo_frame["category"].map(CATEGORY_CVR_MULT).to_numpy()
    )
    base_aov = (
        combo_frame["category"].map(CATEGORY_AOV).to_numpy()
        * combo_frame["channel"].map(CHANNEL_AOV_MULT).to_numpy()
    )

    n_days, n_combos = len(dates), len(combo_frame)
    season = _seasonality(dates)
    expected_sessions = (
        BASE_DAILY_SESSIONS * season[:, None] * share[None, :]
    )
    cvr = np.broadcast_to(base_cvr[None, :], (n_days, n_combos)).copy()
    aov = np.broadcast_to(base_aov[None, :], (n_days, n_combos)).copy()

    channel = combo_frame["channel"].to_numpy()
    region = combo_frame["region"].to_numpy()
    device = combo_frame["device"].to_numpy()
    category = combo_frame["category"].to_numpy()

    def window(start_date: str, end_date: str) -> np.ndarray:
        return np.asarray(
            (dates >= pd.Timestamp(start_date))
            & (dates <= pd.Timestamp(end_date))
        )

    if apply_shocks:
        # 1. Paid-social mobile conversion drop in Europe.
        mask_days = window("2026-03-02", "2026-03-15")
        mask_cols = (
            (channel == "paid_social")
            & (device == "mobile")
            & (region == "europe")
        )
        cvr[np.ix_(mask_days, mask_cols)] *= 0.35

        # 2. Electronics price rise: AOV up, conversion down slightly.
        mask_days = window("2026-04-06", "2026-04-19")
        mask_cols = category == "electronics"
        aov[np.ix_(mask_days, mask_cols)] *= 1.25
        cvr[np.ix_(mask_days, mask_cols)] *= 0.92

        # 3. Pure traffic-mix shift (within-channel CVR unchanged).
        mask_days = window("2026-05-04", "2026-05-17")
        mix_mult = {
            "paid_social": 1.80,
            "email": 0.55,
            "organic": 0.75,
            "paid_search": 0.82,
            "direct": 1.00,
        }
        for ch, mult in mix_mult.items():
            cols = channel == ch
            expected_sessions[np.ix_(mask_days, cols)] *= mult

    sessions = rng.poisson(expected_sessions)
    cvr = np.clip(cvr, 0.0, 0.95)
    orders = rng.binomial(sessions, cvr)
    revenue_noise = rng.lognormal(mean=-0.5 * 0.04**2, sigma=0.04,
                                 size=orders.shape)
    revenue = np.round(orders * aov * revenue_noise, 2)
    revenue = np.where(orders == 0, 0.0, revenue)

    df = pd.DataFrame(
        {
            "date": np.repeat(dates.to_numpy(), n_combos),
            "channel": np.tile(channel, n_days),
            "region": np.tile(region, n_days),
            "device": np.tile(device, n_days),
            "category": np.tile(category, n_days),
            "sessions": sessions.ravel(),
            "orders": orders.ravel(),
            "revenue": revenue.ravel(),
        }
    )

    if apply_shocks:
        # 4. Missing paid_search rows for one day.
        df = df[
            ~((df["date"] == "2026-06-10")
              & (df["channel"] == "paid_search"))
        ].reset_index(drop=True)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(Path(__file__).with_name("daily_kpi.csv")),
        help="Where to write the generated CSV.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    df = generate_daily_kpi(seed=args.seed)
    df.to_csv(args.output, index=False)
    print(
        f"Wrote {len(df):,} rows "
        f"({df['date'].min().date()} to {df['date'].max().date()}) "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
