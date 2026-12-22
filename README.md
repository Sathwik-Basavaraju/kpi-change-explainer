# KPI Change Explainer

An analytics engine that explains *why* a KPI moved — decomposing an
e-commerce revenue change into segment contributions, funnel drivers
(sessions × conversion rate × AOV), and mix-vs-rate effects, with exact
reconciliation, statistical guardrails, and a plain-English narrative
built only from computed values.

**Measured validation (seeded synthetic data, injected ground truth):**
the explainer recovers the true top driver in **7/7 injected-shock
checks**; a pure traffic-mix shift is attributed **95.0% to mix**
(−0.487pp of a −0.513pp conversion change); decomposition parts
reconcile to the total change with max absolute error **2.10e-09**
across 50 week-over-week pairs × 6 decompositions. Full results:
[`outputs/validation_results.md`](outputs/validation_results.md).

> Data is synthetic (see [`DATA_SCHEMA.md`](DATA_SCHEMA.md)). The
> injected shocks are the point: they provide ground truth that real
> data cannot. Attribution here is arithmetic — it shows which segments
> and funnel factors account for the change, not proof of cause.

## What it answers

A stakeholder sees revenue down week-over-week and asks "why?" Instead
of manual pivot tables, the tool returns:

- **Segment drivers** — channel / region / device / category
  contributions in currency and share of the total change (shares sum
  to 100%, no residual bucket).
- **Funnel drivers** — how much came from session volume vs. conversion
  rate vs. average order value (exact Shapley allocation).
- **Mix vs. rate** — how much of the conversion change is traffic-mix
  shift ("who showed up") vs. within-segment performance (Bennet
  decomposition, exact).
- **Guardrails** — two-proportion significance test with effect size,
  minimum-sample handling, Simpson's-paradox warning, and a
  data-completeness flag so a missing-data day is reported as a data
  incident, not a business drop.
- **Narrative** — 3–6 template sentences filled only with computed,
  tested numbers. No LLM-generated explanations.

Example (injected paid-social mobile Europe conversion drop):

> Revenue fell $88,879 (-1.3%) week-over-week (2026-03-02 to 2026-03-08
> vs. 2026-02-23 to 2026-03-01), from $6,639,177 to $6,550,298. By
> channel, the largest contributor was paid_social (-$52,669, 59% of
> the total change). … In funnel terms (sessions x conversion x AOV),
> conversion rate accounted for -$88,522 of the change.

Full example: [`outputs/example_explanation.md`](outputs/example_explanation.md).

## Quickstart

```bash
pip install -r requirements.txt

# Tests (18 tests; also runnable with pytest -q)
python -m unittest discover -s tests -v

# Validation against injected shocks -> outputs/
python scripts/run_validation.py

# Dashboard (data is generated deterministically if no CSV exists)
streamlit run app.py

# Optional: materialise the synthetic dataset as CSV
python data/generate_data.py
```

In the dashboard, try week-ending **2026-03-08** (conversion drop),
**2026-04-12** (electronics price rise), **2026-05-10** (traffic-mix
shift), or **2026-06-14** (missing-data day). Comparisons: prior week
or same week last year.

## Method

| Question | Method |
|---|---|
| Which segments drove the change? | Additive contribution: segment Δ ÷ total Δ; contributions sum to the total exactly |
| Traffic, conversion, or basket size? | Shapley allocation of revenue = sessions × CVR × AOV over all factor orderings; parts sum exactly to Δ revenue |
| Mix shift or real performance? | Bennet mix-vs-rate decomposition of overall CVR = Σ wᵢrᵢ; mix + rate = Δ CVR exactly |
| Is the move real or noise? | Two-proportion z-test + effect size + minimum-sample and small-effect verdicts |
| Anything misleading? | Simpson's-paradox check; per-day completeness check against expected dimension values |

Every decomposition asserts reconciliation on each run.

## Validation design

Synthetic daily data (130,992 rows, 2025-01-01 to 2026-06-30, seed 42)
with four injected shocks: a segment conversion drop, a category price
rise, a pure traffic-mix shift, and a missing-rows day. Each shock's
first week is compared with the immediately preceding week (same
weekdays, so weekly seasonality cancels), and the recovered top driver
is checked against the known ground truth. See
[`DATA_SCHEMA.md`](DATA_SCHEMA.md) for shock definitions and
[`outputs/validation_results.md`](outputs/validation_results.md) for
the measured results table.

## Repo structure

```text
kpi-change-explainer/
├── app.py                     # Streamlit dashboard (waterfall, drivers, narrative)
├── DATA_SCHEMA.md             # fields, grain, injected shocks
├── data/generate_data.py      # seeded synthetic data generator
├── src/
│   ├── decomposition.py       # segment / funnel (Shapley) / mix-vs-rate
│   ├── guardrails.py          # significance, Simpson's, completeness
│   ├── narrative.py           # template narrative from computed values
│   ├── explain.py             # end-to-end period explanation
│   └── queries.sql            # optional DuckDB aggregation layer
├── scripts/run_validation.py  # shock-recovery validation -> outputs/
├── outputs/                   # measured validation + example explanation
└── tests/                     # unittest suite (pytest-compatible)
```

Stack: Python, pandas, NumPy, Streamlit, Plotly. Core logic depends
only on pandas/NumPy; Streamlit/Plotly are dashboard-only.

## Limitations

- **Attribution ≠ causation.** Decompositions allocate the observed
  change arithmetically; they do not identify causal effects.
- **Synthetic data.** Shock recovery is measured against injected
  ground truth, which validates the method, not performance on any
  real business's data.
- **One KPI family.** MVP covers e-commerce revenue/conversion; other
  KPIs (e.g. SaaS MRR/NRR) would reuse the same decomposition core.
- Contribution shares can exceed 100% or be negative when segments
  offset each other — that is correct arithmetic and is shown as-is.

## Related projects

- [`nrr-data-warehouse`](https://github.com/Sathwik-Basavaraju/nrr-data-warehouse)
  — governed KPI definitions (the "what").
- [`realtime-rideshare-analytics-gcp`](https://github.com/Sathwik-Basavaraju/realtime-rideshare-analytics-gcp)
  — live anomaly alerts (the "when").
- This repo — driver explanation (the "why").
