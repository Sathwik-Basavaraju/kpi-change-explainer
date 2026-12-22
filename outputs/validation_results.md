# Validation results (measured, seeded synthetic data)

- Data: 130,992 rows, 2025-01-01 to 2026-06-30, seed 42.
- Shock-recovery checks passed: 7/7.
- All checks passed: 8/8.
- Reconciliation: max absolute error 2.10e-09 across 50 week-over-week pairs x 6 decompositions.

| Check | Expected | Observed | Passed | Detail |
|---|---|---|---|---|
| shock1_top_driver_channel | paid_social | paid_social | yes | delta=$-52,669, share=59.3% of total change |
| shock1_top_driver_device | mobile | mobile | yes | delta=$-99,240, share=111.7% of total change |
| shock1_top_driver_region | europe | europe | yes | delta=$-67,097, share=75.5% of total change |
| shock2_top_driver_category | electronics | electronics | yes | delta=$387,276, share=99.0% of total change |
| shock2_top_funnel_driver | aov | aov | yes | contribution=$496,575 |
| shock3_mix_attribution | mix share > 70% of CVR change, mix effect negative | mix share=95.0%, mix=-0.487pp, rate=-0.025pp | yes | total CVR change=-0.513pp |
| shock4_data_quality_flag | paid_search missing on 2026-06-10 flagged | is_complete=False, missing=[('2026-06-10', 'paid_search')] | yes |  |
| reconciliation_week_pairs | parts sum to total change (error < $0.01 / 1e-9 CVR) | max abs error=2.10e-09 over 50 week pairs x 6 decompositions | yes |  |

Method: each shock's first week is compared with the immediately
preceding week (same weekdays). Data is synthetic with injected
ground-truth shocks; attribution is arithmetic, not causal.
