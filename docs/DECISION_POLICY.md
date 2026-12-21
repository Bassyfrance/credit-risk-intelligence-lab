# Frozen hypothetical cost policy

**Research only.** The pre-registered fairness screen was not passed, so neither model is endorsed for operational lending. Costs and decisions are hypothetical.

## Definition
Approve hypothetically when p < 1/(r+1), otherwise decline, where r is the assumed cost of approving a defaulter divided by the assumed cost of declining a non-defaulter. Correct classifications cost zero in this stylised scenario. Frozen ratios 3:1, 5:1 (primary), 10:1. Costs are dimensionless scenario units, not real currency, expected credit loss, profit or actual customer outcome. Best trivial policy is a retrospective reference (minimum observed cost of approve-all and decline-all).

Observed cost per 1,000 = 1,000 × (r × FN + FP) / n. Model-implied expected cost is computed from frozen PDs but is not a replacement for observed historical classification cost.

## Independent holdout
| model | cost_ratio | threshold | approval_rate | default_rate_among_approved | observed_cost_per_1000 | best_trivial_policy | best_trivial_cost_per_1000 | relative_saving_vs_best_trivial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2C_scorecard_F1 | 3.0000 | 0.2500 | 0.7296 | 0.1340 | 429.0386 | approve_all | 697.5147 | 0.3849 |
| B4_xgboost_F1 | 3.0000 | 0.2500 | 0.7073 | 0.1276 | 421.1903 | approve_all | 697.5147 | 0.3962 |
| B2C_scorecard_F1 | 5.0000 | 0.1667 | 0.6184 | 0.1179 | 586.6579 | decline_all | 767.4951 | 0.2356 |
| B4_xgboost_F1 | 5.0000 | 0.1667 | 0.5893 | 0.1138 | 580.4447 | decline_all | 767.4951 | 0.2437 |
| B2C_scorecard_F1 | 10.0000 | 0.0909 | 0.1815 | 0.0685 | 722.6946 | decline_all | 767.4951 | 0.0584 |
| B4_xgboost_F1 | 10.0000 | 0.0909 | 0.2799 | 0.0783 | 728.5808 | decline_all | 767.4951 | 0.0507 |

## Paired cost differences
Positive scorecard-minus-XGBoost differences favour XGBoost. Relative difference uses the scorecard cost as denominator.
| cost_ratio | contrast | estimate | ci_lower | ci_upper | valid_bootstrap | relative_estimate | relative_ci_lower | relative_ci_upper | relative_valid_bootstrap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3.0000 | Scorecard minus XGBoost; positive favors XGBoost | 7.8483 | -8.5693 | 23.8580 | 2000.0000 | 0.0183 | -0.0210 | 0.0550 | 2000.0000 |
| 5.0000 | Scorecard minus XGBoost; positive favors XGBoost | 6.2132 | -22.1370 | 33.0917 | 2000.0000 | 0.0106 | -0.0389 | 0.0545 | 2000.0000 |
| 10.0000 | Scorecard minus XGBoost; positive favors XGBoost | -5.8862 | -52.7577 | 40.5828 | 2000.0000 | -0.0081 | -0.0742 | 0.0552 | 2000.0000 |

Primary relative cost improvement: 1.06%, interval -3.89% to 5.45%. The original CR4 selection required >5% improvement plus a paired CI excluding zero and calibration guardrail; XGBoost did not meet the CR4 cost criterion. Holdout results cannot select a new champion.

The non-endorsement decision remains binding regardless of cost. Under extreme 10:1 assumptions, both models only marginally outperform the best trivial policy; this does not establish commercial viability.
