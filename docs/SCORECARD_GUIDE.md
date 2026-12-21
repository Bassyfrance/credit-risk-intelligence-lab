# Points scorecard and explanation guide

**Research only.** The pre-registered fairness screen was not passed, so neither model is endorsed for operational lending. Costs and decisions are hypothetical.

## Scaling
Reference score 600 at good-to-default odds 20:1; 20 points to double good-to-default odds (PDO=20).
For exact score S, odds_good_to_bad = 20 × 2^((S − 600)/20), PD = 1/(1 + odds_good_to_bad).
Higher scores indicate lower model PD; use unrounded exact points for PD and threshold comparisons. At 5:1 the PD threshold is 1/6, equivalent to good:bad odds of 5:1 and an exact score of 560; decline if PD >= 1/6 (score <= 560 subject to floating-point representation). Use PD comparison in code.

All 11 logistic coefficients were positive under the chosen WoE convention. Coarse classing combined sparse positive-delay statuses and imposed monotonicity only on designated delay categories; other learnt shapes need not be monotonic.

## Archived points
The [frozen scorecard points table](../evidence/scorecard_points.csv) contains the original exact-contribution values. Use the CSV rather than rounded display values for score reconstruction.

## Explanation reporting policy
The research model explanation measures loss relative to a feature's highest-points bin, not causal effects or customer advice. Retain contributions losing at least five exact points; suppress ambiguous codes (including -1/-2 repayment-status reporting as specified by the frozen mapping), deduplicate overlapping concepts, display at most three. Five points corresponds to about 1.19 times default odds holding all other contributions fixed. Do not invent directions or infer missed payments from zero payments. A missing ratio does not establish inactivity. Use the exact verified frozen edges, not estimated ranges.

Decision-validation explanation coverage:
| material_concepts | declines | share |
| --- | --- | --- |
| 0.0000 | 0.0000 | 0.0000 |
| 1.0000 | 11.0000 | 0.0099 |
| 2.0000 | 72.0000 | 0.0647 |
| 3.0000 | 1030.0000 | 0.9254 |

Cross-model explanation family agreement (joint hypothetical declines; different reference baselines and units):
| jointly_declined | top1_agreement_valid_n | top1_agreement_rate | mean_top3_overlap | jaccard_valid_n | mean_top3_jaccard | no_overlap_count | no_overlap_rate | no_scorecard_reason | no_xgboost_reason | both_empty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1011.0000 | 1011.0000 | 0.5035 | 2.0257 | 1011.0000 | 0.5903 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

The approved reporting mapping is [dashboard_reason_mapping.csv](../evidence/reason_mapping.csv). No real-client reason records are exported. A display reason does not establish blame, fairness, or legal sufficiency.

Final holdout score-to-PD reconstruction maximum absolute error: 9.99e-16.
