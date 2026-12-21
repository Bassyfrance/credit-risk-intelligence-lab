# Data card

**Research only.** The pre-registered fairness screen was not passed, so neither model is endorsed for operational lending. Costs and decisions are hypothetical.

## Provenance and scope
Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. UCI describes the dataset as CC BY 4.0: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients.

Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2), 2473–2480. https://doi.org/10.1016/j.eswa.2007.12.020.

The historical dataset contains 30,000 Taiwanese credit card accounts, with six monthly histories and a next-month binary default label. It is a single flat source table; the 180,000 client-month rows are a reshape, not a multi-table relational source. No real EAD, LGD, profit, loan origination decision or counterfactual lending outcome is supplied. The historical cohort cannot represent current UK or global borrowers.

## Frozen partitions (previously audited counts)
| Partition | Records | Defaults |
|---|---:|---:|
| Train | 17,959 | 3,967 |
| Model selection | 2,984 | 623 |
| Calibration | 3,014 | 681 |
| Decision validation | 2,985 | 654 |
| Holdout | 3,058 | 711 |

Stratified group allocation, seed 42, with identical raw financial profiles grouped together. The original profile audit identified 29,183 distinct profiles, including 817 records beyond the first occurrence; the CR0.2 audit reported 85 under its identical-profiles-with-different-targets measure. Group separation prevents the same financial profile crossing partitions. No chronological client-level split is available; monthly history has an internal order only.

## Feature policy
ID is an identifier, outcome a label. Sex, education, marriage and age are audit-only. 19 raw financial predictors feed the approved financial feature engineering; 30 corrected engineered variables exclude all four demographics. PAY_0 is kept separately as categorical; prior status aggregates use PAY_2–PAY_6. Undocumented repayment codes -2 and 0 remain recorded categories, not inferred behaviours. Negative bills and utilisation over 100% are observed values, not automatically invalid. The aggregate payment-to-positive-bill ratio does not pair individual months; absence of positive bills yields missing ratio. Unknown education/marriage codes are documented but excluded from predictors.

## Limitations
Duplicate profiles need not represent identical persons; historical selection bias, ambiguous codes, and absent temporal/external validation constrain interpretation. The outcome is observed default in the dataset, not an individual causal probability or loan approval target.

No row-level data is included in this documentation package. The data license is distinct from the project code license, which must be selected by the author before public release.
