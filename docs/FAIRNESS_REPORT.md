# Fairness and proxy audit

**Research only.** The pre-registered fairness screen was not passed, so neither model is endorsed for operational lending. Costs and decisions are hypothetical.

## Scope
Sex (male versus female) and age (<30, 40–49, 50+ versus 30–39) were audited at the frozen 5:1 research threshold. Default is the positive class; FPR is the fraction of non-defaulting clients hypothetically declined, TPR the fraction of defaulting clients hypothetically declined. Minimum support 30 non-defaults and 30 defaults, 1,900 of 2,000 successful draws. Screen: absolute point estimate greater than 5 percentage points and pointwise CI excludes zero. This does not require the CI to exclude the 5-point boundary. 16 pointwise primary FPR/TPR contrasts across both models; no multiplicity correction was pre-specified; independent descriptive replication is not a legal finding.

## Original flags and independent replication
| model | group | reference | metric | estimate_decision_validation | ci_lower_decision_validation | ci_upper_decision_validation | estimate_holdout | ci_lower_holdout | ci_upper_holdout | same_direction_screen_replication |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B4_xgboost_F1 | Male | Female | FPR | 0.0510 | 0.0088 | 0.0916 | 0.0439 | 0.0067 | 0.0847 | No |
| B2C_scorecard_F1 | Under 30 | 30–39 | FPR | 0.0595 | 0.0143 | 0.1041 | 0.0563 | 0.0119 | 0.0992 | Yes |

Scorecard under-30 disparity replicated by the frozen criterion. XGBoost's male–female disparity was below the point-estimate threshold on holdout but remains positive with a pointwise interval excluding zero. No absence of disparity claim is justified.

## Holdout group metrics (primary groups)
| model | dimension | group | support_30_30 | exploratory | suppressed_group | records | defaults | nondefaults | observed_default_rate | approval_rate | default_rate_among_approved | TPR | FPR | mean_PD | calibration_gap_mean_PD_minus_observed_rate | Brier_score | ROC_AUC | approved_count | adverse_impact_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2C_scorecard_F1 | sex | Female | Yes | No | No | 1847.0000 | 391.0000 | 1456.0000 | 0.2117 | 0.6340 | 0.1110 | 0.6675 | 0.2850 | 0.2158 | 0.0041 | 0.1320 | 0.7670 | 1171.0000 | 1.0000 |
| B2C_scorecard_F1 | sex | Male | Yes | No | No | 1211.0000 | 320.0000 | 891.0000 | 0.2642 | 0.5945 | 0.1292 | 0.7094 | 0.2963 | 0.2377 | -0.0265 | 0.1636 | 0.7565 | 720.0000 | 0.9378 |
| B2C_scorecard_F1 | age | Under 30 | Yes | No | No | 972.0000 | 212.0000 | 760.0000 | 0.2181 | 0.5854 | 0.0967 | 0.7406 | 0.3237 | 0.2402 | 0.0221 | 0.1379 | 0.7752 | 569.0000 | 0.9045 |
| B2C_scorecard_F1 | age | 30–39 | Yes | No | No | 1148.0000 | 269.0000 | 879.0000 | 0.2343 | 0.6472 | 0.1332 | 0.6320 | 0.2673 | 0.2094 | -0.0249 | 0.1456 | 0.7512 | 743.0000 | 1.0000 |
| B2C_scorecard_F1 | age | 40–49 | Yes | No | No | 683.0000 | 166.0000 | 517.0000 | 0.2430 | 0.6179 | 0.1232 | 0.6867 | 0.2843 | 0.2205 | -0.0225 | 0.1478 | 0.7626 | 422.0000 | 0.9547 |
| B2C_scorecard_F1 | age | 50+ | Yes | No | No | 255.0000 | 64.0000 | 191.0000 | 0.2510 | 0.6157 | 0.1083 | 0.7344 | 0.2670 | 0.2430 | -0.0080 | 0.1562 | 0.8043 | 157.0000 | 0.9513 |
| B4_xgboost_F1 | sex | Female | Yes | No | No | 1847.0000 | 391.0000 | 1456.0000 | 0.2117 | 0.6156 | 0.1073 | 0.6880 | 0.3029 | 0.2133 | 0.0016 | 0.1312 | 0.7708 | 1137.0000 | 1.0000 |
| B4_xgboost_F1 | sex | Male | Yes | No | No | 1211.0000 | 320.0000 | 891.0000 | 0.2642 | 0.5491 | 0.1248 | 0.7406 | 0.3468 | 0.2402 | -0.0241 | 0.1585 | 0.7603 | 665.0000 | 0.8920 |
| B4_xgboost_F1 | age | Under 30 | Yes | No | No | 972.0000 | 212.0000 | 760.0000 | 0.2181 | 0.5535 | 0.0948 | 0.7594 | 0.3592 | 0.2373 | 0.0192 | 0.1354 | 0.7768 | 538.0000 | 0.8825 |
| B4_xgboost_F1 | age | 30–39 | Yes | No | No | 1148.0000 | 269.0000 | 879.0000 | 0.2343 | 0.6272 | 0.1319 | 0.6468 | 0.2890 | 0.2103 | -0.0240 | 0.1451 | 0.7542 | 720.0000 | 1.0000 |
| B4_xgboost_F1 | age | 40–49 | Yes | No | No | 683.0000 | 166.0000 | 517.0000 | 0.2430 | 0.5886 | 0.1119 | 0.7289 | 0.3095 | 0.2199 | -0.0232 | 0.1445 | 0.7744 | 402.0000 | 0.9385 |
| B4_xgboost_F1 | age | 50+ | Yes | No | No | 255.0000 | 64.0000 | 191.0000 | 0.2510 | 0.5569 | 0.0986 | 0.7812 | 0.3298 | 0.2456 | -0.0054 | 0.1468 | 0.8046 | 142.0000 | 0.8879 |

## Holdout primary contrasts
| model | dimension | group | reference | metric | group_default_rate | reference_default_rate | eligible_30_30 | inconclusive | absolute_flag | estimate | ci_lower | ci_upper | valid_bootstrap | precision_interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2C_scorecard_F1 | sex | Male | Female | FPR | 0.2642 | 0.2117 | Yes | No | No | 0.0113 | -0.0250 | 0.0500 | 2000.0000 | Pointwise descriptive interval |
| B2C_scorecard_F1 | sex | Male | Female | TPR | 0.2642 | 0.2117 | Yes | No | No | 0.0419 | -0.0282 | 0.1090 | 2000.0000 | Insufficient precision to rule out a material gap |
| B4_xgboost_F1 | sex | Male | Female | FPR | 0.2642 | 0.2117 | Yes | No | No | 0.0439 | 0.0067 | 0.0847 | 2000.0000 | Pointwise descriptive interval |
| B4_xgboost_F1 | sex | Male | Female | TPR | 0.2642 | 0.2117 | Yes | No | No | 0.0526 | -0.0107 | 0.1189 | 2000.0000 | Insufficient precision to rule out a material gap |
| B2C_scorecard_F1 | age | Under 30 | 30–39 | FPR | 0.2181 | 0.2343 | Yes | No | Yes | 0.0563 | 0.0119 | 0.0992 | 2000.0000 | Pointwise descriptive interval |
| B2C_scorecard_F1 | age | Under 30 | 30–39 | TPR | 0.2181 | 0.2343 | Yes | No | Yes | 0.1086 | 0.0280 | 0.1960 | 2000.0000 | Pointwise descriptive interval |
| B4_xgboost_F1 | age | Under 30 | 30–39 | FPR | 0.2181 | 0.2343 | Yes | No | Yes | 0.0702 | 0.0231 | 0.1137 | 2000.0000 | Pointwise descriptive interval |
| B4_xgboost_F1 | age | Under 30 | 30–39 | TPR | 0.2181 | 0.2343 | Yes | No | Yes | 0.1126 | 0.0303 | 0.2014 | 2000.0000 | Pointwise descriptive interval |
| B2C_scorecard_F1 | age | 40–49 | 30–39 | FPR | 0.2430 | 0.2343 | Yes | No | No | 0.0170 | -0.0331 | 0.0648 | 2000.0000 | Insufficient precision to rule out a material gap |
| B2C_scorecard_F1 | age | 40–49 | 30–39 | TPR | 0.2430 | 0.2343 | Yes | No | No | 0.0548 | -0.0361 | 0.1451 | 2000.0000 | Insufficient precision to rule out a material gap |
| B4_xgboost_F1 | age | 40–49 | 30–39 | FPR | 0.2430 | 0.2343 | Yes | No | No | 0.0205 | -0.0313 | 0.0711 | 2000.0000 | Insufficient precision to rule out a material gap |
| B4_xgboost_F1 | age | 40–49 | 30–39 | TPR | 0.2430 | 0.2343 | Yes | No | No | 0.0821 | -0.0034 | 0.1696 | 2000.0000 | Insufficient precision to rule out a material gap |
| B2C_scorecard_F1 | age | 50+ | 30–39 | FPR | 0.2510 | 0.2343 | Yes | No | No | -0.0003 | -0.0738 | 0.0757 | 2000.0000 | Insufficient precision to rule out a material gap |
| B2C_scorecard_F1 | age | 50+ | 30–39 | TPR | 0.2510 | 0.2343 | Yes | No | No | 0.1024 | -0.0282 | 0.2170 | 2000.0000 | Insufficient precision to rule out a material gap |
| B4_xgboost_F1 | age | 50+ | 30–39 | FPR | 0.2510 | 0.2343 | Yes | No | No | 0.0409 | -0.0357 | 0.1185 | 2000.0000 | Insufficient precision to rule out a material gap |
| B4_xgboost_F1 | age | 50+ | 30–39 | TPR | 0.2510 | 0.2343 | Yes | No | Yes | 0.1344 | 0.0064 | 0.2493 | 2000.0000 | Pointwise descriptive interval |

## Proxy evidence (separate auxiliary models, training OOF)
| target | auxiliary_model | records | folds | roc_auc | balanced_accuracy | interpretation_band |
| --- | --- | --- | --- | --- | --- | --- |
| sex | dummy | 17959.0000 | 5.0000 | 0.4951 | 0.5000 | weak |
| sex | logistic | 17959.0000 | 5.0000 | 0.5609 | 0.5136 | weak |
| sex | gradient_boosting | 17959.0000 | 5.0000 | 0.5938 | 0.5475 | weak |
| age | dummy | 17959.0000 | 5.0000 | 0.4903 | 0.2500 | weak |
| age | logistic | 17959.0000 | 5.0000 | 0.5801 | 0.3148 | weak |
| age | gradient_boosting | 17959.0000 | 5.0000 | 0.5892 | 0.3129 | weak |

## Frozen-score separation (decision validation)
| model | target | positive_group | raw_auc | raw_ci_lower | raw_ci_upper | raw_valid_bootstrap | separation_band | estimate | ci_lower | ci_upper | valid_bootstrap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2C_scorecard_F1 | sex | Male | 0.5353 | 0.5139 | 0.5581 | 2000.0000 | weak | 0.5353 | 0.5139 | 0.5581 | 2000.0000 |
| B2C_scorecard_F1 | age | Under 30 | 0.5452 | 0.5221 | 0.5668 | 2000.0000 | weak | 0.5452 | 0.5221 | 0.5668 | 2000.0000 |
| B2C_scorecard_F1 | age | 30–39 | 0.4616 | 0.4397 | 0.4833 | 2000.0000 | weak | 0.5384 | 0.5167 | 0.5603 | 2000.0000 |
| B2C_scorecard_F1 | age | 40–49 | 0.4792 | 0.4550 | 0.5039 | 2000.0000 | weak | 0.5208 | 0.5015 | 0.5450 | 2000.0000 |
| B2C_scorecard_F1 | age | 50+ | 0.5349 | 0.4967 | 0.5730 | 2000.0000 | weak | 0.5349 | 0.5036 | 0.5730 | 2000.0000 |
| B2C_scorecard_F1 | age | Macro separation | NA | NA | NA | NA | weak | 0.5348 | 0.5200 | 0.5502 | 2000.0000 |
| B4_xgboost_F1 | sex | Male | 0.5403 | 0.5195 | 0.5626 | 2000.0000 | weak | 0.5403 | 0.5195 | 0.5626 | 2000.0000 |
| B4_xgboost_F1 | age | Under 30 | 0.5362 | 0.5138 | 0.5578 | 2000.0000 | weak | 0.5362 | 0.5138 | 0.5578 | 2000.0000 |
| B4_xgboost_F1 | age | 30–39 | 0.4630 | 0.4408 | 0.4847 | 2000.0000 | weak | 0.5370 | 0.5153 | 0.5592 | 2000.0000 |
| B4_xgboost_F1 | age | 40–49 | 0.4888 | 0.4650 | 0.5133 | 2000.0000 | weak | 0.5112 | 0.5005 | 0.5350 | 2000.0000 |
| B4_xgboost_F1 | age | 50+ | 0.5350 | 0.4969 | 0.5726 | 2000.0000 | weak | 0.5350 | 0.5037 | 0.5726 | 2000.0000 |
| B4_xgboost_F1 | age | Macro separation | NA | NA | NA | NA | weak | 0.5299 | 0.5171 | 0.5454 | 2000.0000 |

Predictability of demographics does not establish that a feature caused discrimination. Credit limit is lender-set and may reflect prior decisions. Existing group default prevalence and calibration can differ; error parity and within-group calibration are not equivalent requirements. Intersectional observations are exploratory and small cells are suppressed according to the frozen policy.

![Decision-validation fairness contrasts](../figures/decision_validation_fairness.png)

## Decision
The non-endorsement decision was set before holdout; explainability and holdout replication cannot reverse it. No group thresholds, mitigation or XGBoost promotion. Any mitigation requires a new protocol with a new independent test set.


## Supplementary descriptive age calibration reporting

Independent holdout (descriptive only): Scorecard, under-30 vs 30–39: +5.6 pp (95% CI +1.2 to +9.9 pp; validation flag replicated). XGBoost, under-30 vs 30–39: +7.0 pp (95% CI +2.3 to +11.4 pp; meets descriptive holdout screening rule). XGBoost, male vs female: +4.4 pp (95% CI +0.7 to +8.5 pp; does not meet screening rule; interval remains positive). Neither model is endorsed. These are pointwise screens, not causal or legal findings.

Decision validation: Scorecard, under-30 vs 30–39: +6.0 pp (95% CI +1.4 to +10.4 pp; meets pointwise screening rule). XGBoost, under-30 vs 30–39: +4.7 pp (95% CI +0.2 to +9.5 pp; does not meet screening rule; interval remains positive). XGBoost, male vs female: +5.1 pp (95% CI +0.9 to +9.2 pp; meets pointwise screening rule). Neither model is endorsed. These are pointwise screens, not causal or legal findings.

Under-30 accounts had higher observed default prevalence than ages 30–39 on decision validation (22.88% vs 20.53%), but lower prevalence on the independent holdout (21.81% vs 23.43%). Both models nevertheless show positive estimated under-30 wrong-decline gaps on both partitions. On the holdout the scorecard and XGBoost overpredict under-30 mean default prevalence by +2.21 pp and +1.92 pp, respectively; both underpredict the reference group (-2.49 pp, -2.40 pp). The relative calibration disparities (under-30 minus 30–39) are +4.70 pp for the scorecard and +4.32 pp for XGBoost. These group-level estimates are consistent with the observed wrong-decline disparities despite the lower holdout prevalence for under-30 accounts. Mean PD includes all accounts; the wrong-decline rate is conditional on observed non-default. Group calibration estimates are descriptive, without intervals in this report; they are not causal findings or proof that miscalibration caused wrong declines. Neither model is endorsed for operational lending.

| Model | Age band | Accounts | Observed default | Mean PD | Gap (pp) |
|---|---|---:|---:|---:|---:|
| Scorecard | Under 30 | 972 | 21.81% | 24.02% | +2.21 |
| Scorecard | 30–39 | 1148 | 23.43% | 20.94% | -2.49 |
| Scorecard | 40–49 | 683 | 24.30% | 22.05% | -2.25 |
| Scorecard | 50+ | 255 | 25.10% | 24.30% | -0.80 |
| XGBoost | Under 30 | 972 | 21.81% | 23.73% | +1.92 |
| XGBoost | 30–39 | 1148 | 23.43% | 21.03% | -2.40 |
| XGBoost | 40–49 | 683 | 24.30% | 21.99% | -2.32 |
| XGBoost | 50+ | 255 | 25.10% | 24.56% | -0.54 |

The table is independent-holdout descriptive reporting from existing frozen aggregate metrics. No new uncertainty estimates, model fitting, threshold alteration or holdout predictions were made.
