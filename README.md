# Credit Risk Intelligence Lab

[![Research dashboard checks](https://github.com/Bassyfrance/credit-risk-intelligence-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Bassyfrance/credit-risk-intelligence-lab/actions/workflows/tests.yml)

**Live research dashboard:** [Credit Risk Intelligence Lab](https://credit-risk-intelligence-lab.streamlit.app/)

**Calibrated, explainable and fairness-audited credit card default prediction, evaluated under pre-specified rules.**

Basil Nwozaku · Independent portfolio project

An interpretable 11-characteristic points scorecard and a 30-feature XGBoost challenger, built on 30,000 historical (2005) Taiwanese credit card accounts. Models, evaluation protocols and evidence were fingerprinted at their respective freezes using SHA-256.

## Key results — independent holdout (3,058 accounts; 711 defaults)

- **Predictive ranking:** scorecard ROC-AUC 0.764 vs XGBoost 0.768. The paired AUC interval includes zero; equivalence was not tested. XGBoost has higher average precision (+0.025, CI +0.004, +0.043) and lower Brier score (−0.0025, CI −0.0045, −0.0004).
- **Calibration without post-processing:** mean predicted PD 22.4% (scorecard) and 22.4% (XGBoost) vs observed 23.3%; slopes 0.95 and 0.91. Identity calibration was retained after comparing alternatives.
- **Hypothetical decision costs:** at 5:1, scorecard costs were 23.6% below decline-all, the best trivial reference. XGBoost's relative improvement over the scorecard was +1.1% (−3.9% to +5.4%); no statistically clear cost advantage.
- **Fairness screen:** Independent holdout (descriptive only): Scorecard, under-30 vs 30–39: +5.6 pp (95% CI +1.2 to +9.9 pp; validation flag replicated). XGBoost, under-30 vs 30–39: +7.0 pp (95% CI +2.3 to +11.4 pp; meets descriptive holdout screening rule). XGBoost, male vs female: +4.4 pp (95% CI +0.7 to +8.5 pp; does not meet screening rule; interval remains positive). Neither model is endorsed. These are pointwise screens, not causal or legal findings.
- **Subgroup calibration:** Under-30 accounts had higher observed default prevalence than ages 30–39 on decision validation (22.88% vs 20.53%), but lower prevalence on the independent holdout (21.81% vs 23.43%). Both models nevertheless show positive estimated under-30 wrong-decline gaps on both partitions. On the holdout the scorecard and XGBoost overpredict under-30 mean default prevalence by +2.21 pp and +1.92 pp, respectively; both underpredict the reference group (-2.49 pp, -2.40 pp). The relative calibration disparities (under-30 minus 30–39) are +4.70 pp for the scorecard and +4.32 pp for XGBoost. These group-level estimates are consistent with the observed wrong-decline disparities despite the lower holdout prevalence for under-30 accounts. Mean PD includes all accounts; the wrong-decline rate is conditional on observed non-default. Group calibration estimates are descriptive, without intervals in this report; they are not causal findings or proof that miscalibration caused wrong declines. Neither model is endorsed for operational lending.
- **Explainability:** on decision validation, all 1,113 hypothetical scorecard declines received one to three distinct material explanation concepts; 1,030 (92.5%) received three.

> **Research only.** The pre-registered fairness screen was not passed, so neither model is endorsed for operational lending. Costs and decisions are hypothetical. The data are historical, and findings are not evidence of legal compliance or causal discrimination.

## Model comparison

| Metric | Scorecard | XGBoost | XGBoost − scorecard (paired 95% CI) |
|---|---:|---:|---:|
| ROC-AUC | 0.764 | 0.768 | +0.004 (−0.004, +0.013) |
| Average precision | 0.527 | 0.552 | +0.025 (+0.004, +0.043) |
| KS | 0.416 | 0.428 | +0.012 (−0.007, +0.035) |
| Brier score ↓ | 0.1445 | 0.1420 | −0.0025 (−0.0045, −0.0004) |
| Log loss ↓ | 0.455 | 0.449 | −0.006 (−0.011, +0.000) |
| ECE (10 bins) ↓ | 0.019 | 0.021 | +0.002 (−0.010, +0.012) |

Intervals are pointwise percentile intervals (2,000 paired financial-profile cluster bootstrap draws). No multiple-comparison adjustment or equivalence test was pre-specified.

![Holdout decision costs](figures/decision_costs.png)

![Independent holdout predictive performance](figures/holdout_performance.png)

![Calibration and bin support](figures/calibration_support.png)

The highest XGBoost reliability bin contains one record. Bins with fewer than 30 records are displayed for transparency but not interpreted.

## Technical approach

- **Audit first:** PAY_0 has a different observed coding distribution from PAY_2–PAY_6. It was kept categorical and separate from historical-delay aggregates; unverified meanings were not inferred.
- **Group-disjoint partitions:** 817 records beyond the first occurrence of an identical financial profile were identified. Identical profiles were grouped so none crossed partitions.
- **Interpretable scorecard:** WoE logistic regression, coarse classing, sign and redundancy checks, exact points scaling (600 at 20:1 good-to-default odds, PDO 20).
- **Independent evaluation:** train, model selection, calibration, decision validation and one frozen final holdout. Cost thresholds and screening rules were locked before their respective downstream evaluations.
- **Explanation and fairness audits:** demographic predictors excluded; strongest auxiliary demographic-prediction training OOF AUC was 0.594. Proxy predictability is not proof of discriminatory outcomes; subgroup disparities and distinct material reasons were reported separately.

**Tech stack:** Python · DuckDB SQL · scikit-learn · XGBoost / TreeSHAP · pandas · matplotlib

## Interactive dashboard

[Dashboard guide](DASHBOARD_GUIDE.md) — run the research-only Streamlit app locally.

## Documentation

- [Data card](docs/DATA_CARD.md) — source, partitions and feature rules
- [Model card](docs/MODEL_CARD.md) — intended use and limitations
- [Validation report](docs/VALIDATION_REPORT.md) — all metrics, intervals and reliability-bin support
- [Fairness report](docs/FAIRNESS_REPORT.md) — both models' contrasts and proxy audits
- [Scorecard guide](docs/SCORECARD_GUIDE.md) — scaling and explanation rules
- [Decision policy](docs/DECISION_POLICY.md) — hypothetical costs and thresholds
- [Reproducibility](docs/REPRODUCIBILITY.md) — evidence verification and reproduction scope

## Package structure

```text
credit-risk-intelligence-lab/
|-- .github/workflows/          # Automated CI
|-- .streamlit/                # Dashboard configuration
|-- docs/                      # Technical reports
|-- evidence/                  # Aggregate research evidence
|-- figures/                   # Evaluation figures
|-- pipeline/                  # Reviewed modelling source
|-- protocols/                 # Evaluation policy
|-- .gitignore
|-- streamlit_app.py           # Dashboard entry point
|-- dashboard_core.py          # Core calculations
|-- reporting_ui.py            # Reporting logic
|-- test_dashboard.py          # Core tests
|-- test_reporting_ui.py       # Interface tests
|-- verify_release.py          # Package integrity verification
|-- requirements.txt           # Pinned dashboard dependencies
|-- requirements-training.txt  # Training dependency inventory
|-- PROJECT_MANIFEST.json
|-- PIPELINE_SOURCE_MANIFEST.json
|-- PIPELINE_README.md
|-- DASHBOARD_GUIDE.md
|-- RELEASE_NOTES.md
|-- README.md
|-- LICENSE
```

## Verify the documentation package

Run from the repository directory using Python 3:

```bash
python verify_release.py
```

The repository contains aggregate evidence, evaluation figures, an interactive research dashboard and reviewed modelling source. It contains no individual account records or model binaries. `verify_release.py` checks package integrity; it does not retrain the models or rerun the independent holdout. Full end-to-end modelling reproduction in a fresh environment has not been validated.

## Data attribution

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. [Dataset and CC BY 4.0 licence](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).

Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473–2480. https://doi.org/10.1016/j.eswa.2007.12.020.

Original project software is provided under the [MIT licence](LICENSE). The source dataset retains its separate CC BY 4.0 attribution; third-party material retains its own terms.


## Explanation comparison scope

The supplementary post-hoc decision-validation comparison uses the largest adverse contribution within each family, positive SHAP only, and a 5,000-draw random-pairing benchmark preserving observed reason frequencies and set sizes. The original comparison is retained.


### Supplementary explanation findings

Among 1,011 jointly hypothetically declined decision-validation accounts, top-family agreement was 58.36%, mean top-three overlap was 2.26 versus an empirical random-pairing expectation of 1.83, and mean Jaccard similarity was 0.638. The supplementary comparison uses the largest adverse contribution within each family and positive SHAP contributions; the original family-sum comparison remains archived. The benchmark is descriptive, not a formal significance test.

## Related project

[Fraud Intelligence Lab](https://github.com/Bassyfrance/fraud-intelligence-lab) · [live app](https://fraud-intelligence-lab.streamlit.app/)

A complementary financial transaction fraud detection portfolio project.


## Modelling source

[Pipeline guide](PIPELINE_README.md) and [source lineage](PIPELINE_SOURCE_MANIFEST.json): 16 Python scripts, including portable early-stage source and byte-identical archived modelling scripts. This is not a validated end-to-end reproduction. Historical fingerprint guards remain intact; do not rerun the completed original holdout. The dashboard and GitHub tests do not execute training. The training dependency inventory is separate from pinned dashboard dependencies.
