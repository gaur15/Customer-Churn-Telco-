# Telecom Customer Churn: Risk Scoring and Retention Targeting

Real data: the public **IBM Telco Customer Churn** dataset (7,043 customers, 26.5% churned).
One script, `churn_analysis.py`, reproduces every number below.

## Questions answered
1. Who churns, and is the difference real? (hypothesis test)
2. Can a model rank customers by churn risk without data leakage? (baseline, 5-fold CV, held-out test)
3. If retention can only reach 20% of customers, who should that be, and how much does it capture?

## Run it
```bash
pip install -r requirements.txt
python churn_analysis.py   # prints results; writes results.json, gains_chart.png, risk_scores_for_dashboard.csv
```
`risk_scores_for_dashboard.csv` (risk tiers per customer) can be loaded into Power BI or Looker.

## Results (all measured by the script)
**Who churns:** month-to-month contracts churn at **42.7%** vs **2.8%** for two-year contracts
(two-proportion z-test, z = 29.7, p < 0.001).

**Model comparison (5-fold stratified CV on 75% training split, ROC-AUC):**
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.844 ± 0.015 |
| Random Forest | 0.844 ± 0.014 |
| Gradient Boosting | 0.844 ± 0.013 |

The three models tie, so the simple, interpretable Logistic Regression is a perfectly good choice.
Gradient Boosting was selected by a tiny margin and scored **ROC-AUC 0.846** (95% bootstrap CI in `results.json`)
and **PR-AUC 0.656** (random baseline 0.265) on the 25% held-out test set.

**Retention targeting (test set, 1,761 customers):**
| Contact the riskiest | Churners captured | Lift vs random | Monthly revenue at risk captured |
|---|---|---|---|
| 10% | 28.3% | 2.8x | 30.6% |
| **20%** | **50.3%** | **2.5x** | **53.8%** |
| 30% | 66.4% | 2.2x | 69.3% |

Risk tiers: High-risk customers churned at **72.0%**, Medium **41.8%**, Low **8.8%**.

## Method notes
- All preprocessing (imputation, scaling, encoding) sits inside an sklearn `Pipeline`, so it is fit on training data only.
- 11 blank `TotalCharges` values are treated as missing and imputed with the training median.
- The test set is used once, after the model is chosen with cross-validation.

## Limitations
- Single public dataset; no time dimension, so it cannot test performance drift.
- Revenue figures use monthly charges as a proxy; real lifetime value would be better.
- No intervention data: this ranks risk but cannot say whether an offer would change behavior (needs an A/B test).
