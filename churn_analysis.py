"""Customer churn analysis on the public IBM Telco dataset (7,043 customers).

Answers, in order:
  1. How big is the churn problem, and who churns?     (EDA + hypothesis test)
  2. Can a model rank customers by churn risk?         (leakage-safe pipeline, baseline, CV, test)
  3. If we can only contact 20% of customers, who?     (top-tier capture, lift, revenue at risk)

Run:  python churn_analysis.py
"""
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
res = {}

# ---------- load + clean ----------
df = pd.read_csv("data/telco.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")   # 11 blank strings -> NaN
df["churn"] = (df["Churn"] == "Yes").astype(int)
res["customers"] = len(df)
res["churn_rate"] = df["churn"].mean()
print(f"{len(df):,} customers, churn rate {df['churn'].mean():.1%}")

# ---------- 1. who churns? + hypothesis test ----------
by_contract = df.groupby("Contract")["churn"].agg(["mean", "count"])
print(by_contract.round(3))
m = df[df.Contract == "Month-to-month"]["churn"]
t = df[df.Contract == "Two year"]["churn"]
pooled = (m.sum() + t.sum()) / (len(m) + len(t))
z = (m.mean() - t.mean()) / math.sqrt(pooled * (1 - pooled) * (1 / len(m) + 1 / len(t)))
p_val = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
res["churn_month_to_month"] = m.mean(); res["churn_two_year"] = t.mean()
res["contract_z"] = z; res["contract_p"] = p_val
print(f"Month-to-month {m.mean():.1%} vs two-year {t.mean():.1%}: z={z:.1f}, p={'<0.001' if p_val < 0.001 else round(p_val, 4)}")

# ---------- 2. model (all preprocessing inside the pipeline = no leakage) ----------
features = df.drop(columns=["customerID", "Churn", "churn"])
y = df["churn"].values
num = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
cat = [c for c in features.columns if c not in num]
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])
X_tr, X_te, y_tr, y_te = train_test_split(features, y, test_size=0.25, stratify=y, random_state=SEED)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
cv_scores = {}
for name, mdl in models.items():
    s = cross_val_score(Pipeline([("prep", prep), ("m", mdl)]), X_tr, y_tr, cv=cv, scoring="roc_auc")
    cv_scores[name] = (s.mean(), s.std())
    print(f"{name:20s} 5-fold CV ROC-AUC {s.mean():.3f} ± {s.std():.3f}")
res["cv_roc_auc"] = {k: [round(v[0], 4), round(v[1], 4)] for k, v in cv_scores.items()}
best = max(cv_scores, key=lambda k: cv_scores[k][0])
res["selected_model"] = best

final = Pipeline([("prep", prep), ("m", models[best])]).fit(X_tr, y_tr)
p = final.predict_proba(X_te)[:, 1]
res["test_roc_auc"] = roc_auc_score(y_te, p)
res["test_pr_auc"] = average_precision_score(y_te, p)
res["test_baseline_pr_auc"] = y_te.mean()
print(f"\nSelected: {best}. Held-out test ROC-AUC {res['test_roc_auc']:.3f}, "
      f"PR-AUC {res['test_pr_auc']:.3f} (random baseline {y_te.mean():.3f})")

# bootstrap 95% CI for test ROC-AUC
rng = np.random.default_rng(SEED)
boots = []
for _ in range(1000):
    i = rng.integers(0, len(y_te), len(y_te))
    if len(set(y_te[i])) == 2:
        boots.append(roc_auc_score(y_te[i], p[i]))
res["test_roc_auc_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

# ---------- 3. targeting: contact only the top 20% ----------
monthly = X_te["MonthlyCharges"].values
order = np.argsort(-p)
rows = []
for frac in (0.10, 0.20, 0.30):
    k = int(frac * len(y_te)); top = order[:k]
    captured = y_te[top].sum() / y_te.sum()
    lift = y_te[top].mean() / y_te.mean()
    rev_at_risk_total = monthly[y_te == 1].sum()
    rev_captured = monthly[top][y_te[top] == 1].sum() / rev_at_risk_total
    rows.append({"contact_top": f"{frac:.0%}", "churners_captured": round(captured, 3),
                 "lift_vs_random": round(lift, 2), "monthly_revenue_at_risk_captured": round(rev_captured, 3)})
tab = pd.DataFrame(rows)
print("\n", tab.to_string(index=False))
res["targeting"] = rows
res["monthly_revenue_at_risk_test"] = float(monthly[y_te == 1].sum())

# risk tiers for a BI dashboard (Power BI / Looker can load this CSV)
out = X_te.copy()
out["churn_probability"] = p; out["actual_churn"] = y_te
out["risk_tier"] = pd.qcut(pd.Series(p).rank(method="first"), [0, .6, .85, 1], labels=["Low", "Medium", "High"]).values
out.to_csv("risk_scores_for_dashboard.csv", index=False)
print("\nRisk tier churn rates:\n", out.groupby("risk_tier", observed=True)["actual_churn"].agg(["mean", "count"]).round(3))
res["tier_churn_rates"] = out.groupby("risk_tier", observed=True)["actual_churn"].mean().round(3).to_dict()

# chart
plt.figure(figsize=(5, 4))
fr = np.arange(1, len(y_te) + 1) / len(y_te)
cum = np.cumsum(y_te[order]) / y_te.sum()
plt.plot(fr, cum, label="Model"); plt.plot([0, 1], [0, 1], "--", c="grey", label="Random")
plt.xlabel("Share of customers contacted (highest risk first)"); plt.ylabel("Share of churners reached")
plt.title("Cumulative gains (test set)"); plt.legend(); plt.tight_layout(); plt.savefig("gains_chart.png", dpi=120)

json.dump(res, open("results.json", "w"), indent=2, default=float)
