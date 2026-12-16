"""Module 3: modeling and evaluation.

Models
  M0 naive baselines: number of stress events in the past 5 years; single feature rel_ss
  M1 logit: median imputation + missing indicators + 1%/99% winsorizing + standardization + L2 penalty (C chosen on validation)
  M2 gradient-boosted trees: sklearn HistGradientBoostingClassifier (same family as LightGBM, native missing-value handling)

Procedure
  1. Fit on the training set (feature years 2008–2015) and choose hyperparameters on validation (2016–2017) by PR-AUC
  2. Refit on training + validation with the chosen parameters and evaluate once on the test set (2018–2022)
Writes out/model_results.json, out/model_valid_grid.csv, out/test_predictions.csv, models/*.pkl
"""
import json, pickle, itertools, warnings, os
warnings.filterwarnings("ignore")
from common import *
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from model_lib import Clip, logit, hgb, metrics

os.makedirs("models", exist_ok=True)
F = pd.read_csv("out/features.csv")
S = pd.read_csv("out/feature_screen.csv")
FEATS = S.loc[S.keep, "feature"].tolist()
Y = "y_next"
F = F[F.y_next.notna()]  # Main target: new stress events (county-years already under stress are excluded)
tr, va, te = (F[F.split == s] for s in ["train", "valid", "test"])
trva = F[F.split.isin(["train", "valid"])]


R = {"features": FEATS, "n_features": len(FEATS)}

# ---------- 1. Choose parameters on validation ----------
grid = []
for C in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
    m = logit(C).fit(tr[FEATS], tr[Y])
    grid.append(dict(model="logit", C=C, **metrics(va[Y], m.predict_proba(va[FEATS])[:, 1])))
space = dict(lr=[0.03, 0.08], leaves=[15, 31], min_leaf=[50, 150, 300], l2=[0.0, 3.0], max_feat=[0.5, 1.0])
for vals in itertools.product(*space.values()):
    p = dict(zip(space, vals))
    pr = [average_precision_score(va[Y], hgb(p, sd).fit(tr[FEATS], tr[Y]).predict_proba(va[FEATS])[:, 1]) for sd in range(2)]
    au = roc_auc_score(va[Y], hgb(p, 0).fit(tr[FEATS], tr[Y]).predict_proba(va[FEATS])[:, 1])
    grid.append(dict(model="hgb", **p, pr_auc=round(float(np.mean(pr)), 4), auc=round(au, 4)))
G = pd.DataFrame(grid)
G.to_csv("out/model_valid_grid.csv", index=False, encoding="utf-8-sig")
best_C = float(G[G.model == "logit"].sort_values("pr_auc", ascending=False).iloc[0].C)
bh = G[G.model == "hgb"].sort_values("pr_auc", ascending=False).iloc[0]
best_p = dict(lr=float(bh.lr), leaves=int(bh.leaves), min_leaf=int(bh.min_leaf), l2=float(bh.l2), max_feat=float(bh.max_feat))
R["best_logit_C"], R["best_hgb"] = best_C, best_p
R["valid"] = {"logit": G[(G.model == "logit") & (G.C == best_C)].iloc[0][["auc", "pr_auc"]].to_dict(),
              "hgb": bh[["auc", "pr_auc"]].to_dict(),
              "hgb_grid_pr_auc_range": [float(G[G.model == "hgb"].pr_auc.min()), float(G[G.model == "hgb"].pr_auc.max())]}
R["valid"]["naive_cnt5"] = metrics(va[Y], va.stress_cnt5.fillna(0) + 1e-6 * va.rel_ss.fillna(0))
R["valid"]["naive_rel_ss"] = metrics(va[Y], va.rel_ss.fillna(va.rel_ss.median()))

# ---------- 2. Refit on training + validation, evaluate once on test ----------
m_log = logit(best_C).fit(trva[FEATS], trva[Y])
m_hgb = [hgb(best_p, sd).fit(trva[FEATS], trva[Y]) for sd in range(5)]  # Average over 5 seeds to reduce randomness
p_log = m_log.predict_proba(te[FEATS])[:, 1]
p_hgb = np.mean([m.predict_proba(te[FEATS])[:, 1] for m in m_hgb], axis=0)
p_n1 = te.stress_cnt5.fillna(0).values + 1e-6 * te.rel_ss.fillna(0).values
p_n2 = te.rel_ss.fillna(te.rel_ss.median()).values
R["test"] = {"hgb": metrics(te[Y], p_hgb), "logit": metrics(te[Y], p_log),
             "naive_cnt5": metrics(te[Y], p_n1), "naive_rel_ss": metrics(te[Y], p_n2)}
R["test"]["hgb"]["brier"] = round(brier_score_loss(te[Y], p_hgb), 5)
R["test"]["logit"]["brier"] = round(brier_score_loss(te[Y], p_log), 5)
R["test"]["brier_base"] = round(brier_score_loss(te[Y], np.full(len(te), trva[Y].mean())), 5)

# Bootstrap confidence intervals (resample whole counties, preserving within-county correlation)
rng = np.random.default_rng(0)
codes = te.code.unique()
te_idx = {c: np.where(te.code.values == c)[0] for c in codes}
boot = {k: [] for k in ["hgb_auc", "hgb_pr", "log_auc", "log_pr", "d_pr", "hgb_cap", "log_cap"]}
yv = te[Y].values
for b in range(300):
    ix = np.concatenate([te_idx[c] for c in rng.choice(codes, len(codes))])
    mh, ml = metrics(yv[ix], p_hgb[ix]), metrics(yv[ix], p_log[ix])
    boot["hgb_auc"].append(mh["auc"]); boot["hgb_pr"].append(mh["pr_auc"]); boot["hgb_cap"].append(mh["recall_top10"])
    boot["log_auc"].append(ml["auc"]); boot["log_pr"].append(ml["pr_auc"]); boot["log_cap"].append(ml["recall_top10"])
    boot["d_pr"].append(mh["pr_auc"] - ml["pr_auc"])
R["test_ci95"] = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in boot.items()}

# Performance by year
by = []
for yr, d in te.assign(p_hgb=p_hgb, p_log=p_log).groupby("year"):
    by.append(dict(year=int(yr) + 1, **{f"hgb_{k}": v for k, v in metrics(d[Y], d.p_hgb).items() if k in ("auc", "pr_auc", "recall_top10", "base_rate")},
                   **{f"log_{k}": v for k, v in metrics(d[Y], d.p_log).items() if k in ("auc", "pr_auc", "recall_top10")}))
R["test_by_label_year"] = by

# Calibration (by decile of predicted probability)
cal = te.assign(p=p_hgb).assign(dec=lambda d: pd.qcut(d.p.rank(method="first"), 10, labels=False))
R["calibration_deciles"] = cal.groupby("dec").agg(pred=("p", "mean"), obs=(Y, "mean"), n=(Y, "size")).round(4).reset_index().to_dict("records")

out = te[["code", "prov", "city", "county", "year", Y]].assign(p_hgb=p_hgb, p_logit=p_log)
out.to_csv("out/test_predictions.csv", index=False, encoding="utf-8-sig")
pickle.dump({"logit": m_log, "hgb": m_hgb, "features": FEATS, "params": best_p, "C": best_C}, open("models/models_trainvalid.pkl", "wb"))
json.dump(R, open("out/model_results.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: R[k] for k in ["best_logit_C", "best_hgb", "valid", "test", "test_ci95"]}, ensure_ascii=False, indent=1, default=float))
print(pd.DataFrame(by).to_string())
