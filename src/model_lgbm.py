"""LightGBM + SHAP: cross-check against the scikit-learn gradient-boosted trees (see docs/modeling.md, Section 6).

Usage:
    python3 -m pip install lightgbm shap        # on a Mac, if libomp is reported missing: brew install libomp
    python3 src/model_lgbm.py                    # run from the repository root, after run_all.sh

Reads   features.csv, feature_screen.csv, features_score2023.csv, test_predictions.csv
Writes  lgbm_results.json, lgbm_test_predictions.csv, shap_2024_top30.csv,
        fig15_shap_summary.png, fig16_shap_top_county.png
Same procedure as model.py: fit on training, choose parameters on validation (PR-AUC), refit on training + validation, evaluate once on test.
"""
import json, sys, itertools, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
if (BASE / "out").exists():          # Repository layout: run `python src/model_lgbm.py` from the repository root
    DATA = FIG = BASE / "out"
else:                                # Alternative notes-folder layout: run from the code folder
    DATA, FIG = BASE / "数据输出", BASE / "附件"

# Chinese fonts
for f in ["PingFang SC", "Heiti SC", "Arial Unicode MS", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:
    HAVE_LGB = False
    print("没有安装 lightgbm：python3 -m pip install lightgbm（Mac 上如果报 libomp 错误，先运行 brew install libomp）")
    if "--dry" not in sys.argv:
        sys.exit(1)
try:
    import shap
    HAVE_SHAP = True
except ImportError:
    HAVE_SHAP = False
    print("没有安装 shap：python3 -m pip install shap（这次先跳过 SHAP 部分）")

F = pd.read_csv(DATA / "features.csv")
F = F[F.y_next.notna()]
S = pd.read_csv(DATA / "feature_screen.csv")
FEATS = S.loc[S.keep, "feature"].tolist()
DESC = S.set_index("feature").description
tr, va, te = (F[F.split == s] for s in ["train", "valid", "test"])
trva = F[F.split.isin(["train", "valid"])]
Y = "y_next"


def metrics(y, s, top=0.10):
    y, s = np.asarray(y), np.asarray(s)
    k = max(int(round(len(s) * top)), 1)
    idx = np.argsort(-s)[:k]
    return dict(auc=round(roc_auc_score(y, s), 4), pr_auc=round(average_precision_score(y, s), 4),
                recall_top10=round(y[idx].sum() / y.sum(), 4), lift_top10=round(y[idx].mean() / y.mean(), 3))


def make(p, n_est, seed):
    if HAVE_LGB:
        return lgb.LGBMClassifier(n_estimators=n_est, learning_rate=p["lr"], num_leaves=p["leaves"],
                                  min_child_samples=p["min_leaf"], reg_lambda=p["l2"], colsample_bytree=p["colsample"],
                                  subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier  # Only used by --dry to test the pipeline
    return HistGradientBoostingClassifier(learning_rate=p["lr"], max_leaf_nodes=p["leaves"], min_samples_leaf=p["min_leaf"],
                                          l2_regularization=p["l2"], max_iter=n_est, random_state=seed)


def fit_es(p, seed):
    """Fit on the training set with early stopping on validation; return the model and the best number of trees."""
    m = make(p, 3000, seed)
    if HAVE_LGB:
        m.fit(tr[FEATS], tr[Y], eval_set=[(va[FEATS], va[Y])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        return m, max(int(m.best_iteration_), 20)
    m.set_params(max_iter=200).fit(tr[FEATS], tr[Y])
    return m, 200


# ---------- 1. Choose parameters on validation ----------
space = dict(lr=[0.02, 0.05], leaves=[7, 15, 31], min_leaf=[50, 150, 300], l2=[0.0, 5.0], colsample=[0.5, 0.8])
if "--dry" in sys.argv:
    space = dict(lr=[0.05], leaves=[15], min_leaf=[100], l2=[0.0], colsample=[0.8])
grid = []
for vals in itertools.product(*space.values()):
    p = dict(zip(space, vals))
    m, n = fit_es(p, 0)
    grid.append(dict(**p, n_est=n, **metrics(va[Y], m.predict_proba(va[FEATS])[:, 1])))
    print("valid", p, n, grid[-1]["pr_auc"])
G = pd.DataFrame(grid).sort_values("pr_auc", ascending=False)
best = G.iloc[0]
P = {k: best[k] for k in space}
P["leaves"], P["min_leaf"] = int(P["leaves"]), int(P["min_leaf"])
N = int(round(best.n_est * len(trva) / len(tr)))  # Training + validation has more samples, so scale up the number of trees

# ---------- 2. Refit on training + validation, evaluate once on test ----------
models = [make(P, N, sd).fit(trva[FEATS], trva[Y]) for sd in range(5)]
p_lgb = np.mean([m.predict_proba(te[FEATS])[:, 1] for m in models], axis=0)
old = pd.read_csv(DATA / "test_predictions.csv")
te_k = te[["code", "year"]].merge(old[["code", "year", "p_hgb", "p_logit"]], on=["code", "year"], how="left")
y = te[Y].values
R = {"engine": "lightgbm " + lgb.__version__ if HAVE_LGB else "dry-run(HGB)", "params": P, "n_estimators": N,
     "valid_best": best[["auc", "pr_auc"]].to_dict(),
     "test": {"lightgbm": metrics(y, p_lgb), "sklearn_hgb": metrics(y, te_k.p_hgb.values), "logit": metrics(y, te_k.p_logit.values)}}
R["test"]["lightgbm"]["brier"] = round(brier_score_loss(y, p_lgb), 5)
rng = np.random.default_rng(0)
codes = te.code.unique(); idx = {c: np.where(te.code.values == c)[0] for c in codes}
d = []
for b in range(300):
    ix = np.concatenate([idx[c] for c in rng.choice(codes, len(codes))])
    d.append(average_precision_score(y[ix], p_lgb[ix]) - average_precision_score(y[ix], te_k.p_hgb.values[ix]))
R["d_pr_auc_vs_sklearn_ci95"] = [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
R["rank_corr_with_sklearn"] = round(float(pd.Series(p_lgb).corr(pd.Series(te_k.p_hgb.values), method="spearman")), 4)
te[["code", "prov", "county", "year", Y]].assign(p_lgbm=p_lgb).to_csv(DATA / "lgbm_test_predictions.csv", index=False, encoding="utf-8-sig")
G.to_csv(DATA / "lgbm_valid_grid.csv", index=False, encoding="utf-8-sig")

# ---------- 3. SHAP ----------
if HAVE_SHAP and HAVE_LGB:
    m0 = models[0]
    ex = shap.TreeExplainer(m0)
    sv = ex.shap_values(te[FEATS])
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(axis=0), index=FEATS).sort_values(ascending=False)
    R["shap_mean_abs_top15"] = {k: round(float(v), 5) for k, v in imp.head(15).items()}
    plt.figure()
    shap.summary_plot(sv, te[FEATS], max_display=15, show=False, plot_size=(8, 6))
    plt.title("SHAP：测试集上最重要的 15 个特征（点的颜色 = 特征值高低）", loc="left", fontsize=10)
    plt.tight_layout(); plt.savefig(FIG / "fig15_shap_summary.png", dpi=150); plt.close()
    # 2024 scores: retrain on all labelled data
    alld = F
    m_all = [make(P, int(round(best.n_est * len(alld) / len(tr))), sd).fit(alld[FEATS], alld[Y]) for sd in range(5)]
    SC = pd.read_csv(DATA / "features_score2023.csv")
    SC["p_2024_lgbm"] = np.mean([m.predict_proba(SC[FEATS])[:, 1] for m in m_all], axis=0)
    SC["rank_lgbm"] = SC.p_2024_lgbm.rank(ascending=False, method="first").astype(int)
    top = SC.sort_values("rank_lgbm").head(30)
    ex2 = shap.TreeExplainer(m_all[0])
    sv2 = ex2.shap_values(top[FEATS]); sv2 = sv2[1] if isinstance(sv2, list) else sv2
    out = top[["rank_lgbm", "prov", "city", "county", "code", "p_2024_lgbm"]].reset_index(drop=True)
    for i in range(3):
        out[f"driver{i+1}"] = [f"{FEATS[j]}（{DESC[FEATS[j]].split('（')[0]}）" for j in np.argsort(-sv2, axis=1)[:, i]]
    out = pd.concat([out, pd.DataFrame(sv2, columns=[f"shap_{f}" for f in FEATS])], axis=1)
    out.to_csv(DATA / "shap_2024_top30.csv", index=False, encoding="utf-8-sig")
    old_r = pd.read_csv(DATA / "risk_2024.csv")[["code", "rank"]]
    mm = SC[["code", "rank_lgbm"]].merge(old_r, on="code")
    R["risk2024_top30_overlap_with_sklearn"] = int(len(set(mm[mm.rank_lgbm <= 30].code) & set(mm[mm["rank"] <= 30].code)))
    R["risk2024_rank_corr"] = round(float(mm.rank_lgbm.corr(mm["rank"], method="spearman")), 4)
    # Waterfall plot for the top-ranked county
    e = shap.Explanation(values=sv2[0], base_values=float(np.ravel(ex2.expected_value)[-1]), data=top[FEATS].iloc[0].values, feature_names=FEATS)
    plt.figure()
    shap.plots.waterfall(e, max_display=12, show=False)
    plt.title(f"{top.iloc[0].prov}{top.iloc[0].county}：2024 年风险的 SHAP 分解（对数几率）", loc="left", fontsize=10)
    plt.tight_layout(); plt.savefig(FIG / "fig16_shap_top_county.png", dpi=150, bbox_inches="tight"); plt.close()

json.dump(R, open(DATA / "lgbm_results.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(R, ensure_ascii=False, indent=1, default=float))
print(f"Done. Results: {DATA / 'lgbm_results.json'}; figures: fig15 and fig16 in {FIG}")
