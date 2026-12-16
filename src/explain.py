"""Model interpretation and the 2024 risk list.
  1. Permutation importance on the test set: whole feature groups and single features, measured by the drop in PR-AUC
  2. Partial dependence: the 6 most important features
  3. Retrain on all labelled data (feature years 2008–2022) and score 2023 features -> predicted stress events in 2024
  4. The 30 riskiest counties: Monte Carlo Shapley values (same definition as SHAP, approximated by sampling), listing the main drivers
Writes out/importance_group.csv, out/importance_feature.csv, out/pdp.json, out/risk_2024.csv, out/risk_2024_top30_drivers.csv,
     out/risk_2024_by_prov.csv, models/model_all.pkl
"""
import json, pickle, warnings
warnings.filterwarnings("ignore")
from common import *
from model_lib import hgb, metrics
from sklearn.metrics import average_precision_score
from sklearn.inspection import partial_dependence

F = pd.read_csv("out/features.csv")
S = pd.read_csv("out/feature_screen.csv")
D = pd.read_csv("out/feature_dict.csv").set_index("feature")
M = pickle.load(open("models/models_trainvalid.pkl", "rb"))
FEATS, P_BEST, models = M["features"], M["params"], M["hgb"]
CAT = D.category
F = F[F.y_next.notna()]
te = F[F.split == "test"].reset_index(drop=True)
y = te.y_next.values
rng = np.random.default_rng(0)

def pred(X):
    return np.mean([m.predict_proba(X[FEATS])[:, 1] for m in models], axis=0)

base = average_precision_score(y, pred(te))
# ---------- 1. Permutation importance ----------
def perm_drop(cols, reps=8):
    drops = []
    for _ in range(reps):
        X = te.copy()
        idx = rng.permutation(len(X))
        X[cols] = X[cols].values[idx]  # Permute the whole group together, preserving correlation within the group
        drops.append(base - average_precision_score(y, pred(X)))
    return float(np.mean(drops)), float(np.std(drops))
grp = []
for c in sorted(set(CAT[FEATS])):
    cols = [f for f in FEATS if CAT[f] == c]
    m, s = perm_drop(cols)
    grp.append(dict(category=c, n=len(cols), pr_auc_drop=round(m, 4), sd=round(s, 4), share_of_base=round(m / base, 3)))
G = pd.DataFrame(grp).sort_values("pr_auc_drop", ascending=False)
G.to_csv("out/importance_group.csv", index=False, encoding="utf-8-sig")
ind = []
for f in FEATS:
    m, s = perm_drop([f], reps=5)
    ind.append(dict(feature=f, category=CAT[f], description=D.loc[f, "description"], pr_auc_drop=round(m, 4), sd=round(s, 4)))
I = pd.DataFrame(ind).sort_values("pr_auc_drop", ascending=False)
I.to_csv("out/importance_feature.csv", index=False, encoding="utf-8-sig")
print("base PR-AUC", round(base, 4)); print(G.to_string()); print(I.head(12).to_string())

# ---------- 2. Partial dependence (training + validation data, averaged over the seed models) ----------
trva = F[F.split.isin(["train", "valid"])]
top6 = I.feature.head(6).tolist()
pdp = {}
for f in top6:
    lo, hi = np.nanpercentile(trva[f], [2, 98])
    grid = np.linspace(lo, hi, 30)
    Xs = trva[FEATS].sample(4000, random_state=0)
    vals = [partial_dependence(m, Xs, [FEATS.index(f)], kind="average", custom_values={FEATS.index(f): grid},
                               method="brute", response_method="predict_proba")["average"][0] for m in models]
    pdp[f] = {"x": [float(v) for v in grid], "y": [float(v) for v in np.mean(vals, axis=0)],
              "q": [float(v) for v in trva[f].quantile([0.1, 0.5, 0.9])]}
json.dump(pdp, open("out/pdp.json", "w"), ensure_ascii=False)

# ---------- 3. Retrain on all data and score 2024 ----------
alld = F[F.y_next.notna()]
m_all = [hgb(P_BEST, sd).fit(alld[FEATS], alld.y_next) for sd in range(5)]
pickle.dump({"hgb": m_all, "features": FEATS, "params": P_BEST}, open("models/model_all.pkl", "wb"))
SC = pd.read_csv("out/features_score2023.csv")
pall = lambda X: np.mean([m.predict_proba(X[FEATS])[:, 1] for m in m_all], axis=0)
SC["p_2024"] = pall(SC)
SC["rank"] = SC.p_2024.rank(ascending=False, method="first").astype(int)
SC["pct"] = SC.p_2024.rank(pct=True)
SC["signal_2023"] = (SC.z_ss <= -2) | (SC.z_loan <= -2)
SC["类型"] = SC.signal_2023.map({True: "2023 年已出现恶化信号", False: "尚未恶化，模型预警"})
SC.sort_values("rank")[["rank", "prov", "city", "county", "code", "p_2024", "类型", "signal_2023"] + FEATS].to_csv(
    "out/risk_2024.csv", index=False, encoding="utf-8-sig")
SC.groupby("prov").agg(counties=("code", "size"), mean_p=("p_2024", "mean"),
                       top10pct=("pct", lambda s: (s >= 0.9).sum())).sort_values("mean_p", ascending=False).round(4).to_csv(
    "out/risk_2024_by_prov.csv", encoding="utf-8-sig")

# ---------- 4. Shapley values (Monte Carlo permutation sampling) ----------
bg = alld[FEATS].sample(300, random_state=1).reset_index(drop=True)
def shapley(x, n_perm=150):
    p = len(FEATS)
    rows = []
    perms = [rng.permutation(p) for _ in range(n_perm)]
    zs = bg.sample(n_perm, replace=True, random_state=int(rng.integers(1e9))).values
    for perm, z in zip(perms, zs):
        cur = z.copy(); rows.append(cur.copy())
        for j in perm:
            cur[j] = x[j]; rows.append(cur.copy())
    X = pd.DataFrame(np.array(rows), columns=FEATS)
    pr = pall(X).reshape(n_perm, p + 1)
    phi = np.zeros(p)
    for k, perm in enumerate(perms):
        phi[perm] += np.diff(pr[k])
    return phi / n_perm, pr[:, 0].mean()
top = SC.sort_values("rank").head(30)
drv = []
for _, r in top.iterrows():
    phi, e0 = shapley(r[FEATS].values.astype(float))
    order = np.argsort(-phi)
    pos = [(FEATS[j], phi[j], r[FEATS[j]]) for j in order[:3]]
    drv.append(dict(rank=int(r["rank"]), prov=r.prov, city=r.city, county=r.county, p_2024=round(r.p_2024, 4),
                    base=round(float(e0), 4),
                    **{f"driver{i+1}": f"{D.loc[f, 'description'].split('（')[0]}（{f}={v:.3g}，+{ph * 100:.1f}pp）" for i, (f, ph, v) in enumerate(pos)},
                    **{f"phi_{f}": round(float(phi[j]), 5) for j, f in enumerate(FEATS)}))
DR = pd.DataFrame(drv)
DR.to_csv("out/risk_2024_top30_drivers.csv", index=False, encoding="utf-8-sig")
print(DR[["rank", "prov", "county", "p_2024", "driver1", "driver2", "driver3"]].to_string())
print(pd.read_csv("out/risk_2024_by_prov.csv").head(8).to_string())
print("2024 平均预测概率", round(SC.p_2024.mean(), 4))
