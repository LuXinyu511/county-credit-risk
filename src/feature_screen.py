"""特征筛选：缺失率、训练期单变量 AUC（及方向）、跨期稳定性、高相关对、泄漏检查。
输出 out/feature_screen.csv、out/feature_corr_pairs.csv、out/fig10_feature_auc.png
"""
import warnings
warnings.filterwarnings("ignore")
from common import *
from sklearn.metrics import roc_auc_score

F = pd.read_csv("out/features.csv")
F = F[F.y_next.notna()]
Dct = pd.read_csv("out/feature_dict.csv").set_index("feature")
feats = list(Dct.index)
tr, va = F[F.split == "train"], F[F.split == "valid"]

def auc(df, f):
    d = df[[f, "y_next"]].dropna()
    if d.y_next.nunique() < 2 or d[f].nunique() < 2:
        return np.nan
    return roc_auc_score(d.y_next, d[f])

rows = []
for f in feats:
    a_tr, a_va = auc(tr, f), auc(va, f)
    rows.append(dict(feature=f, category=Dct.loc[f, "category"], description=Dct.loc[f, "description"],
                     missing_train=round(tr[f].isna().mean(), 3), missing_all=round(F[f].isna().mean(), 3),
                     auc_train=round(a_tr, 3), auc_valid=round(a_va, 3),
                     strength_train=round(abs(a_tr - 0.5) * 2, 3) if pd.notna(a_tr) else np.nan,
                     direction="风险越高" if pd.notna(a_tr) and a_tr > 0.5 else "风险越低",
                     same_direction_valid=bool(pd.notna(a_va) and (a_tr - 0.5) * (a_va - 0.5) > 0)))
S = pd.DataFrame(rows).sort_values("strength_train", ascending=False)

# 高相关对（训练期，Spearman）
CM = tr[feats].corr(method="spearman")
pairs = [(a, b, round(CM.loc[a, b], 3)) for i, a in enumerate(feats) for b in feats[i + 1:]
         if pd.notna(CM.loc[a, b]) and abs(CM.loc[a, b]) >= 0.85]
Pp = pd.DataFrame(pairs, columns=["a", "b", "spearman"]).sort_values("spearman", key=abs, ascending=False)
Pp.to_csv("out/feature_corr_pairs.csv", index=False, encoding="utf-8-sig")

# 建议：剔除（缺失 > 40%）、（训练与验证方向相反且强度 < 0.05）、高相关对中较弱的一个
drop = {}
HYP = {"coal_int", "coal_price_chg", "coal_shock", "coal_shock_lag", "closed_t", "closed_share"}  # 假设驱动或只在后期有变化，保留给模型检验
for _, r in S.iterrows():
    if r.feature in HYP:
        continue
    if r.missing_all > 0.40:
        drop[r.feature] = "缺失超过 40%"
    elif r.strength_train < 0.04 and not r.same_direction_valid:
        drop[r.feature] = "单变量几乎无区分度且训练/验证方向不一致"
st = S.set_index("feature").strength_train
for a, b, _ in pairs:
    if a in drop or b in drop or (a in HYP and b in HYP):
        continue
    PREFER = {"z_ss", "z_loan"}  # 与主标签定义一致的连续版本，相关对中优先保留
    if a in PREFER or b in PREFER:
        weak = b if a in PREFER else a
    else:
        weak = a if st.get(a, 0) < st.get(b, 0) else b
    keep = b if weak == a else a
    drop[weak] = f"与 {keep} 高度相关"
S["keep"] = ~S.feature.isin(drop)
S["drop_reason"] = S.feature.map(drop).fillna("")
S.to_csv("out/feature_screen.csv", index=False, encoding="utf-8-sig")

# 泄漏检查：单变量 AUC 异常高（>0.80）的特征要人工审查
S_leak = S[(S.auc_train > 0.8) | (S.auc_train < 0.2)]
print("可疑泄漏:", S_leak.feature.tolist())
print(S[["feature", "category", "missing_all", "auc_train", "auc_valid", "same_direction_valid", "keep", "drop_reason"]].to_string())
print(Pp.to_string())

# 图：前 20 个特征的训练期区分度
top = S[S.keep].head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6.4))
cols = [C_ for C_ in [C["blue"] if d == "风险越高" else C["orange"] for d in top.direction]]
ax.barh(range(len(top)), top.strength_train, color=cols, height=0.66)
def short(d):
    d = d.split("（")[0].split("：")[0]
    return d if len(d) <= 16 else d[:15] + "…"
labels = [f"{f}  {short(Dct.loc[f, 'description'])}" for f in top.feature]
ax.set_yticks(range(len(top)), labels, fontsize=7.5)
ax.tick_params(axis="y", length=0)
for i, (v, a) in enumerate(zip(top.strength_train, top.auc_valid)):
    ax.text(v + 0.004, i, f"{v:.2f}（验证期 AUC {a:.2f}）", va="center", fontsize=7, color=C["ink2"])
ax.set_xlim(0, top.strength_train.max() * 1.45)
ax.set_xlabel("训练期单变量区分度 = |AUC − 0.5| × 2", fontsize=8)
ax.text(0, len(top) + 0.3, "蓝色：数值越高风险越高    橙色：数值越高风险越低", fontsize=8, color=C["ink2"])
ax.set_title("单变量区分度最高的 20 个特征：财政自给水平与财政收入波动领先", loc="left", fontsize=10.5, pad=18)
fig.tight_layout(); fig.savefig("out/fig10_feature_auc.png"); plt.close()
