"""Figures for Module 3: fig11 capture curve; fig12 importance by feature group; fig13 partial dependence; fig14 predicted 2024 risk by province."""
import json
from common import *

R = json.load(open("out/model_results.json"))
T = pd.read_csv("out/test_predictions.csv")
F = pd.read_csv("out/features.csv")
T = T.merge(F[["code", "year", "rel_ss"]], on=["code", "year"], how="left")
y = T.y_next.values

def gains(s):
    o = np.argsort(-s)
    cum = np.cumsum(y[o]) / y.sum()
    x = np.arange(1, len(s) + 1) / len(s)
    return x, cum

# ---------- fig11 capture curve ----------
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot([0, 1], [0, 1], color=C["grey"], lw=1, ls="--")
ax.text(0.42, 0.36, "随机挑选", fontsize=8, color=C["ink2"], rotation=33)
series = [("单变量基准：财政自给率相对本省", T.rel_ss.fillna(T.rel_ss.median()).values, "#c9c8c2", 1.6),
          ("logit", T.p_logit.values, "#7a7975", 1.8), ("梯度提升树", T.p_hgb.values, C["blue"], 2.4)]
for name, s, col, lw in series:
    x, c = gains(s)
    ax.plot(x, c, color=col, lw=lw)
    i = int(len(x) * 0.1) - 1
    ax.plot(x[i], c[i], "o", color=col, ms=5)
    ax.text(0.505, c[int(len(x) * 0.5) - 1], name, fontsize=8, color=col if col != "#c9c8c2" else C["ink2"], va="center")
h10 = R["test"]["hgb"]["recall_top10"]; l10 = R["test"]["logit"]["recall_top10"]
ax.axvline(0.1, color=C["grey"], lw=0.8)
ax.annotate(f"前 10%：梯度提升树抓到 {h10:.0%}\nlogit 抓到 {l10:.0%}", (0.1, h10), xytext=(0.17, 0.12), fontsize=8, color=C["ink2"],
            arrowprops=dict(arrowstyle="-", color=C["grey"], lw=0.8))
ax.set_xlim(0, 0.5); ax.set_ylim(0, 0.85)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("按预测风险从高到低，标记的县-年比例", fontsize=8)
ax.set_ylabel("抓到的新发压力事件比例", fontsize=8)
ax.grid(color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
ax.set_title(f"测试集（2019–2023 年）：只看风险最高的 10%，就能抓到 {h10:.0%} 的新发压力事件", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig("out/fig11_capture.png"); plt.close()

# ---------- fig12 importance by group ----------
G = pd.read_csv("out/importance_group.csv").sort_values("pr_auc_drop")
G["share"] = G.pr_auc_drop.clip(lower=0) / G.pr_auc_drop.clip(lower=0).sum()
fig, ax = plt.subplots(figsize=(7, 3.6))
cols = [C["blue"] if c in ("财政", "信贷") else C["grey"] for c in G.category]
ax.barh(G.category, G.share, color=cols, height=0.62)
for i, (v, n) in enumerate(zip(G.share, G.n)):
    ax.text(v + 0.008, i, f"{v:.0%}（{n} 个特征）", va="center", fontsize=8, color=C["ink2"])
ax.set_xlim(0, G.share.max() * 1.35)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.tick_params(axis="y", length=0, labelsize=9)
ax.set_xlabel("整组打乱后测试集 PR-AUC 下降量，占各组合计的比例", fontsize=8)
fs = G.set_index("category").share
ax.set_title(f"财政和信贷两类特征贡献了模型 {fs['财政'] + fs['信贷']:.0%} 的预测力，煤炭特征几乎为零", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig("out/fig12_importance.png"); plt.close()

# ---------- fig13 partial dependence ----------
pdp = json.load(open("out/pdp.json"))
D = pd.read_csv("out/feature_dict.csv").set_index("feature")
short = {"rel_g_loan": "贷款增速 − 本省中位数", "rel_d_ss": "自给率年变化 − 本省中位数", "z_loan": "贷款相对自身 3 年基准（z）",
         "g_rev": "财政收入增速", "z_ss": "自给率相对自身 3 年基准（z）", "rel_ss": "自给率 − 本省中位数",
         "firms_pc": "每万人规上工业企业数（个）", "vol_g_rev": "财政收入增速波动", "ldr": "贷存比", "loan_gdp": "贷款 ÷ GDP"}
keys = list(pdp)[:6]
fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
allv = np.concatenate([pdp[k]["y"] for k in keys])
for ax, k in zip(axes.flat, keys):
    x, yv = np.array(pdp[k]["x"]), np.array(pdp[k]["y"])
    ax.plot(x, yv, color=C["blue"], lw=2)
    for q in pdp[k]["q"]:
        ax.axvline(q, color=C["grey"], lw=0.6, ls=":")
    ax.set_title(short.get(k, k), fontsize=9, loc="left")
    ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.tick_params(labelsize=7.5)
    if k in ("rel_g_loan", "g_rev", "rel_d_ss", "rel_ss"):
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
for ax in axes[:, 0]:
    ax.set_ylabel("预测的新发压力概率", fontsize=8)
fig.suptitle("最重要的 6 个特征：贷款增速和财政自给率相对走弱、规上企业少时，风险明显上升（虚线为 10/50/90 分位）",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig("out/fig13_pdp.png"); plt.close()

# ---------- fig14 predicted 2024 risk by province ----------
B = pd.read_csv("out/risk_2024_by_prov.csv").sort_values("mean_p")
nat = pd.read_csv("out/risk_2024.csv").p_2024.mean()
fig, ax = plt.subplots(figsize=(7.5, 7))
cols = [C["blue"] if v >= B.mean_p.iloc[-6] else C["grey"] for v in B.mean_p]
ax.barh(B.prov, B.mean_p, color=cols, height=0.68)
ax.axvline(nat, color=C["grey"], lw=0.8, ls="--", zorder=0)
ax.text(nat + 0.001, -1.3, f"全国平均 {nat:.1%}", fontsize=8, color=C["ink2"])
for i, (v, n, t) in enumerate(zip(B.mean_p, B.counties, B.top10pct)):
    ax.text(v + 0.001, i, f"{v:.1%}  （{t}/{n} 个县进入全国前 10%）", va="center", fontsize=7, color=C["ink2"],
            bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
ax.set_xlim(0, B.mean_p.max() * 1.55)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.tick_params(axis="y", labelsize=7.5, length=0)
ax.set_xlabel("2024 年新发压力事件的平均预测概率（按 2023 年数据）", fontsize=8)
ax.set_title("2024 年预测风险最高的是东北、内蒙古、广西、西藏和海南，最低的是江浙", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig("out/fig14_risk_prov.png"); plt.close()
print("ok")
