"""External check: the model's provincial risk ranking vs the 12 priority debt-resolution provinces named in Document No. 35 (September 2023).

The list is based on the debt pressure of financing vehicles, which the model does not use. The check uses test-set predictions:
the model is first trained on 2008–2015 and tuned on 2016–2017, then refitted on 2008–2017. Training did not use this list, which was published only in 2023.
Writes out/external_check.json, out/fig17_key_provinces.png
"""
import json
from scipy.stats import mannwhitneyu
from common import *

KEY_PROV = ["天津", "内蒙古", "辽宁", "吉林", "黑龙江", "广西", "重庆", "贵州", "云南", "甘肃", "青海", "宁夏"]
on_list = lambda p: any(p.startswith(k) for k in KEY_PROV)

T = pd.read_csv("out/test_predictions.csv")
R = {"source": "国办发〔2023〕35 号文重点省份（天津无非市辖区县，不在样本中）", "by_year": {}}
rng = np.random.default_rng(0)
for yr in sorted(T.year.unique()):
    g = T[T.year == yr].groupby("prov").p_hgb.mean().sort_values(ascending=False)
    flag = g.index.map(on_list).values
    k = int(flag.sum()); n = len(g)
    top12 = int(flag[:12].sum())
    # Permutation test: draw k provinces at random as the "list" and count how many fall in the top 12
    perm = np.array([rng.permutation(flag)[:12].sum() for _ in range(20000)])
    R["by_year"][int(yr)] = dict(
        provinces=n, on_list=k, top12_on_list=top12, top12_expected=round(12 * k / n, 1),
        perm_p=round(float((perm >= top12).mean()), 4),
        mwu_p=round(float(mannwhitneyu(g[flag], g[~flag], alternative="greater").pvalue), 5),
        top12=[p for p in g.index[:12]])
B = pd.read_csv("out/risk_2024_by_prov.csv").sort_values("mean_p", ascending=False)
R["score_2024_top12_on_list"] = int(B.prov.head(12).map(on_list).sum())
json.dump(R, open("out/external_check.json", "w"), ensure_ascii=False, indent=1)
for y, v in R["by_year"].items():
    print(y, f"前 12 名中在名单上 {v['top12_on_list']}/{v['on_list']}（随机期望 {v['top12_expected']}），置换 p={v['perm_p']}，MWU p={v['mwu_p']}")
print("2024 打分前 12 名中在名单上：", R["score_2024_top12_on_list"])

# ---------- fig17: mean predicted risk by province from 2022 features (predicting 2023) ----------
YR = 2022
g = T[T.year == YR].groupby("prov").p_hgb.mean().sort_values()
flag = g.index.map(on_list)
fig, ax = plt.subplots(figsize=(7.5, 7))
ax.barh(g.index, g.values, color=[C["orange"] if f else C["grey"] for f in flag], height=0.68)
for i, (v, f) in enumerate(zip(g.values, flag)):
    ax.text(v + 0.001, i, f"{v:.1%}" + ("  重点省份" if f else ""), va="center", fontsize=7,
            color=C["dark"] if f else C["ink2"])
ax.set_xlim(0, g.max() * 1.35)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.tick_params(axis="y", labelsize=7.5, length=0)
v = R["by_year"][YR]
ax.set_xlabel(f"{YR + 1} 年新发压力事件的平均预测概率（测试集模型，按 {YR} 年数据）", fontsize=8)
ax.set_title(f"模型排名前 12 的省份中，{v['top12_on_list']} 个后来被 35 号文列为重点化债省份（随机期望 {v['top12_expected']} 个）",
             loc="left", fontsize=10)
fig.tight_layout(); fig.savefig("out/fig17_key_provinces.png"); plt.close()
