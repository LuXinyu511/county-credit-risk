"""Figures for Module 2: fig7 absolute vs relative labels by year; fig8 coal groups by year; fig9 by province."""
from common import *
P = pd.read_pickle("data/labels_full.pkl")
L = pd.read_csv("out/county_labels.csv")
w = L.year.between(2003, 2023)

# fig7: absolute threshold vs main label, by year
by = L[w].groupby("year")[["abs_stress", "stress"]].mean()
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(by.index, by.abs_stress, color=C["grey"], lw=2, marker="o", ms=4)
ax.plot(by.index, by.stress, color=C["blue"], lw=2, marker="o", ms=4)
ax.text(by.index[-1] + 0.3, by.abs_stress.iloc[-1], "绝对阈值", va="center", fontsize=8.5, color=C["ink2"])
ax.text(by.index[-1] + 0.3, by.stress.iloc[-1], "主标签", va="center", fontsize=8.5, color=C["blue"])
for y, t in [(2004, "农信社改革")]:
    v = by.abs_stress.loc[y]
    ax.annotate(t, (y, v), xytext=(y + 1.2, v + 0.04), fontsize=8, color=C["ink2"],
                arrowprops=dict(arrowstyle="-", color=C["grey"], lw=0.8))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_ylim(0, max(by.abs_stress.max() * 1.15, 0.1)); ax.set_xlim(2002.5, 2026.8)
ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
ax.set_ylabel("被标为压力事件的县占比", fontsize=8)
ax.set_title(f"用绝对阈值，压力事件随全国性改革大起大落；主标签稳定在 {by.stress.min():.0%}–{by.stress.max():.0%}", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig("out/fig7_label_abs_vs_rel.png"); plt.close()

# fig8: coal groups by year
cg = P[P.year.between(2008, 2023)].groupby(["year", "coal_group"]).stress.mean().unstack()
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.axvspan(2013.5, 2015.5, color="#efeeea", zorder=0)
ax.text(2014.5, 0.185, "煤价下跌期", ha="center", fontsize=8, color=C["ink2"])
ax.axvline(2016, color=C["ink2"], lw=0.8, ls="--")
ax.text(2016.15, 0.175, "去产能开始", fontsize=8, color=C["ink2"])
ends = {g_: cg[g_].iloc[-1] for g_ in cg.columns}
order = sorted(ends, key=ends.get)
ypos, prev = {}, -1
for g_ in order:  # Keep the end labels at least 0.9 percentage points apart
    ypos[g_] = max(ends[g_], prev + 0.009); prev = ypos[g_]
for grp, col, lw in [("无煤矿县", C["grey"], 1.6), ("有煤矿未关停", "#7a7975", 1.6), ("关停县", C["blue"], 2.2)]:
    ax.plot(cg.index, cg[grp], color=col, lw=lw, marker="o", ms=3.5)
    ax.text(2023.3, ypos[grp], grp, va="center", fontsize=8.5, color=col)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_ylim(0, 0.2); ax.set_yticks([0, 0.04, 0.08, 0.12, 0.16, 0.20]); ax.set_xlim(2007.5, 2025.5)
ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
ax.set_ylabel("压力事件率（主标签）", fontsize=8)
pre = cg.loc[2008:2013].mean(); post = cg.loc[2014:2023].mean()
rel_pre = pre['关停县'] / pre['无煤矿县'] - 1
pre_txt = "此前两者相当" if abs(rel_pre) < 0.1 else (f"此前反而低 {abs(rel_pre):.0%}" if rel_pre < 0 else f"此前已高 {rel_pre:.0%}")
ax.set_title(f"2014 年起，关停县的压力事件率比无煤矿县高约 {post['关停县'] / post['无煤矿县'] - 1:.0%}；{pre_txt}", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig("out/fig8_label_coal.png"); plt.close()

# fig9: by province
bp = L[w].groupby("prov").stress.mean().sort_values()
fig, ax = plt.subplots(figsize=(7.5, 7))
nat = L.loc[w, "stress"].mean()
cols = [C["blue"] if v >= bp.iloc[-6] else C["grey"] for v in bp.values]
ax.barh(bp.index, bp.values, color=cols, height=0.68)
ax.axvline(nat, color=C["grey"], lw=0.8, ls="--", zorder=0)
ax.text(nat + 0.002, -1.2, f"全国 {nat:.1%}", fontsize=8, color=C["ink2"])
for i, v in enumerate(bp.values):
    ax.text(v + 0.002, i, f"{v:.1%}", va="center", fontsize=7, color=C["ink2"], bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
ax.tick_params(axis="y", labelsize=7.5, length=0)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlim(0, bp.max() * 1.18)
ax.set_title("压力事件最多的是青海、内蒙古、东北和海南，最少的是江浙", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig("out/fig9_label_prov.png"); plt.close()
print("ok", round(nat, 4))
