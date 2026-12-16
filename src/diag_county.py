"""Module 1: quality diagnostics for the county database (2000–2024).
Outputs:
  out/flags_county.csv      one row per issue (county-year-variable-check)
  out/coverage_var_year.csv coverage by variable × year
  out/summary_county.json   summary figures for the report
  out/fig_*.png             figures
"""
import json
from common import *

S = {}  # Summary figures
raw = load_county("raw")
lin = load_county("lin")
keys = [k for k in KEY if k in raw.columns]

# ---------- 1. Structure ----------
S["rows"], S["counties"] = len(raw), raw.code.nunique()
S["years"] = [int(raw.year.min()), int(raw.year.max())]
S["dup_county_year"] = int(raw.duplicated(["code", "year"]).sum())
S["names_multi_code"] = int(raw.groupby("county").code.nunique().gt(1).sum())  # Counties sharing a name (e.g. Chaoyang District)
S["bad_code_len"] = int((raw.code.astype(str).str.len() != 6).sum())
# First year each county appears in the database (any core variable non-missing)
anyv = raw[keys].notna().any(axis=1)
first = raw[anyv].groupby("code").year.min()
S["counties_first_data_after_2000"] = int((first > 2000).sum())
S["counties_never_any_key"] = int(S["counties"] - first.size)
# Two series for agricultural machinery power (units labelled differently: 10,000 kW vs 10 million W)
a, b = raw["农业机械总动力(万千瓦特)"], raw["农用机械总动力(千万瓦)"]
both = a.notna() & b.notna()
S["agmach_both"] = int(both.sum())
S["agmach_ratio_median"] = float((a[both] / b[both]).median()) if both.any() else None

# ---------- 2. Missing data ----------
cov = raw.groupby("year")[keys].apply(lambda x: x.notna().mean()).T
cov.index = [LABEL[k] for k in cov.index]
cov.round(3).to_csv("out/coverage_var_year.csv", encoding="utf-8-sig")
S["coverage_overall"] = {LABEL[k]: round(float(raw[k].notna().mean()), 3) for k in keys}
core = ["gdp", "rev", "exp", "loan", "dep"]
S["core_complete_share"] = round(float(raw[core].notna().all(axis=1).mean()), 3)
S["core_complete_by_year"] = raw.assign(c=raw[core].notna().all(axis=1)).groupby("year").c.mean().round(3).to_dict()
pc = raw.assign(c=raw[core].notna().all(axis=1)).groupby("prov").c.mean().sort_values()
S["core_complete_by_prov"] = pc.round(3).to_dict()
S["core_complete_by_region"] = raw.assign(c=raw[core].notna().all(axis=1)).groupby("region").c.mean().round(3).to_dict()

# Is missingness related to county characteristics? GDP and fiscal self-sufficiency of counties with vs without 2014 loan data
r14 = raw[raw.year == 2014].copy()
r14["miss_loan"] = r14.loan.isna()
r14["selfsuff"] = r14.rev / r14.exp
g = r14.groupby("miss_loan").agg(gdp_med=("gdp", "median"), ss_med=("selfsuff", "median"), n=("code", "size"),
                                  west=("region", lambda s: (s == "西部").mean()))
S["miss_loan_2014_profile"] = {str(k): {kk: (round(float(vv), 3) if pd.notna(vv) else None) for kk, vv in v.items()} for k, v in g.T.to_dict().items()}

# Interpolated version: how many values of each variable are filled in (interpolation uses future years -> look-ahead bias in prediction)
imp = {}
for k in keys:
    m = raw[k].isna() & lin[k].notna()
    imp[LABEL[k]] = round(float(m.mean()), 3)
S["lin_imputed_share"] = imp

# Stale values: identical for 3 or more years running (probably carried over from old data)
def stale(s):
    same = s.eq(s.shift()) & s.notna()
    run = same.groupby((~same).cumsum()).cumsum()
    return run >= 2  # Current value equals both of the previous two years
st = {}
flags = []
for k in ["gdp", "rev", "exp", "loan", "dep", "pop_hukou", "firms", "retail"]:
    m = raw.groupby("code")[k].transform(stale).astype(bool)
    st[LABEL[k]] = int(m.sum())
    f = raw.loc[m, ["code", "county", "prov", "year"]].assign(var=k, check="stale_3yr", value=raw.loc[m, k])
    flags.append(f)
S["stale_runs"] = st

# ---------- 3. Logical consistency ----------
def add(mask, var, check, val):
    mask = mask.fillna(False)
    flags.append(raw.loc[mask, ["code", "county", "prov", "year"]].assign(var=var, check=check, value=val[mask]))
    return int(mask.sum())

cons = {}
cons["负值"] = sum(add(raw[k] < 0, k, "negative", raw[k]) for k in keys)
sect = raw[["gdp1", "gdp2", "gdp3"]].sum(axis=1, min_count=3)
dev = (sect / raw.gdp - 1).abs()
cons["三次产业之和偏离GDP>5%"] = add(dev > 0.05, "gdp", "sector_sum_mismatch", dev)
cons["工业增加值>二产"] = add(raw.ind > raw.gdp2 * 1.01, "ind", "ind_gt_gdp2", raw.ind / raw.gdp2)
cons["乡村人口>常住人口"] = add(raw.pop_rural > raw["pop"] * 1.01, "pop_rural", "rural_gt_total", raw.pop_rural / raw["pop"])
cons["乡村户数>总户数"] = add(raw.hh_rural > raw.hh * 1.01, "hh_rural", "rural_hh_gt_total", raw.hh_rural / raw.hh)
cons["税收>财政收入"] = add(raw.tax > raw.rev * 1.01, "tax", "tax_gt_rev", raw.tax / raw.rev)
ss = raw.rev / raw.exp
cons["财政收入>支出"] = add(ss > 1, "rev", "selfsuff_gt_1", ss)
cons["农村收入>城镇收入"] = add(raw.inc_rural > raw.inc_urban, "inc_rural", "rural_inc_gt_urban", raw.inc_rural / raw.inc_urban)
pg_calc = raw.gdp / raw["pop"]  # (CNY 10,000) / (10,000 people) = CNY per person
pr = raw.pgdp / pg_calc
cons["人均GDP与GDP/常住人口偏离>30%"] = add((pr - 1).abs() > 0.3, "pgdp", "pgdp_mismatch", pr)
lg = raw.loan / raw.gdp
cons["贷款/GDP>5"] = add(lg > 5, "loan", "loan_gdp_gt5", lg)
dg = raw.dep / raw.gdp
cons["存款/GDP>5"] = add(dg > 5, "dep", "dep_gdp_gt5", dg)
hk = raw["pop"] / raw.pop_hukou
cons["常住/户籍<0.3或>3"] = add((hk < 0.3) | (hk > 3), "pop", "pop_hukou_ratio", hk)
cons["在岗职工>单位从业人员"] = add(raw.emp_urban > raw.emp * 1.01, "emp_urban", "urban_emp_gt_emp", raw.emp_urban / raw.emp)
S["consistency"] = cons
S["pgdp_ratio_median"] = round(float(pr.median()), 3)

# ---------- 4. Time-series anomalies ----------
jumps = {}
spike = {}
unit = {}
for k in ["gdp", "rev", "exp", "loan", "dep", "pop_hukou", "pop", "firms", "retail", "fai", "inc_rural"]:
    s = raw[k]
    prev = raw.groupby("code")[k].shift(1)
    nxt = raw.groupby("code")[k].shift(-1)
    yoy = s / prev - 1
    jumps[LABEL[k]] = {"n": int(yoy.notna().sum()), "up100": int((yoy > 1).sum()), "down50": int((yoy < -0.5).sum())}
    add(yoy > 1, k, "yoy_gt_+100%", yoy)
    add(yoy < -0.5, k, "yoy_lt_-50%", yoy)
    # Single-year spike: differs by more than 2x from the years before and after, which are close to each other -> typical entry error
    r1, r2 = s / prev, s / nxt
    nb = (prev / nxt - 1).abs() < 0.3
    sp = (((r1 > 2) & (r2 > 2)) | ((r1 < 0.5) & (r2 < 0.5))) & nb
    spike[LABEL[k]] = int(sp.sum())
    add(sp, k, "single_year_spike", r1)
    # Likely unit error: ratio to adjacent years close to 10 / 100 / 1000 / 10000
    lr = np.log10((s / prev).where(lambda x: x > 0))
    u = (lr.abs() > 0.9) & ((lr.abs() - lr.abs().round()).abs() < 0.06)
    unit[LABEL[k]] = int(u.sum())
    add(u, k, "unit_jump_10x", s / prev)
S["jumps"] = jumps
S["spikes"] = spike
S["unit_10x"] = unit

# ---------- 4b. Persistent level shift: jump/drop of 3x or more that is maintained next year relative to the previous 3-year median ----------
# The single-year spike check misses these errors (e.g. Fujin's loan balance from 2020 was recorded at more than ten times the true value)
shift = {}
for k in ["loan", "dep", "rev", "exp", "gdp"]:
    s = raw[k]
    prev = raw.groupby("code")[k].shift(1)
    base = raw.groupby("code")[k].transform(lambda x: x.shift(1).rolling(3, min_periods=2).median())
    nxt = raw.groupby("code")[k].shift(-1) / base
    r = s / prev
    up, dn = (r > 3) & (nxt > 2.5), (r < 1 / 3) & (nxt < 0.4)
    m = up | dn
    shift[LABEL[k]] = {"up": int(up.sum()), "down": int(dn.sum()), "counties": int(raw.loc[m, "code"].nunique())}
    add(m, k, "level_shift", r)
S["level_shift"] = shift
S["manual_corrections"] = pd.read_csv("data/manual_corrections.csv").to_dict("records")

# ---------- 5. Breaks from statistical revisions ----------
raw["g_gdp"] = raw.gdp / raw.groupby("code").gdp.shift(1) - 1
neg = raw.assign(n=raw.g_gdp < 0, v=raw.g_gdp.notna()).groupby("year").apply(
    lambda x: x.n.sum() / max(x.v.sum(), 1), include_groups=False)
S["gdp_neg_share_by_year"] = neg.round(3).to_dict()
pn = raw[raw.g_gdp.notna()].assign(n=lambda x: x.g_gdp < 0).pivot_table(index="prov", columns="year", values="n", aggfunc="mean")
pn.round(3).to_csv("out/gdp_neg_share_prov_year.csv", encoding="utf-8-sig")
med = raw[raw.g_gdp.notna()].pivot_table(index="prov", columns="year", values="g_gdp", aggfunc="median")
med.round(3).to_csv("out/gdp_median_growth_prov_year.csv", encoding="utf-8-sig")
# List the most prominent province-year breaks (median growth < -10%)
br = med.stack().loc[lambda x: x < -0.10].sort_values()
S["prov_year_breaks"] = [{"prov": p, "year": int(y), "median_growth": round(float(v), 3),
                          "neg_share": round(float(pn.loc[p, y]), 3)} for (p, y), v in br.items()]
# Also look at fiscal revenue: 2016 VAT reform, 2020 pandemic
raw["g_rev"] = raw.rev / raw.groupby("code").rev.shift(1) - 1
S["rev_neg_share_by_year"] = raw.assign(n=raw.g_rev < 0, v=raw.g_rev.notna()).groupby("year").apply(
    lambda x: x.n.sum() / max(x.v.sum(), 1), include_groups=False).round(3).to_dict()

# ---------- Combine the flag tables ----------
F = pd.concat(flags, ignore_index=True)
F["var_label"] = F["var"].map(LABEL)
F.to_csv("out/flags_county.csv", index=False, encoding="utf-8-sig")
S["flags_total"] = len(F)
S["flags_by_check"] = F.check.value_counts().to_dict()
S["flagged_county_years"] = int(F[["code", "year"]].drop_duplicates().shape[0])
S["flagged_cy_share"] = round(S["flagged_county_years"] / S["rows"], 3)
json.dump(S, open("out/summary_county.json", "w"), ensure_ascii=False, indent=1, default=str)

# ---------- Figures ----------
# Fig 1: coverage heatmap
fig, ax = plt.subplots(figsize=(10, 7.2))
im = ax.imshow(cov.values, aspect="auto", cmap=CMAP, vmin=0, vmax=1)
ax.set_yticks(range(len(cov)), cov.index, fontsize=8)
ax.set_xticks(range(0, cov.shape[1], 2), cov.columns[::2], fontsize=8)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.outline.set_visible(False)
cb.set_label("非缺失比例", fontsize=8)
ax.set_title("县域库核心变量覆盖率（变量 × 年份，原始数据）", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig("out/fig1_coverage.png"); plt.close()

# Fig 2: share of counties with negative GDP growth (national), highlighting the 2019 census revision
fig, ax = plt.subplots(figsize=(9, 3.6))
yrs = [y for y in neg.index if y > 2000]
vals = [neg[y] for y in yrs]
ax.bar(yrs, vals, color=[C["blue"] if y == 2019 else C["grey"] for y in yrs], width=0.66)
ax.text(2019, neg[2019] + 0.008, f"{neg[2019]:.0%}", ha="center", fontsize=9, fontweight="bold")
ax.text(2019.6, neg[2019] - 0.03, "第四次经济普查后修订", fontsize=8, color=C["ink2"])
nmax = max(neg[y] for y in range(2006, 2014))
ax.hlines(nmax, 2005.7, 2013.3, colors=C["ink2"], linestyles="--", lw=0.8)
ax.text(2005.8, nmax + 0.007, f"2006–2013 年最高 {nmax:.0%}", fontsize=8, color=C["ink2"])
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0)); ax.set_ylim(0, 0.31)
ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
ax.set_title(f"2019 年 {neg[2019]:.0%} 的县名义 GDP 下降，是普通年份的数倍", loc="left", fontsize=11)
ax.set_ylabel("名义 GDP 同比下降的县占比", fontsize=8)
fig.tight_layout(); fig.savefig("out/fig2_gdp_neg.png"); plt.close()

# Fig 3: province × year heatmap of median GDP growth (2012–2024), diverging colors
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
div = LinearSegmentedColormap.from_list("div", ["#b8461c", "#eb6834", "#f6ac8a", "#efeeea", "#9ec5f4", "#3987e5", "#184f95"])
m2 = med.loc[:, 2012:2024]
m2 = m2.loc[m2.min(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(m2.values, aspect="auto", cmap=div, norm=TwoSlopeNorm(0, -0.3, 0.3))
ax.set_yticks(range(len(m2)), m2.index, fontsize=7.5)
ax.set_xticks(range(m2.shape[1]), m2.columns, fontsize=7.5)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
for i in range(m2.shape[0]):
    for j in range(m2.shape[1]):
        v = m2.values[i, j]
        if pd.notna(v) and v < -0.10:
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6, color="white")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.outline.set_visible(False)
cb.set_label("县域名义 GDP 增速中位数", fontsize=8)
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_title("各省县域 GDP 增速中位数：标注了低于 −10% 的省-年", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig("out/fig3_prov_breaks.png"); plt.close()

# Fig 4: completeness of core variables (by province)
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(pc.index, pc.values, color=C["blue"], height=0.68)
for i, v in enumerate(pc.values):
    ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=7, color=C["ink2"])
ax.set_xlim(0, 1.08); ax.tick_params(axis="y", labelsize=7.5, length=0)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("GDP、财政收支、存贷款五项同时有值的县-年占比", fontsize=8)
ax.set_title("核心金融财政变量完整度（按省，2000–2024）", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig("out/fig4_prov_complete.png"); plt.close()
print(json.dumps({k: S[k] for k in ["rows", "counties", "flags_total", "flagged_cy_share", "consistency", "spikes", "unit_10x", "prov_year_breaks"]}, ensure_ascii=False, indent=1))

# ---------- 6. Severity levels + county type ----------
SEV = {  # error = probably an entry/unit error; definition = difference in statistical definition, mostly not an error; break = structural change, needs manual judgment; low = low information
    "negative": "error", "unit_jump_10x": "error", "single_year_spike": "error", "sector_sum_mismatch": "error",
    "rural_gt_total": "error", "rural_hh_gt_total": "error", "ind_gt_gdp2": "error", "loan_gdp_gt5": "error",
    "dep_gdp_gt5": "error", "pop_hukou_ratio": "error", "rural_inc_gt_urban": "error",
    "tax_gt_rev": "definition", "urban_emp_gt_emp": "definition", "pgdp_mismatch": "definition", "selfsuff_gt_1": "definition",
    "yoy_gt_+100%": "break", "yoy_lt_-50%": "break", "stale_3yr": "low", "level_shift": "shift",
}
F["severity"] = F.check.map(SEV)
F.to_csv("out/flags_county.csv", index=False, encoding="utf-8-sig")
S["flags_by_severity"] = F.severity.value_counts().to_dict()
S["flagged_cy_by_severity"] = {s: int(F[F.severity == s][["code", "year"]].drop_duplicates().shape[0]) for s in SEV.values()}
S["error_cy_share"] = round(S["flagged_cy_by_severity"]["error"] / S["rows"], 4)

def ctype(n):
    if n.endswith("区"): return "市辖区"
    if n.endswith("市"): return "县级市"
    return "县/旗"
raw["ctype"] = raw.county.map(ctype)
S["n_by_type"] = raw.drop_duplicates("code").ctype.value_counts().to_dict()
S["core_complete_by_type"] = raw.assign(c=raw[core].notna().all(axis=1)).groupby("ctype").c.mean().round(3).to_dict()
S["loan_cov_by_type"] = raw.groupby("ctype").loan.apply(lambda s: s.notna().mean()).round(3).to_dict()
S["selfsuff_gt1_district_share"] = round(float(raw[(raw.rev / raw.exp) > 1].ctype.eq("市辖区").mean()), 3)
S["tax_gt_rev_years"] = F[F.check == "tax_gt_rev"].year.value_counts().sort_index().to_dict()
S["pgdp_mismatch_years"] = F[F.check == "pgdp_mismatch"].year.value_counts().sort_index().to_dict()
json.dump(S, open("out/summary_county.json", "w"), ensure_ascii=False, indent=1, default=str)
print(S["flags_by_severity"], S["flagged_cy_by_severity"], S["error_cy_share"], S["n_by_type"], S["core_complete_by_type"], S["loan_cov_by_type"])
