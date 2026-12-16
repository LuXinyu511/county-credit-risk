"""Module 1 (continued): quality diagnostics for the thesis (FYP) coal-capacity data and the environmental/economic panels.
Writes out/summary_fyp.json, out/flags_fyp.csv, out/fig5_close_num_tiers.png, out/fig6_exit_vs_base.png
"""
import json
from common import *

S, flags = {}, []
ex = pd.read_pickle("data/exit.pkl")
cap = pd.read_pickle("data/cap_结果_已调整.pkl")
pend = pd.read_pickle("data/cap_调整明细_待核实.pkl")
appl = pd.read_pickle("data/cap_调整明细_已应用.pkl")
env = pd.read_pickle("data/env.pkl")
econ = pd.read_pickle("data/econ.pkl")
so2_o = pd.read_pickle("data/raw_SO2原始数据.pkl")
so2_f = pd.read_pickle("data/raw_SO2线性填补_下载.pkl")
raw = load_county("raw")
lin = load_county("lin")

# ---------- 1. Closure data: meaning of the two columns ----------
TIERS = {3, 6, 9, 15, 21, 30, 45, 60, 90, 120, 150, 180, 240, 300}
S["exit_rows"] = len(ex)
S["exit_counties"] = int(ex.county_code.nunique())
S["exit_capacity_col_values"] = ex.capacity.value_counts().sort_index().head(10).to_dict()
S["exit_closenum_top"] = ex.close_num.value_counts().head(10).to_dict()
S["closenum_on_tier_share"] = round(float(ex.close_num.isin(TIERS).mean()), 3)
S["capacity_col_int_le5_share"] = round(float((ex.capacity <= 5).mean()), 3)
S["totals"] = {"sum_capacity_col": int(ex.capacity.sum()), "sum_close_num_col": int(ex.close_num.sum())}
g = ex.groupby("county_code").agg(n_mines=("capacity", "sum"), exit_cap=("close_num", "sum"))
S["implied_cap_per_mine_median_wt"] = round(float((g.exit_cap / g.n_mines).median()), 1)
# Cross-check for Shanxi 2016–2018: official figures (excluding centrally owned firms) are 88 mines closed and 88.41 million t removed
sx = ex[(ex.province == "shanxi") & ex.year.between(2016, 2018)]
S["shanxi_2016_18"] = {"capacity_col": int(sx.capacity.sum()), "close_num_col": int(sx.close_num.sum()),
                       "official_mines": 88, "official_capacity_wt": 8841}
# Which column exit_capacity in the thesis panel comes from
e = env[env.exit_capacity > 0][["county_code", "year", "exit_capacity"]].merge(
    ex.groupby(["county_code", "year"]).capacity.sum().reset_index(), on=["county_code", "year"])
S["env_exit_capacity_equals_capacity_col"] = round(float((e.exit_capacity == e.capacity).mean()), 3)
S["exit_after_2020_rows"] = int((ex.year > 2020).sum())
S["exit_codes_not_in_env"] = sorted(set(ex.county_code) - set(env.county_code))
S["exit_codes_not_in_db"] = len(set(ex.county_code) - set(raw.code))

# ---------- 2. Baseline capacity table ----------
base = cap.drop_duplicates("county_code").set_index("county_code").capacity
S["base_rows"], S["base_dup_codes"] = len(cap), int(cap.county_code.duplicated().sum())
S["base_total_wt"] = int(cap.capacity.sum())
S["base_adjusted_rows"] = int((cap.net_change_applied != 0).sum())
S["pending_rows"], S["pending_capacity_wt"] = len(pend), int(pend.capacity.sum())
S["pending_share_of_base"] = round(S["pending_capacity_wt"] / S["base_total_wt"], 3)
S["pending_reasons"] = pend.reason.value_counts().to_dict()
S["applied_rows"], S["applied_city_level_only"] = len(appl), int((appl.matched_city == appl.matched_county).sum())
S["applied_notes"] = appl.note.value_counts().to_dict()
S["base_codes_not_in_db"] = len(set(cap.county_code) - set(raw.code))
g = g.join(base.rename("base"))
S["exit_counties_missing_base"] = int(g.base.isna().sum())
r = g.exit_cap / g.base
S["exit_gt_base_if_swapped"] = int((r > 1).sum())
S["exit_base_ratio_n"] = int(r.notna().sum())
S["exit_base_ratio_median_if_swapped"] = round(float(r.median()), 2)
g.assign(ratio=r).to_csv("out/exit_vs_base_by_county.csv", encoding="utf-8-sig")

# Whether base_capacity_2014 in the panel is missing in some years
b = env.pivot_table(index="county_code", columns="year", values="base_capacity_2014", aggfunc="first")
only14 = b[2014].notna() & b[2015].isna()
S["base_only_in_2014_counties"] = int(only14.sum())
S["base_all_years_counties"] = int((b[2014].notna() & b[2015].notna()).sum())
S["base_only14_ever_exit"] = int(env[env.county_code.isin(b.index[only14])].groupby("county_code").ever_exit.max().sum())
t = env[(env.ever_exit == 1) & (env.year >= 2016)]
S["treated_post_exit_ratio_missing"] = round(float(t.exit_ratio.isna().mean()), 3)
d = env.dropna(subset=["first_exit_year"])
S["did_definition_mismatch"] = int(((d.year >= d.first_exit_year).astype(int) != d.did).sum())
S["cohorts"] = env.groupby("first_exit_year").county_code.nunique().to_dict()

# ---------- 3. Environmental panel ----------
c = "工业废气中二氧化硫排放量(吨)"
S["so2_provinces"] = so2_o["所属省份"].nunique()
S["so2_counties"] = int(so2_o["行政区划代码"].nunique())
S["so2_orig_nonnull"] = round(float(so2_o[c].notna().mean()), 3)
mm = env.merge(so2_o[["行政区划代码", "年份", c]].rename(columns={c: "o"}),
               left_on=["county_code", "year"], right_on=["行政区划代码", "年份"], how="left")
S["env_so2_nonnull"] = int(env.so2_ton.notna().sum())
S["env_so2_observed"] = int((mm.so2_ton.notna() & mm.o.notna()).sum())
S["env_so2_imputed_share"] = round(1 - S["env_so2_observed"] / S["env_so2_nonnull"], 3)
x = so2_f.sort_values(["行政区划代码", "年份"])
S["so2_filled_flat_share"] = round(float((x.groupby("行政区划代码")[c].diff() == 0).sum() / x[c].notna().sum()), 3)
S["env_cov_by_year"] = env.groupby("year")[["pm25_mean", "wind", "rain", "so2_ton"]].apply(lambda z: z.notna().mean()).round(3).to_dict()
S["rain_range"] = [float(env.rain.min()), float(env.rain.max())]
S["env_codes_not_in_db"] = len(set(env.county_code) - set(raw.code))

# ---------- 4. Economic panel vs county database ----------
m = econ.merge(raw[["code", "year", "gdp", "rev"]], left_on=["county_code", "year"], right_on=["code", "year"],
               how="left", suffixes=("", "_db"))
m2 = econ.merge(lin[["code", "year", "gdp"]], left_on=["county_code", "year"], right_on=["code", "year"],
                how="left", suffixes=("", "_lin"))
S["econ_gdp_match_raw"] = round(float((m.gdp == m.gdp_db).mean()), 3)
S["econ_gdp_present_raw_missing"] = int((m.gdp.notna() & m.gdp_db.isna()).sum())
S["econ_gdp_present_raw_missing_match_lin"] = int(((m.gdp.notna() & m.gdp_db.isna()) & (m2.gdp == m2.gdp_lin)).sum())
S["econ_cov_by_year"] = econ.groupby("year")[["pgdp", "urban_inc", "rural_inc", "total_pop"]].apply(lambda z: z.notna().mean()).round(3).to_dict()
json.dump(S, open("out/summary_fyp.json", "w"), ensure_ascii=False, indent=1, default=str)

# ---------- Figures ----------
vc = ex.close_num.value_counts()
top = vc[vc.index <= 150].sort_index()
fig, ax = plt.subplots(figsize=(9, 3.4))
cols = [C["orange"] if v in TIERS else C["grey"] for v in top.index]
ax.bar(range(len(top)), top.values, color=cols, width=0.75)
ax.set_xticks(range(len(top)), top.index, fontsize=6.5, rotation=90)
ax.set_ylabel("记录数", fontsize=8); ax.set_xlabel("close_num 取值", fontsize=8)
ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
ax.set_title("close_num 的取值集中在煤矿产能标准档位（橙色：6/9/15/30/45/60/90/120 等，万吨/年）", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig("out/fig5_close_num_tiers.png"); plt.close()

fig, ax = plt.subplots(figsize=(6, 4.6))
gg = g.dropna()
ax.scatter(gg.base, gg.exit_cap, s=14, color=C["blue"], alpha=0.75, edgecolor="white", linewidth=0.5)
lim = [1, max(gg.base.max(), gg.exit_cap.max()) * 1.2]
ax.plot(lim, lim, color=C["ink2"], lw=1, ls="--")
ax.text(lim[1] * 0.5, lim[1] * 0.62, "关停 = 基期产能", fontsize=8, color=C["ink2"], rotation=38)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("基期产能表中的县级产能（万吨/年，对数轴）", fontsize=8)
ax.set_ylabel("累计关停产能（按 close_num 计，万吨/年）", fontsize=8)
ax.set_title(f"{S['exit_gt_base_if_swapped']} 个县的累计关停产能超过“基期”产能", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig("out/fig6_exit_vs_base.png"); plt.close()
print(json.dumps(S, ensure_ascii=False, indent=1, default=str)[:4000])
