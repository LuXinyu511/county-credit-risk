import warnings
warnings.filterwarnings("ignore")
"""Module 2 (continued): feature engineering.

Reads   out/county_panel_flagged.csv, out/county_labels.csv, data/exit.pkl, data/cap_结果_已调整.pkl, data/coal_ppi.csv
Writes  out/features.csv (county-year × features + labels y_next / y_next_b + sample split)
        out/feature_dict.csv (feature dictionary)

Principle: features for year t use information up to year t only; the target is a stress event in year t+1 (y_next).
Exception: the coal-dependence features use 2012 GDP and total closures over 2016–2020 (see docs/features.md, Section 1).
Note: stress_t itself needs data from year t+1 (persistence filter), so stress-history features may only use stress up to year t-1.
"""
from common import *

P = pd.read_csv("out/county_panel_flagged.csv")
P = P[P.ctype != "市辖区"].sort_values(["code", "year"]).reset_index(drop=True)
L = pd.read_csv("out/county_labels.csv")[["code", "year", "stress", "stress_v1", "y_next", "y_next_any", "y_next_v1", "y_next_b", "z_ss", "z_loan"]]
P = P.merge(L, on=["code", "year"], how="left")
g = P.groupby("code")
D = {}  # Feature dictionary: name -> (group, description)

def lag(v, k=1):
    return g[v].shift(k)

def sdiv(a, b):
    return (a / b).where((b > 0) & a.notna())

def add(name, s, cat, desc):
    P[name] = s.replace([np.inf, -np.inf], np.nan)
    D[name] = (cat, desc)

def pmed(col):
    return P.groupby(["prov", "year"])[col].transform("median")

# ---------- Fiscal ----------
P["_ss"] = sdiv(P.rev, P.exp)
add("ss", P._ss, "财政", "财政自给率：一般预算收入 ÷ 支出")
add("d_ss", P._ss - lag("_ss"), "财政", "财政自给率的年变化")
add("d3_ss", P._ss - lag("_ss", 3), "财政", "财政自给率三年变化")
add("rel_ss", P._ss - pmed("_ss"), "财政", "财政自给率减本省当年中位数")
add("rel_d_ss", P.d_ss - pmed("d_ss"), "财政", "财政自给率年变化减本省中位数")
add("g_rev", sdiv(P.rev, lag("rev")) - 1, "财政", "财政收入增速")
add("g_exp", sdiv(P.exp, lag("exp")) - 1, "财政", "财政支出增速")
add("rev_gdp", sdiv(P.rev, P.gdp), "财政", "财政收入 ÷ GDP")
add("exp_gdp", sdiv(P.exp, P.gdp), "财政", "财政支出 ÷ GDP（财政规模，越大越依赖转移支付）")
add("gap_gdp", sdiv(P.exp - P.rev, P.gdp), "财政", "财政缺口 ÷ GDP")
add("vol_g_rev", g["g_rev"].transform(lambda s: s.rolling(4, min_periods=3).std()), "财政", "过去 4 年财政收入增速的标准差")

# ---------- Credit ----------
add("loan_gdp", sdiv(P.loan, P.gdp), "信贷", "贷款余额 ÷ GDP（杠杆）")
add("dep_gdp", sdiv(P.dep, P.gdp), "信贷", "储蓄存款 ÷ GDP")
add("ldr", sdiv(P.loan, P.dep), "信贷", "贷款 ÷ 储蓄存款（贷存比）")
add("d_loan_gdp", P.loan_gdp - g["loan_gdp"].shift(1), "信贷", "贷款/GDP 的年变化")
add("g_loan", sdiv(P.loan, lag("loan")) - 1, "信贷", "贷款余额增速")
add("g3_loan", sdiv(P.loan, lag("loan", 3)) ** (1 / 3) - 1, "信贷", "贷款余额三年年均增速")
add("rel_g_loan", P.g_loan - pmed("g_loan"), "信贷", "贷款增速减本省中位数")
add("g_dep", sdiv(P.dep, lag("dep")) - 1, "信贷", "储蓄存款增速")
add("rel_g_dep", P.g_dep - pmed("g_dep"), "信贷", "存款增速减本省中位数")

# ---------- Economic structure ----------
add("ln_gdp", np.log(P.gdp.where(P.gdp > 0)), "经济", "ln GDP（万元）")
add("ln_pgdp", np.log(sdiv(P.gdp * 1e4, P.pop_hukou * 1e4)), "经济", "ln 人均 GDP（按户籍人口，元）")
add("g_gdp", sdiv(P.gdp, lag("gdp")) - 1, "经济", "名义 GDP 增速")
add("rel_g_gdp", P.g_gdp - pmed("g_gdp"), "经济", "GDP 增速减本省中位数")
add("g3_gdp", sdiv(P.gdp, lag("gdp", 3)) ** (1 / 3) - 1, "经济", "GDP 三年年均增速")
add("sh1", sdiv(P.gdp1, P.gdp), "经济", "第一产业占比")
add("sh2", sdiv(P.gdp2, P.gdp), "经济", "第二产业占比")
add("d_sh2", P.sh2 - g["sh2"].shift(1), "经济", "二产占比年变化")
add("firms_pc", sdiv(P.firms, P.pop_hukou), "经济", "每万人规上工业企业数")
add("g_firms", sdiv(P.firms, lag("firms")) - 1, "经济", "规上企业数增速")
add("retail_gdp", sdiv(P.retail, P.gdp), "经济", "社零总额 ÷ GDP")
add("fai_gdp", sdiv(P.fai, P.gdp), "经济", "城镇固定资产投资 ÷ GDP（缺失较多）")
add("ln_inc_rural", np.log(P.inc_rural.where(P.inc_rural > 0)), "经济", "ln 农村居民人均可支配收入")
add("g_inc_rural", sdiv(P.inc_rural, lag("inc_rural")) - 1, "经济", "农村收入增速")

# ---------- Population and public services ----------
add("ln_pop", np.log(P.pop_hukou.where(P.pop_hukou > 0)), "人口", "ln 户籍人口")
add("g3_pop", sdiv(P.pop_hukou, lag("pop_hukou", 3)) - 1, "人口", "户籍人口三年变化")
add("g3_students", sdiv(P.students, lag("students", 3)) - 1, "人口", "小学在校生三年变化（家庭外流的信号）")
add("beds_pc", sdiv(P.beds, P.pop_hukou), "人口", "每万人医院床位")

# ---------- Stress history (only stress up to t-1; for year t, only raw triggers without the persistence test) ----------
add("z_ss", P.z_ss, "财政", "财政自给率相对自身过去 3 年中位数的对数偏离，减本省中位数后按同年同支出规模档标准化（主标签财政分量的连续版）")
add("z_loan", P.z_loan, "信贷", "贷款余额相对自身过去 3 年中位数的对数偏离，减本省中位数后按同年同规模档标准化（主标签信贷分量的连续版）")
add("evF_t", (P.z_ss <= -2).astype(float).where(P.z_ss.notna()), "历史", "t 年财政分量是否触发（不含持续性检验）")
add("evL_t", (P.z_loan <= -2).astype(float).where(P.z_loan.notna()), "历史", "t 年信贷分量是否触发（不含持续性检验）")
add("stress_lag1", lag("stress"), "历史", "t-1 年是否为压力事件")
add("stress_cnt5", g["stress"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum()), "历史", "t-5 到 t-1 年压力事件次数")

# ---------- Provincial environment ----------
for v, nm in [("g_gdp", "GDP"), ("g_rev", "财政收入"), ("g_loan", "贷款")]:
    add(f"prov_{v}", pmed(v), "省级", f"本省当年县域{nm}增速中位数")
reg = P.region.fillna("未知")
for r in ["东部", "中部", "西部"]:  # The region field in the county database has only three classes; the northeast is included in the east
    add(f"reg_{r}", (reg == r).astype(float), "省级", f"地区虚拟变量：{r}")

# ---------- Coal exposure ----------
ex = pd.read_pickle("data/exit.pkl")
cap = pd.read_pickle("data/cap_结果_已调整.pkl").drop_duplicates("county_code").set_index("county_code").capacity
ex = ex[ex.year <= 2020]
closed_total = ex.groupby("county_code").close_num.sum()          # close_num = closed capacity (10,000 t/yr); see Module 1
coal_cap = cap.reindex(cap.index.union(closed_total.index)).fillna(0) + closed_total.reindex(cap.index.union(closed_total.index)).fillna(0)
gdp12 = P[P.year == 2012].set_index("code").gdp
add("coal_county", P.code.isin(coal_cap[coal_cap > 0].index).astype(float), "煤炭", "是否产煤县（基期表或关停记录中出现）")
add("coal_int", P.code.map(coal_cap).fillna(0) / P.code.map(gdp12 / 1e4), "煤炭", "煤炭依赖度：(基期产能 + 2016–2020 关停产能) 万吨 ÷ 2012 年 GDP 亿元")
ppi = pd.read_csv("data/coal_ppi.csv").set_index("year").coal_ppi
P["_dp"] = np.log(P.year.map(ppi) / 100)
add("coal_price_chg", P._dp, "煤炭", "全国煤炭开采洗选业出厂价格对数变化（2012 年缺）")
add("coal_shock", P.coal_int * P._dp, "煤炭", "煤炭依赖度 × 当年煤价变化")
add("coal_shock_lag", P.coal_int * P.year.map(lambda y: np.log(ppi.get(y - 1, np.nan) / 100)), "煤炭", "煤炭依赖度 × 上年煤价变化")
cy = ex.groupby(["county_code", "year"]).close_num.sum()
P["_closed"] = [cy.get((c, y), 0.0) for c, y in zip(P.code, P.year)]
P["_cum_closed"] = g["_closed"].cumsum()
add("closed_t", (P._closed > 0).astype(float), "煤炭", "t 年是否有关停")
add("closed_share", sdiv(P._cum_closed, P.code.map(coal_cap)).fillna(0), "煤炭", "截至 t 年累计关停产能占煤炭产能的比例")

# ---------- Data quality ----------
add("n_break", P.n_break.astype(float), "数据质量", "t 年 break 级问题个数")
add("n_def", P.n_def.astype(float), "数据质量", "t 年 definition 级问题个数")
add("n_shift", g["n_shift"].transform(lambda s: s.rolling(3, min_periods=1).sum()).astype(float), "数据质量", "t-2 到 t 年持续性跳变的次数")
core = ["gdp", "rev", "exp", "loan", "dep", "firms", "retail", "inc_rural", "pop_hukou"]
add("n_missing", P[core].isna().sum(axis=1).astype(float), "数据质量", "9 个核心变量中缺失的个数")

# ---------- Sample and split ----------
P["split"] = np.select([P.year.between(2008, 2015), P.year.between(2016, 2017), P.year.between(2018, 2022)],
                       ["train", "valid", "test"], "none")
feat = list(D)
# For scoring: 2023 features (predicting 2024, label unknown)
P.loc[P.year == 2023, "split"] = "score"
P.loc[P.split == "score", ["code", "prov", "city", "county", "year", "split"] + feat].to_csv(
    "out/features_score2023.csv", index=False, encoding="utf-8-sig")
out = P.loc[P.split.isin(["train", "valid", "test"]), ["code", "prov", "city", "county", "year", "split", "y_next", "y_next_any", "y_next_v1", "y_next_b"] + feat]
out = out[out.y_next_any.notna()]  # Keep rows already under stress this year (y_next is empty) for the comparison that includes continuing stress
out.to_csv("out/features.csv", index=False, encoding="utf-8-sig")
pd.DataFrame([(k, *v) for k, v in D.items()], columns=["feature", "category", "description"]).to_csv(
    "out/feature_dict.csv", index=False, encoding="utf-8-sig")
print(out.shape, out[out.y_next.notna()].split.value_counts().to_dict(), out.groupby("split").y_next.mean().round(4).to_dict(), len(feat))
