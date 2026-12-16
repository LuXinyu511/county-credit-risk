"""Module 2: construction and evaluation of the county fiscal / credit stress label.

Reads   out/county_panel_flagged.csv (output of Module 1), data/exit.pkl, data/cap_结果_已调整.pkl
Writes  out/county_labels.csv, out/label_eval.json, data/labels_full.pkl

Approach
  1. Use only counties and county-level cities (urban districts have too many missing values).
  2. Four components, each measured as a deviation from the provincial median of the year, to remove nationwide institutional changes and statistical revisions:
       F  change in fiscal self-sufficiency (revenue / expenditure), at least 8 percentage points below the provincial median
       R  fiscal revenue growth, at least 25 percentage points below the provincial median
       L  loan balance growth, at least 20 percentage points below the provincial median
       G  nominal GDP growth, at least 10 percentage points below the provincial median, outside province-years with statistical revisions
  3. Persistence filter: after a trigger in year t, the relative change over the two years t-1 -> t+1 must still be below half the threshold,
     to remove entry errors or timing noise where a value drops one year and bounces back the next.
  4. Option A (v1, stress_v1) = F or L, passing the persistence filter, with no error-level issue in the current or previous year.
  5. Main label (stress) = revised version of A: both components become z-values standardized within year and size band (see below),
     removing v1's dependence on fiscal level (counties with high self-sufficiency can "fall 8 points" more easily) and on county size (loan growth is more volatile in small counties).
"""
import json
from common import *

THR = dict(F=-0.08, R=-0.25, L=-0.20, G=-0.10)
P = pd.read_csv("out/county_panel_flagged.csv")
P = P[P.ctype != "市辖区"].sort_values(["code", "year"]).reset_index(drop=True)
g = P.groupby("code")
P["ss"] = P.rev / P.exp

def lag(v, k=1):
    return g[v].shift(k)

def lead(v, k=1):
    return g[v].shift(-k)

def rel(col):
    return P[col] - P.groupby(["prov", "year"])[col].transform("median")

# One-year change
P["d_ss"] = P.ss - lag("ss")
for v in ["rev", "loan", "gdp"]:
    P["g_" + v] = P[v] / lag(v) - 1
# Two-year change (t-1 -> t+1), for persistence; the median is taken over the province-year of t
P["d2_ss"] = lead("ss") - lag("ss")
for v in ["rev", "loan", "gdp"]:
    P["g2_" + v] = lead(v) / lag(v) - 1
for c in ["d_ss", "g_rev", "g_loan", "g_gdp", "d2_ss", "g2_rev", "g2_loan", "g2_gdp"]:
    P["rel_" + c] = rel(c)

comp = {"F": ("rel_d_ss", "rel_d2_ss"), "R": ("rel_g_rev", "rel_g2_rev"),
        "L": ("rel_g_loan", "rel_g2_loan"), "G": ("rel_g_gdp", "rel_g2_gdp")}
for k, (one, two) in comp.items():
    hit = P[one] <= THR[k]
    if k == "G":
        hit &= P.rev_break == 0
    P["ev_" + k] = hit.astype("Int8").where(P[one].notna())
    P["ev_" + k + "_p"] = (hit & (P[two] <= THR[k] / 2)).astype("Int8").where(P[two].notna())

# Absolute-threshold version (for comparison)
P["abs_stress"] = ((P.d_ss <= -0.05) | (P.g_loan < 0)).astype("Int8").where(P.d_ss.notna() & P.g_loan.notna())
# Relative thresholds without the persistence filter
P["rel_stress"] = ((P.ev_F == 1) | (P.ev_L == 1)).astype("Int8").where(P.ev_F.notna() & P.ev_L.notna())
# Option A (v1): F or L, in percentage points / growth gap
clean = (P.n_err == 0) & (lag("n_err").fillna(0) == 0)
P["stress_v1"] = (((P.ev_F_p == 1) | (P.ev_L_p == 1)) & clean).astype("Int8").where(P.ev_F_p.notna() & P.ev_L_p.notna())

# Main label (revised A, v3): no dependence on fiscal level or county size, and excludes "one-off spike then return to normal"
#   Base = median of the county's level over the past 3 years (t-3..t-1), not moved by a single abnormal spike.
#   F*: ln(self-sufficiency_t) - ln(base self-sufficiency); L*: ln(loans_t) - ln(base loans)
#   Subtract the provincial median of the year, then divide by the robust standard deviation (MAD × 1.4826) within the same year and size band to get z; threshold z ≤ -2.
#   Size bands are quintiles of fiscal expenditure (F) / loan balance (L) in the year before the event.
#   Persistence: z in year t+1 relative to the same base ≤ -1 (still below normal a year later).
mad = lambda s: (s - s.median()).abs().median() * 1.4826
def q5(col):
    return P.groupby("year")[col].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False) if x.notna().sum() >= 5 else np.nan)
P["exp_l"], P["loan_l"] = lag("exp"), lag("loan")
P["band_F"], P["band_L"] = q5("exp_l"), q5("loan_l")
pos = lambda v: v.where(v > 0)
P["b_ss"] = g["ss"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).median())
P["b_loan"] = g["loan"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).median())
P["x_ss"] = np.log(pos(P.ss)) - np.log(pos(P.b_ss))
P["x2_ss"] = np.log(pos(lead("ss"))) - np.log(pos(P.b_ss))
P["x_loan"] = np.log(pos(P.loan)) - np.log(pos(P.b_loan))
P["x2_loan"] = np.log(pos(lead("loan"))) - np.log(pos(P.b_loan))
for c in ["x_ss", "x2_ss", "x_loan", "x2_loan"]:
    P["rel_" + c] = rel(c)
P["z_ss"] = P.rel_x_ss / P.groupby(["year", "band_F"]).rel_x_ss.transform(mad)
P["z2_ss"] = P.rel_x2_ss / P.groupby(["year", "band_F"]).rel_x2_ss.transform(mad)
P["z_loan"] = P.rel_x_loan / P.groupby(["year", "band_L"]).rel_x_loan.transform(mad)
P["z2_loan"] = P.rel_x2_loan / P.groupby(["year", "band_L"]).rel_x2_loan.transform(mad)
P["ev_Fs_p"] = ((P.z_ss <= -2) & (P.z2_ss <= -1)).astype("Int8").where(P.z2_ss.notna())
P["ev_Lz_p"] = ((P.z_loan <= -2) & (P.z2_loan <= -1)).astype("Int8").where(P.z2_loan.notna())
# Exclude windows affected by persistent level shifts: if revenue/expenditure (F) or loans (L) shifted between t-3 and t+1, leave that component undetermined
def in_window(col):
    x = P[col].fillna(0).astype(int)
    gg = x.groupby(P.code)
    return (x + gg.shift(1).fillna(0) + gg.shift(2).fillna(0) + gg.shift(3).fillna(0) + gg.shift(-1).fillna(0)) > 0
P["win_shift_F"] = in_window("shift_rev") | in_window("shift_exp")
P["win_shift_L"] = in_window("shift_loan")
E_shift = {"F_events_removed": int(((P.ev_Fs_p == 1) & P.win_shift_F).sum()), "L_events_removed": int(((P.ev_Lz_p == 1) & P.win_shift_L).sum())}
P.loc[P.win_shift_F, "ev_Fs_p"] = pd.NA
P.loc[P.win_shift_L, "ev_Lz_p"] = pd.NA
# 1 if any valid component triggers (and the data are clean); otherwise 0 if both components are valid; otherwise undetermined (empty)
hit = (P.ev_Fs_p == 1).fillna(False).astype(bool) | (P.ev_Lz_p == 1).fillna(False).astype(bool)
both = (P.ev_Fs_p.notna() & P.ev_Lz_p.notna()).astype(bool)
P["stress"] = pd.Series(np.select([hit & clean, both], [1.0, 0.0], np.nan), index=P.index).astype("Int8")
# Check for spike-then-return: was the year before the event itself an abnormal spike (z ≥ 2 relative to the year before it)?
P["_dl"] = np.log(pos(P.ss)) - np.log(pos(lag("ss")))
P["_rdl"] = rel("_dl")
P["_zdl"] = P._rdl / P.groupby(["year", "band_F"])._rdl.transform(mad)
P["spike_prev"] = g["_zdl"].shift(1) >= 2
# Alternatives: recommended A = stress (F or L); B adds fiscal revenue (F or L or R); C uses looser thresholds (F −6pp, L −15pp)
okB = P.ev_F_p.notna() & P.ev_L_p.notna()
P["stress_b"] = (((P.ev_F_p == 1) | (P.ev_L_p == 1) | (P.ev_R_p == 1)) & clean).astype("Int8").where(okB)
P["stress_c"] = ((((P.rel_d_ss <= -0.06) & (P.rel_d2_ss <= -0.03)) | ((P.rel_g_loan <= -0.15) & (P.rel_g2_loan <= -0.075))) & clean).astype("Int8").where(okB)
# Target: stress events that are new next year (county-years already under stress are excluded, just as default models cover only performing loans)
def onset(col):
    nxt = g[col].shift(-1)
    return nxt.where(P[col] != 1)
P["y_next_any"] = g["stress"].shift(-1)
P["y_next"] = onset("stress")
P["y_next_b"] = onset("stress_b")
P["y_next_c"] = onset("stress_c")
P["y_next_v1"] = onset("stress_v1")

E = {}
yrs = range(2003, 2024)
def rate_by_year(col):
    return P[P.year.isin(yrs)].groupby("year")[col].mean().round(4)
for c in ["abs_stress", "rel_stress", "stress_v1", "stress", "ev_F_p", "ev_R_p", "ev_L_p", "ev_G_p", "ev_Fs_p", "ev_Lz_p"]:
    E[c + "_rate"] = round(float(P.loc[P.year.isin(yrs), c].mean()), 4)
    E[c + "_by_year"] = rate_by_year(c).to_dict()
    r = rate_by_year(c)
    E[c + "_cv_years"] = round(float(r.std() / r.mean()), 3)  # Coefficient of variation across years: the smaller, the less affected by nationwide shocks

# Noise: does it bounce back the year after a trigger (relative change in the opposite direction beyond the threshold)?
for k, (one, _) in comp.items():
    nxt = g[one].shift(-1)
    raw_hit = P["ev_" + k] == 1
    E[f"rebound_share_{k}_raw"] = round(float((nxt[raw_hit] >= -THR[k]).mean()), 3)
    p_hit = P["ev_" + k + "_p"] == 1
    E[f"rebound_share_{k}_persist"] = round(float((nxt[p_hit] >= -THR[k]).mean()), 3)
# Overlap with data problems
for c in ["rel_stress", "stress_v1", "stress"]:
    h = P[c] == 1
    E[c + "_with_err_share"] = round(float(((P.n_err > 0) | (lag("n_err") > 0))[h].mean()), 3)
    E[c + "_in_revision_share"] = round(float((P.rev_break == 1)[h].mean()), 3)
# Overlap between components (Jaccard)
def jac(a, b):
    A, B = P[a] == 1, P[b] == 1
    return round(float((A & B).sum() / max((A | B).sum(), 1)), 3)
E["jaccard"] = {f"{a}-{b}": jac(f"ev_{a}_p", f"ev_{b}_p") for a, b in [("F", "R"), ("F", "L"), ("F", "G"), ("R", "L"), ("L", "G"), ("R", "G"), ("Fs", "Lz")]}
# Persistence: P(stress_{t+1}=1 | stress_t=1) vs baseline
nx = g["stress"].shift(-1)
E["p_next_given_stress"] = round(float(nx[P.stress == 1].mean()), 3)
E["p_next_given_nostress"] = round(float(nx[P.stress == 0].mean()), 3)
E["n_label_rows"] = int(P.stress.notna().sum())
E["n_pos"] = int((P.stress == 1).sum())
E["n_counties"] = int(P.code.nunique())

# ---------- Validity test 1: do county economies really weaken after a stress event? ----------
# Compare cumulative relative growth of registered population, GDP, loans and number of large firms over t+1..t+3
for v in ["pop_hukou", "gdp", "loan", "firms"]:
    P[f"f3_{v}"] = lead(v, 3) / P[v] - 1
    P[f"rel_f3_{v}"] = rel(f"f3_{v}")
val = {}
for v in ["pop_hukou", "gdp", "loan", "firms"]:
    s = P.groupby("stress")[f"rel_f3_{v}"].median()
    val[v] = {"stress": round(float(s.get(1, np.nan)), 4), "no_stress": round(float(s.get(0, np.nan)), 4)}
E["future_3y_rel_growth_median"] = val
from scipy import stats
tt = {}
for lab in ["stress", "stress_v1"]:
    tt[lab] = {}
    for v in ["gdp", "firms", "loan", "pop_hukou"]:
        a = P.loc[P[lab] == 1, f"rel_f3_{v}"].dropna(); b = P.loc[P[lab] == 0, f"rel_f3_{v}"].dropna()
        a = a.clip(a.quantile(.01), a.quantile(.99)); b = b.clip(b.quantile(.01), b.quantile(.99))
        tt[lab][v] = {"stress_mean": round(float(a.mean()), 4), "other_mean": round(float(b.mean()), 4),
                      "diff": round(float(a.mean() - b.mean()), 4), "p": float(stats.ttest_ind(a, b, equal_var=False).pvalue), "n_stress": int(len(a))}
E["future_3y_ttest"] = tt

# ---------- Validity test 2: do closure counties have more stress events after 2016? ----------
ex = pd.read_pickle("data/exit.pkl")
cap = pd.read_pickle("data/cap_结果_已调整.pkl")
first = ex[ex.year <= 2020].groupby("county_code").year.min()
P["coal"] = P.code.isin(set(cap.county_code) | set(ex.county_code))
P["exit"] = P.code.isin(first.index)
grp = np.select([P.exit, P.coal], ["关停县", "有煤矿未关停"], "无煤矿县")
P["coal_group"] = grp
cv = P[P.year.between(2010, 2023)].assign(post=lambda d: np.where(d.year >= 2016, "2016–2023", "2010–2015"))
tab = cv.groupby(["coal_group", "post"]).stress.mean().unstack().round(4)
E["coal_validation"] = tab.to_dict()
E["coal_group_n"] = P.drop_duplicates("code").coal_group.value_counts().to_dict()
# Event rate around the closure year (event-study style)
P = P.join(P.code.map(first).rename("first_exit"))
P["rel_t"] = P.year - P.first_exit
es = P[P.exit & P.rel_t.between(-5, 5)].groupby("rel_t").stress.mean().round(4)
E["coal_event_time"] = es.to_dict()
base_rate = P[(P.coal_group == "无煤矿县") & P.year.between(2011, 2023)].groupby("year").stress.mean()
E["nocoal_rate_2011_2023"] = base_rate.round(4).to_dict()

E["level_shift_removed"] = E_shift
E["spike_prev_share"] = {"F_events": round(float(P.loc[(P.ev_Fs_p == 1) & P.year.isin(yrs), "spike_prev"].mean()), 3),
                         "all_rows": round(float(P.loc[P.year.isin(yrs) & P._zdl.notna(), "spike_prev"].mean()), 3)}
# ---------- Balance across fiscal level and county size ----------
w = P[P.year.isin(yrs)].copy()
w["ss_l"] = P.loc[w.index].pipe(lambda d: lag("ss").loc[d.index])
qq = lambda x: pd.qcut(x.rank(method="first"), 5, labels=False) if x.notna().sum() >= 5 else x * np.nan
w["q_ss"] = w.groupby("year").ss_l.transform(qq)
w["q_sz"] = w.groupby("year").loan_l.transform(qq)
w["q_ex"] = w.groupby("year").exp_l.transform(qq)
E["balance"] = {c: {"by_ss_quintile": w.groupby("q_ss")[c].mean().round(4).tolist(),
                    "by_size_quintile": w.groupby("q_sz")[c].mean().round(4).tolist(),
                    "by_exp_quintile": w.groupby("q_ex")[c].mean().round(4).tolist()}
                for c in ["ev_F_p", "ev_L_p", "ev_Fs_p", "ev_Lz_p", "stress_v1", "stress"]}

# Next-year label by quintile of current self-sufficiency (residual mean reversion at prediction time)
v = P[P.year.between(2008, 2015)].copy()
v["q"] = v.groupby("year").ss.transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
E["next_by_ss_quintile"] = {lab: v.groupby("q")[lab].mean().round(4).tolist() for lab in ["y_next", "y_next_v1"]}

# ---------- By province ----------
E["by_prov"] = P[P.year.isin(yrs)].groupby("prov").stress.mean().sort_values(ascending=False).round(4).to_dict()
# Usable modeling window: features in year t, label in year t+1
win = P[P.year.between(2008, 2023) & P.y_next.notna()]
E["onset_vs_any"] = {"any_rate": round(float(P.loc[P.year.between(2008, 2022), "y_next_any"].mean()), 4),
                      "onset_rate": round(float(P.loc[P.year.between(2008, 2022), "y_next"].mean()), 4),
                      "rows_excluded_in_stress": int(((P.stress == 1) & P.year.between(2008, 2022)).sum())}
E["model_window"] = {"rows": int(len(win)), "pos": int(win.y_next.sum()), "rate": round(float(win.y_next.mean()), 4),
                     "train_2008_2017": int(win[win.year <= 2017].shape[0]),
                     "test_2018_2023": int(win[win.year >= 2018].shape[0])}
json.dump(E, open("out/label_eval.json", "w"), ensure_ascii=False, indent=1, default=str)

keep = ["code", "prov", "city", "county", "year", "ss", "d_ss", "g_rev", "g_loan", "g_gdp",
        "rel_d_ss", "rel_g_rev", "rel_g_loan", "rel_g_gdp",
        "ev_F", "ev_R", "ev_L", "ev_G", "ev_F_p", "ev_R_p", "ev_L_p", "ev_G_p",
        "ev_Fs_p", "ev_Lz_p", "z_ss", "z_loan", "abs_stress", "rel_stress", "stress", "stress_v1", "stress_b", "stress_c", "y_next", "y_next_any", "y_next_v1", "y_next_b", "y_next_c", "coal_group", "first_exit"]
P[keep].to_csv("out/county_labels.csv", index=False, encoding="utf-8-sig")
P.to_pickle("data/labels_full.pkl")
print(json.dumps({k: E[k] for k in E if not k.endswith("_by_year") and k not in ("by_prov", "nocoal_rate_2011_2023")}, ensure_ascii=False, indent=1))
