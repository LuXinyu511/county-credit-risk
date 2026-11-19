"""模块二：县域财政 / 信用压力标签的构造与评估。

输入  out/county_panel_flagged.csv（模块一输出）、data/exit.pkl、data/cap_结果_已调整.pkl
输出  out/county_labels.csv、out/label_eval.json、out/fig7_*.png ~ fig10_*.png

思路
  1. 只用县和县级市（市辖区缺失过多）。
  2. 四个分量，都用"相对于本省当年中位数"的偏离，剔除全国性制度变化或统计修订：
       F  财政自给率（收入/支出）变化，比本省中位数低 ≥ 8 个百分点
       R  财政收入增速，比本省中位数低 ≥ 25 个百分点
       L  贷款余额增速，比本省中位数低 ≥ 20 个百分点
       G  名义 GDP 增速，比本省中位数低 ≥ 10 个百分点，且不在统计修订省-年
  3. 持续性过滤：t 年触发后，t-1→t+1 两年的相对变化仍要低于阈值的一半，
     以剔除"一年掉下去、第二年弹回来"的录入错误或时点噪音。
  4. 方案 A（v1，stress_v1）= F 或 L，满足持续性，且当年及前一年无 error 级问题。
  5. 主标签（stress）= A 的修正版：两个分量改为按同年同规模档标准化的 z 值（见下文），
     消除 v1 对财政水平（自给率高的县更容易"掉 8 个百分点"）和县规模（小县贷款增速波动大）的依赖。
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

# 一年变化
P["d_ss"] = P.ss - lag("ss")
for v in ["rev", "loan", "gdp"]:
    P["g_" + v] = P[v] / lag(v) - 1
# 两年变化（t-1 → t+1），用于持续性；中位数按 t 年所在省-年取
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

# 绝对阈值版本（对照用）
P["abs_stress"] = ((P.d_ss <= -0.05) | (P.g_loan < 0)).astype("Int8").where(P.d_ss.notna() & P.g_loan.notna())
# 相对阈值、不加持续性
P["rel_stress"] = ((P.ev_F == 1) | (P.ev_L == 1)).astype("Int8").where(P.ev_F.notna() & P.ev_L.notna())
# 方案 A（v1）：F 或 L，按百分点 / 增速差
clean = (P.n_err == 0) & (lag("n_err").fillna(0) == 0)
P["stress_v1"] = (((P.ev_F_p == 1) | (P.ev_L_p == 1)) & clean).astype("Int8").where(P.ev_F_p.notna() & P.ev_L_p.notna())

# 主标签（A 修正版，v3）：去掉对财政水平、县规模的依赖，并排除"一次性冲高后回落"
#   比较基准 = 该县过去 3 年（t-3..t-1）水平的中位数，不受某一年异常冲高的影响。
#   F*：ln(自给率_t) - ln(基准自给率)；L*：ln(贷款_t) - ln(基准贷款)
#   两者都先减本省当年中位数，再除以"同年同规模档"的稳健标准差（MAD×1.4826）得到 z，阈值 z ≤ -2。
#   规模档按事件前一年的财政支出（F）/ 贷款余额（L）五分位划分。
#   持续性：t+1 年相对同一基准的 z ≤ -1（下一年仍低于正常水平）。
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
# 排除持续性跳变（水平断层）影响的窗口：t-3..t+1 年内，F 的分子分母（财政收入/支出）或 L（贷款）出现过跳变，该分量不判定
def in_window(col):
    x = P[col].fillna(0).astype(int)
    gg = x.groupby(P.code)
    return (x + gg.shift(1).fillna(0) + gg.shift(2).fillna(0) + gg.shift(3).fillna(0) + gg.shift(-1).fillna(0)) > 0
P["win_shift_F"] = in_window("shift_rev") | in_window("shift_exp")
P["win_shift_L"] = in_window("shift_loan")
E_shift = {"F_events_removed": int(((P.ev_Fs_p == 1) & P.win_shift_F).sum()), "L_events_removed": int(((P.ev_Lz_p == 1) & P.win_shift_L).sum())}
P.loc[P.win_shift_F, "ev_Fs_p"] = pd.NA
P.loc[P.win_shift_L, "ev_Lz_p"] = pd.NA
# 任一有效分量触发（且数据干净）为 1；否则两个分量都有效时为 0；其余无法判断（空）
hit = (P.ev_Fs_p == 1).fillna(False).astype(bool) | (P.ev_Lz_p == 1).fillna(False).astype(bool)
both = (P.ev_Fs_p.notna() & P.ev_Lz_p.notna()).astype(bool)
P["stress"] = pd.Series(np.select([hit & clean, both], [1.0, 0.0], np.nan), index=P.index).astype("Int8")
# 冲高后回落的检查：事件前一年本身是否异常冲高（相对上一年的 z ≥ 2）
P["_dl"] = np.log(pos(P.ss)) - np.log(pos(lag("ss")))
P["_rdl"] = rel("_dl")
P["_zdl"] = P._rdl / P.groupby(["year", "band_F"])._rdl.transform(mad)
P["spike_prev"] = g["_zdl"].shift(1) >= 2
# 备选方案：A 推荐 = stress（F 或 L）；B 加财政收入（F 或 L 或 R）；C 宽松阈值（F −6pp，L −15pp）
okB = P.ev_F_p.notna() & P.ev_L_p.notna()
P["stress_b"] = (((P.ev_F_p == 1) | (P.ev_L_p == 1) | (P.ev_R_p == 1)) & clean).astype("Int8").where(okB)
P["stress_c"] = ((((P.rel_d_ss <= -0.06) & (P.rel_d2_ss <= -0.03)) | ((P.rel_g_loan <= -0.15) & (P.rel_g2_loan <= -0.075))) & clean).astype("Int8").where(okB)
# 预测目标：下一年"新发生"的压力事件（今年已处于压力中的县-年不参与，与违约预测只看正常贷款同理）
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
    E[c + "_cv_years"] = round(float(r.std() / r.mean()), 3)  # 跨年波动系数：越小越不受全国冲击影响

# 噪音：触发后下一年是否反弹（相对变化反向超过阈值）
for k, (one, _) in comp.items():
    nxt = g[one].shift(-1)
    raw_hit = P["ev_" + k] == 1
    E[f"rebound_share_{k}_raw"] = round(float((nxt[raw_hit] >= -THR[k]).mean()), 3)
    p_hit = P["ev_" + k + "_p"] == 1
    E[f"rebound_share_{k}_persist"] = round(float((nxt[p_hit] >= -THR[k]).mean()), 3)
# 与数据问题的重叠
for c in ["rel_stress", "stress_v1", "stress"]:
    h = P[c] == 1
    E[c + "_with_err_share"] = round(float(((P.n_err > 0) | (lag("n_err") > 0))[h].mean()), 3)
    E[c + "_in_revision_share"] = round(float((P.rev_break == 1)[h].mean()), 3)
# 分量之间的重叠（Jaccard）
def jac(a, b):
    A, B = P[a] == 1, P[b] == 1
    return round(float((A & B).sum() / max((A | B).sum(), 1)), 3)
E["jaccard"] = {f"{a}-{b}": jac(f"ev_{a}_p", f"ev_{b}_p") for a, b in [("F", "R"), ("F", "L"), ("F", "G"), ("R", "L"), ("L", "G"), ("R", "G"), ("Fs", "Lz")]}
# 持续性：P(stress_{t+1}=1 | stress_t=1) vs 基准
nx = g["stress"].shift(-1)
E["p_next_given_stress"] = round(float(nx[P.stress == 1].mean()), 3)
E["p_next_given_nostress"] = round(float(nx[P.stress == 0].mean()), 3)
E["n_label_rows"] = int(P.stress.notna().sum())
E["n_pos"] = int((P.stress == 1).sum())
E["n_counties"] = int(P.code.nunique())

# ---------- 有效性检验 1：压力事件之后，县的经济是否真的变差 ----------
# 比较 t+1..t+3 的户籍人口、GDP、贷款的累计相对增速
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

# ---------- 有效性检验 2：煤炭关停县在 2016 年后压力事件是否更多 ----------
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
# 关停当年及之后两年的事件率（事件研究式）
P = P.join(P.code.map(first).rename("first_exit"))
P["rel_t"] = P.year - P.first_exit
es = P[P.exit & P.rel_t.between(-5, 5)].groupby("rel_t").stress.mean().round(4)
E["coal_event_time"] = es.to_dict()
base_rate = P[(P.coal_group == "无煤矿县") & P.year.between(2011, 2023)].groupby("year").stress.mean()
E["nocoal_rate_2011_2023"] = base_rate.round(4).to_dict()

E["level_shift_removed"] = E_shift
E["spike_prev_share"] = {"F_events": round(float(P.loc[(P.ev_Fs_p == 1) & P.year.isin(yrs), "spike_prev"].mean()), 3),
                         "all_rows": round(float(P.loc[P.year.isin(yrs) & P._zdl.notna(), "spike_prev"].mean()), 3)}
# ---------- 对财政水平与县规模的平衡性 ----------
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

# 下一年标签按当年自给率五分位（预测时的残余均值回归）
v = P[P.year.between(2008, 2015)].copy()
v["q"] = v.groupby("year").ss.transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
E["next_by_ss_quintile"] = {lab: v.groupby("q")[lab].mean().round(4).tolist() for lab in ["y_next", "y_next_v1"]}

# ---------- 按省 ----------
E["by_prov"] = P[P.year.isin(yrs)].groupby("prov").stress.mean().sort_values(ascending=False).round(4).to_dict()
# 建模可用窗口：特征在 t、标签在 t+1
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
