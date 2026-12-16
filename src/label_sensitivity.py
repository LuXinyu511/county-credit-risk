"""Label threshold sensitivity: positive rate, variation across years and separation of relative GDP growth over the next 3 years, for different thresholds and component combinations."""
import json
from common import *
from scipy import stats
P = pd.read_pickle("data/labels_full.pkl")
g = P.groupby("code")
clean = (P.n_err == 0) & (g.n_err.shift(1).fillna(0) == 0)
def make(thF, thL, thR=None, thG=None):
    hit = ((P.rel_d_ss <= thF) & (P.rel_d2_ss <= thF / 2)) | ((P.rel_g_loan <= thL) & (P.rel_g2_loan <= thL / 2))
    if thR is not None:
        hit |= (P.rel_g_rev <= thR) & (P.rel_g2_rev <= thR / 2)
    if thG is not None:
        hit |= (P.rel_g_gdp <= thG) & (P.rel_g2_gdp <= thG / 2) & (P.rev_break == 0)
    ok = P.rel_d2_ss.notna() & P.rel_g2_loan.notna()
    return (hit & clean).astype(float).where(ok)
rows = []
specs = [("宽松", -0.06, -0.15, None, None), ("推荐", -0.08, -0.20, None, None), ("严格", -0.10, -0.25, None, None),
         ("推荐 + 财政收入", -0.08, -0.20, -0.25, None), ("推荐 + GDP", -0.08, -0.20, None, -0.10)]
for name, f, l, r, gg in specs:
    s = make(f, l, r, gg)
    w = P.year.between(2003, 2023)
    by = s[w].groupby(P.year[w]).mean()
    a = P.rel_f3_gdp[(s == 1)].dropna(); b = P.rel_f3_gdp[(s == 0)].dropna()
    a = a.clip(a.quantile(.01), a.quantile(.99)); b = b.clip(b.quantile(.01), b.quantile(.99))
    rows.append(dict(方案=name, 自给率阈值=f, 贷款阈值=l, 财政收入阈值=r, GDP阈值=gg,
                     正例率=round(float(s[w].mean()), 4), 跨年波动系数=round(float(by.std() / by.mean()), 3),
                     未来3年GDP相对增速差=round(float(a.mean() - b.mean()), 4),
                     p值=float(stats.ttest_ind(a, b, equal_var=False).pvalue)))
# Main label (revised version of option A)
s = P.stress.astype(float)
w = P.year.between(2003, 2023)
by = s[w].groupby(P.year[w]).mean()
a = P.rel_f3_gdp[(s == 1)].dropna(); b = P.rel_f3_gdp[(s == 0)].dropna()
a = a.clip(a.quantile(.01), a.quantile(.99)); b = b.clip(b.quantile(.01), b.quantile(.99))
rows.insert(0, dict(方案="主标签（A 修正版）", 自给率阈值="对数变化 z ≤ −2", 贷款阈值="z ≤ −2", 财政收入阈值=None, GDP阈值=None,
                    正例率=round(float(s[w].mean()), 4), 跨年波动系数=round(float(by.std() / by.mean()), 3),
                    未来3年GDP相对增速差=round(float(a.mean() - b.mean()), 4), p值=float(stats.ttest_ind(a, b, equal_var=False).pvalue)))
for r in rows[1:]:
    r["方案"] = "v1 " + r["方案"]
T = pd.DataFrame(rows)
T.to_csv("out/label_sensitivity.csv", index=False, encoding="utf-8-sig")
print(T.to_string())
