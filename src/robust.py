"""Robustness checks: alternative labels, feature-group ablations, coal-county subsample. Uses the parameters model.py chose on validation; evaluated on the test set.
Writes out/robust.csv
"""
import json, warnings
warnings.filterwarnings("ignore")
from common import *
from model_lib import hgb, metrics

F = pd.read_csv("out/features.csv")
S = pd.read_csv("out/feature_screen.csv")
R = json.load(open("out/model_results.json"))
P_BEST = R["best_hgb"]
KEEP = S.loc[S.keep, "feature"].tolist()
ALL = S.feature.tolist()
CAT = S.set_index("feature").category
trva, te = F[F.split.isin(["train", "valid"])], F[F.split == "test"]

def run(feats, y="y_next", sub=None, seeds=3):
    d_tr = trva[trva[y].notna()]
    d_te = te[te[y].notna()]
    p = np.mean([hgb(P_BEST, sd).fit(d_tr[feats], d_tr[y]).predict_proba(d_te[feats])[:, 1] for sd in range(seeds)], axis=0)
    mask = np.ones(len(d_te), bool) if sub is None else sub(d_te).values
    return metrics(d_te[y].values[mask], p[mask])

rows = []
def rec(group, name, m):
    rows.append(dict(检验=group, 设定=name, AUC=m["auc"], PR_AUC=m["pr_auc"], 基准正例率=m["base_rate"],
                     前10pct捕获率=m["recall_top10"], 提升倍数=m["lift_top10"], 样本=m["n"]))
    print(group, name, m["auc"], m["pr_auc"], m["recall_top10"])

rec("基准", f"主标签 · {len(KEEP)} 个筛选后特征", run(KEEP))
rec("基准", "主标签 · 全部 60 个特征（不筛选）", run(ALL))
rec("替代目标", "预测是否处于压力（含延续，不只看新发生）", run(KEEP, "y_next_any"))
rec("替代标签", "v1（固定阈值）", run(KEEP, "y_next_v1"))
rec("替代标签", "方案 B（加财政收入）", run(KEEP, "y_next_b"))
for cat in ["煤炭", "历史", "省级", "数据质量", "人口", "经济", "信贷", "财政"]:
    rec("去掉一类特征", f"去掉{cat}", run([f for f in KEEP if CAT[f] != cat]))
rec("只用一类", "只用财政 + 信贷", run([f for f in KEEP if CAT[f] in ("财政", "信贷")]))
coal = lambda d: d.coal_int.fillna(0) > 0
rec("煤炭县子样本", "全部特征", run(KEEP, sub=coal))
rec("煤炭县子样本", "去掉煤炭特征", run([f for f in KEEP if CAT[f] != "煤炭"], sub=coal))
pd.DataFrame(rows).to_csv("out/robust.csv", index=False, encoding="utf-8-sig")
