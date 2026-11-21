#!/usr/bin/env bash
# 从原始数据一键复现全部结果（在仓库根目录运行：bash run_all.sh）
# 第一次运行约 15–20 分钟；之后可加 --skip-load 跳过读取 Excel。
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out models reports/figures reports/results

if [[ "${1:-}" != "--skip-load" ]]; then
  echo "== 0. 读取原始 Excel";            python3 src/load.py
fi
echo "== 1. 数据质量诊断";                 python3 src/diag_county.py > out/log_diag_county.txt
                                          python3 src/diag_fyp.py > out/log_diag_fyp.txt
echo "== 2. 带标记的县级面板";             python3 src/build_panel.py
echo "== 3. 风险标签";                     python3 src/labels.py > out/log_labels.txt
                                          python3 src/label_sensitivity.py > out/log_label_sensitivity.txt
                                          python3 src/label_figs.py
echo "== 4. 特征工程与筛选";               python3 src/features.py
                                          python3 src/feature_screen.py > out/log_feature_screen.txt
echo "== 5. 建模与评估（约 2 分钟）";      python3 src/model.py > out/log_model.txt
echo "== 6. 稳健性检验（约 3 分钟）";      python3 src/robust.py > out/log_robust.txt
echo "== 7. 模型解释与 2024 年打分";       python3 src/explain.py > out/log_explain.txt
                                          python3 src/model_figs.py
echo "== 7b. 外部检验（35 号文重点省份）"; python3 src/external_check.py > out/log_external_check.txt

echo "== 8. 复制可公开的图和汇总结果到 reports/"
cp out/fig*.png reports/figures/
for f in summary_county.json summary_fyp.json coverage_var_year.csv label_eval.json label_sensitivity.csv \
         feature_dict.csv feature_screen.csv model_results.json model_valid_grid.csv robust.csv \
         importance_group.csv importance_feature.csv risk_2024_by_prov.csv external_check.json; do
  cp "out/$f" reports/results/
done
# 风险名单只公开模型输出（不含县域库原始数值）
python3 - <<'PY'
import pandas as pd
r = pd.read_csv("out/risk_2024.csv")
r[["rank", "prov", "city", "county", "code", "p_2024", "类型"]].to_csv("reports/results/risk_2024_scores.csv", index=False, encoding="utf-8-sig")
PY
echo "完成。结果在 out/（全部）和 reports/（可公开部分）。LightGBM + SHAP 复核：python3 src/model_lgbm.py"
