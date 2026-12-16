#!/usr/bin/env bash
# Reproduce all results from the raw data (run from the repository root: bash run_all.sh)
# The first run takes about 15–20 minutes; later runs can add --skip-load to skip reading the Excel files.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out models reports/figures reports/results

if [[ "${1:-}" != "--skip-load" ]]; then
  echo "== 0. Read raw Excel files";            python3 src/load.py
fi
echo "== 1. Data quality diagnostics";                 python3 src/diag_county.py > out/log_diag_county.txt
                                          python3 src/diag_fyp.py > out/log_diag_fyp.txt
echo "== 2. Flagged county panel";             python3 src/build_panel.py
echo "== 3. Stress label";                     python3 src/labels.py > out/log_labels.txt
                                          python3 src/label_sensitivity.py > out/log_label_sensitivity.txt
                                          python3 src/label_figs.py
echo "== 4. Feature engineering and screening";               python3 src/features.py
                                          python3 src/feature_screen.py > out/log_feature_screen.txt
echo "== 5. Modeling and evaluation (about 2 min)";      python3 src/model.py > out/log_model.txt
echo "== 6. Robustness checks (about 3 min)";      python3 src/robust.py > out/log_robust.txt
echo "== 7. Interpretation and 2024 scores";       python3 src/explain.py > out/log_explain.txt
                                          python3 src/model_figs.py
echo "== 7b. External check (Document No. 35 provinces)"; python3 src/external_check.py > out/log_external_check.txt

echo "== 8. Copy shareable figures and summary results to reports/"
cp out/fig*.png reports/figures/
for f in summary_county.json summary_fyp.json coverage_var_year.csv label_eval.json label_sensitivity.csv \
         feature_dict.csv feature_screen.csv model_results.json model_valid_grid.csv robust.csv \
         importance_group.csv importance_feature.csv risk_2024_by_prov.csv external_check.json; do
  cp "out/$f" reports/results/
done
# The published risk list contains model output only (no raw values from the county database)
python3 - <<'PY'
import pandas as pd
r = pd.read_csv("out/risk_2024.csv")
r[["rank", "prov", "city", "county", "code", "p_2024", "类型"]].to_csv("reports/results/risk_2024_scores.csv", index=False, encoding="utf-8-sig")
PY
echo "Done. Results are in out/ (all) and reports/ (shareable). LightGBM + SHAP cross-check: python3 src/model_lgbm.py"
