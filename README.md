# County Credit Risk Early-Warning Model: Coal-Capacity Cuts as a Shock

English | [中文](README.zh-CN.md)

This project uses 2008–2023 fiscal, financial and economic data for 1,851 Chinese counties (counties and county-level cities) to predict which ones will **newly enter fiscal or credit stress next year**. It also tests whether coal-capacity cuts add predictive information.

| Test set (2018–2022, 8,014 county-years) | AUC | PR-AUC | Captured in top 10% | Lift |
| --- | --- | --- | --- | --- |
| Logit (baseline) | 0.708 | 0.143 | 28.8% | 2.9× |
| GBDT (sklearn HistGradientBoosting) | **0.766** | **0.168** | **34.6%** | **3.5×** |
| LightGBM 4.7 (cross-check) | 0.772 | 0.174 | 36.4% | 3.6× |

The random benchmark for PR-AUC is the test-set positive rate, 0.055. The 95% confidence interval for the PR-AUC gain of GBDT over logit is [0.001, 0.049] (bootstrap clustered by county).

![Share of events captured, ranked by predicted risk](reports/figures/fig11_capture.png)

## Highlights

- **A purpose-built label.** County governments have no default records, so a "stress event" is defined as follows: fiscal self-sufficiency or the loan balance falls below the county's own normal level of the past three years, the fall exceeds the usual variation among similar-size counties in the same province (robust z ≤ −2), and it has not recovered a year later. Over the next three years, GDP in flagged counties grew 4.3 percentage points less relative to the provincial median than in other counties (p ≈ 10⁻²³).
- **Predicts new stress, not continuing stress.** Counties already under stress are excluded, so the model cannot score well simply by assuming last year's problems continue.
- **Designed to limit leakage.** Splits are by time. The label uses data from year t+1, so history features only use labels up to year t−1, and size bands use the previous year's size. Two known gaps are listed under [Limitations](#limitations).
- **Documented data cleaning.** Automatic checks cover single-year spikes, tenfold unit errors, statistical breaks (such as the 2019 economic-census revision) and 554 persistent level shifts. Loan data for Fujin were corrected against official bulletins, and Hebei's 2016 closure notice confirmed that two columns in the thesis closure table were swapped.
- **External check.** A model trained on feature years 2008–2017 and scored on 2022 data placed 9 provinces in its top 12 that were later named priority debt-resolution provinces in Document No. 35 of 2023 (4.7 expected by chance, p = 0.001). Across the five test years the count was 7–9, and 2022 was the highest. This is a coarse, province-level check, but the model never saw the list.
- **Interpretable.** The project uses grouped permutation importance, partial dependence and SHAP. Fiscal and credit features carry about 78% of predictive power, and the strongest signal is loan growth below the provincial median.

![SHAP feature contributions](reports/figures/fig15_shap_summary.png)

## What about coal-capacity cuts?

Once fiscal and credit variables are included, the coal features (capacity intensity, coal-price change and their interaction) add almost no predictive power: AUC does not fall when they are removed. The descriptive pattern is different. The stress rate in closure counties was 5.1% in 2008–2013, below the 7.4% in counties without mines, then 10.3% in 2014–2023, above their 8.3%. One reading is that the effect of the cuts shows up in fiscal and credit indicators, which the model already sees. **Predictive importance is not a causal effect.**

## 2024 risk list

The model was retrained on all labelled data and applied to 2023 features. The top three counties are Fujin (Heilongjiang), Alxa Left Banner (Inner Mongolia) and Yongqing (Hebei). By province, predicted risk is highest in Heilongjiang, Jilin, Inner Mongolia, Guangxi, Tibet and Hainan, and lowest in Zhejiang and Jiangsu. The full ranking is in [`reports/results/risk_2024_scores.csv`](reports/results/risk_2024_scores.csv) (place names in Chinese).

![Predicted 2024 risk by province](reports/figures/fig14_risk_prov.png)

## Documentation

| Document | Contents |
| --- | --- |
| [Data quality](docs/data_quality.md) | Problems found, manual verification and treatment |
| [Label design](docs/label_design.md) | Label definition, three rounds of revision, validity tests |
| [Features](docs/features.md) | 61 features, leakage rules, screening |
| [Modeling and evaluation](docs/modeling.md) | Models, metrics, robustness, interpretation, LightGBM cross-check |

## Pipeline

```mermaid
flowchart LR
    A[Raw Excel files] --> B[Quality checks<br/>+ manual corrections]
    B --> C[Stress label]
    C --> D[Features<br/>61 → 54]
    D --> E[Logit vs GBDT<br/>time-based split]
    E --> F[Robustness]
    E --> G[Interpretation<br/>+ 2024 scores]
```

## Reproducing the results

```bash
pip install -r requirements.txt
# Put the raw data in data/raw/ (file names are listed in data/raw/README.md)
bash run_all.sh                # about 15–20 minutes; results go to out/ and reports/
python3 src/model_lgbm.py      # optional: LightGBM + SHAP cross-check (macOS: brew install libomp first)
```

Repository layout:

```
src/            all code, run in the order given in run_all.sh
data/           coal price index and manual corrections; raw/ holds raw data (not in the repository)
reports/        figures and summary results that can be shared
docs/           documentation (Chinese versions in docs/zh/)
run_all.sh      one-command reproduction
```

The published figures have English labels. The plotting code still writes Chinese labels, so rerunning the pipeline will overwrite them with Chinese versions.

## Data

- **China county database v202603** (马克数据网): compiled by a third party. **This repository does not include the raw data or the cleaned full panel**; obtain the database separately.
- **Coal-mine closure records, baseline capacity table, environmental and economic panels:** from my team's undergraduate thesis, which used a staggered DID design to estimate the effects of capacity cuts. These are not published here.
- **Producer price index for coal mining and washing:** National Bureau of Statistics, *China Statistical Yearbook*; see [`data/coal_ppi.csv`](data/coal_ppi.csv).
- `reports/` contains only summary statistics and model output, not raw values.

## Limitations

- The label is a proxy for credit stress, not actual default. Data on local-government financing vehicle (LGFV) bonds and land sales are missing.
- Model probabilities rank counties relative to similar counties in the same province. They are not absolute default probabilities.
- **Coal dependence contains look-ahead information.** It uses total closures over 2016–2020 and 2012 GDP, but is also applied to earlier feature years. Without any coal features, test AUC is 0.769, against 0.763 with them in the same setup.
- **There is no gap between the training and test periods.** The label's persistence test needs data from the following year, so labels at the end of the training set (feature year 2017) use 2019 data and overlap the test period. The effect has not been measured; that requires a rerun with a gap.

## Tools

Python · pandas · scikit-learn · LightGBM · SHAP · matplotlib
