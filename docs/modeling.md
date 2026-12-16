# Modeling and Evaluation

[Data quality](data_quality.md) · [Label design](label_design.md) · [Features](features.md) · [Modeling and evaluation](modeling.md) · [中文](zh/modeling.md)

> [!NOTE]
> **Summary**
> On the test set (2018–2022 data predicting 2019–2023), gradient-boosted trees reach an AUC of **0.766** (95% CI 0.743–0.787). Looking only at the riskiest 10% of county-years captures **35%** of new stress events, 3.5 times what random selection would.
> - **Better than logit:** logit has an AUC of 0.708 and captures 29% in the top 10%. The confidence interval for the difference in PR-AUC is [0.001, 0.049], which excludes 0, so non-linearity and interactions do help.
> - **Predictive power comes from public finance and credit:** these two groups carry about 78% of it. The strongest single signal is loan growth well below the province.
> - **Coal features add nothing extra:** the effect of coal prices on coal counties already shows up in their fiscal and credit indicators.
> - **2024 risk list:** predicted risk is highest in Fujin (Heilongjiang), Alxa Left Banner (Inner Mongolia) and Yongqing (Hebei). By province it is highest in Heilongjiang, Jilin, Inner Mongolia, Guangxi, Tibet and Hainan.
> - **External check:** scored on 2022 data, 9 of the 12 highest-risk provinces were later named priority debt-resolution provinces in Document No. 35 (4.7 expected by chance); see Section 7.
> - **LightGBM + SHAP cross-check:** LightGBM reaches a test AUC of 0.772 and captures 36% in the top 10%, not significantly different from the scikit-learn model. The two 2024 top-30 lists share 27 counties, and SHAP gives the same main drivers; see Section 6.
>
> These results come from a full rerun after correcting Fujin's data and excluding persistent level shifts. Compared with the previous version, test AUC moved from 0.765 to 0.766, and 24 of the 2024 top 30 are the same.

## 1. Models and procedure

| Model | Description |
| --- | --- |
| Naive baselines | (1) number of stress events in the past 5 years; (2) a single strong variable, fiscal self-sufficiency relative to the province |
| Logit | 1% / 99% winsorizing → median imputation + missing indicators → standardization → L2 penalty (C = 0.3 chosen on validation) |
| Gradient-boosted trees | scikit-learn `HistGradientBoostingClassifier`, the same family of algorithm as LightGBM, with native handling of missing values. Chosen from 48 parameter sets on validation: learning rate 0.08, 31 leaves per tree, at least 50 samples per leaf, L2 penalty 3.0, a random 50% of features per split; average of 5 random seeds |

1. Fit on the training set (feature years 2008–2015) and choose parameters on the validation set (2016–2017) by PR-AUC.
2. Refit on training + validation with the chosen parameters and **evaluate once on the test set (2018–2022)**.
3. Confidence intervals come from a bootstrap that resamples whole counties (300 draws), preserving correlation across years within a county.

> [!NOTE]
> **Two implementations**
> The main analysis uses scikit-learn. LightGBM 4.7 + SHAP repeats it with the same data and procedure (`src/model_lgbm.py`); see Section 6.

## 2. Test-set performance

| Model | AUC | PR-AUC | Captured in top 10% | Lift | Brier score |
| --- | --- | --- | --- | --- | --- |
| **Gradient-boosted trees** | **0.766** | **0.168** | **34.5%** | **3.46** | 0.0488 |
| Logit | 0.708 | 0.143 | 28.8% | 2.88 | 0.0496 |
| Baseline: self-sufficiency relative to province | 0.592 | 0.078 | 15.3% | 1.53 | — |
| Baseline: stress events in past 5 years | 0.562 | 0.063 | 9.4% | 0.94 | — |

The test set has 8,014 county-years with 437 new stress events, a positive rate of 5.5%, so the random level for PR-AUC is about 0.055. Always predicting the average probability gives a Brier score of 0.0516.

![fig11_capture.png](../reports/figures/fig11_capture.png)

**By year:** AUC is above logit in every year, and no year shows a clear failure.

| Label year | Positive rate | AUC (GBDT) | AUC (logit) | Top-10% capture (GBDT) | Top-10% capture (logit) |
| --- | --- | --- | --- | --- | --- |
| 2019 | 5.3% | 0.821 | 0.748 | 40% | 26% |
| 2020 | 6.8% | 0.747 | 0.697 | 36% | 25% |
| 2021 | 5.4% | 0.773 | 0.708 | 39% | 30% |
| 2022 | 4.5% | 0.754 | 0.688 | 30% | 32% |
| 2023 | 5.2% | 0.730 | 0.712 | 30% | 30% |

**Calibration:** the model is broadly calibrated. For the 10% of county-years with the highest predicted probability, the average prediction is 15.9% and the actual rate 18.8%. The slight underestimate arises because the positive rate is higher in the test period (5.5%) than in training (5.0%). To use the probabilities directly as event rates, recalibrate on recent data.

## 3. Robustness checks

| Setup | AUC | PR-AUC | Positive rate | Captured in top 10% |
| --- | --- | --- | --- | --- |
| Main label · 54 screened features | 0.763 | 0.165 | 5.5% | 34% |
| Main label · all 60 features (no screening) | 0.766 | 0.169 | 5.5% | 37% |
| Predict being under stress (including continuing stress) | 0.827 | 0.380 | 8.6% | 46% |
| v1 (fixed thresholds) | 0.814 | 0.332 | 5.4% | 49% |
| Option B (adds fiscal revenue) | 0.743 | 0.287 | 8.6% | 33% |
| Fiscal + credit only | 0.754 | 0.169 | 5.5% | 34% |
| Without credit | 0.693 | 0.134 | 5.5% | 28% |
| Without fiscal | 0.692 | 0.123 | 5.5% | 26% |
| Without coal | 0.769 | 0.171 | 5.5% | 36% |
| Coal counties only · all features | 0.747 | 0.179 | 5.9% | 33% |
| Coal counties only · without coal features | 0.753 | 0.194 | 5.9% | 35% |

(Each setup uses 3 random seeds, so the first row differs slightly from the 5-seed results in Section 2.)

- **"Easier to predict" does not mean "better".** Predicting whether a county is under stress, including continuing stress, gives an AUC of 0.83, but the extra comes from guessing cases that are already under stress. The biased v1 label also gives 0.81, because the model can guess from the level of self-sufficiency alone. Label and target design matter far more here than tuning.
- **A simple model is enough.** Using only fiscal and credit features gives an AUC of 0.754, close to using all features. Removing either group lowers AUC to about 0.69.
- **Coal features add nothing extra**, even among coal counties alone. This agrees with [Label design](label_design.md): coal counties do show more stress, but it appears through fiscal and credit indicators that the model already sees.

## 4. What the model looks at

**By feature group:** all features in a group are permuted together, and the drop in test PR-AUC is measured.

![fig12_importance.png](../reports/figures/fig12_importance.png)

**Single features:** in order of importance, loan growth relative to the province (`rel_g_loan`), change in self-sufficiency relative to the province (`rel_d_ss`), level of self-sufficiency relative to the province (`rel_ss`), self-sufficiency relative to its own 3-year base (`z_ss`), large industrial firms per 10,000 people (`firms_pc`) and loans relative to their own 3-year base (`z_loan`).

**Partial dependence:** how the predicted probability changes when one feature varies and the others are held fixed.

![fig13_pdp.png](../reports/figures/fig13_pdp.png)

- **Loan growth is the clearest signal.** When loan growth is at or above the provincial median, the probability of new stress next year is about 3.4%. It is about 5% when growth is 10 points lower and about 9.6% when it is 25 points lower.
- **Change in self-sufficiency:** when it is more than 3 points worse than the provincial median, the probability rises from about 4.1% to about 6.2%.
- **Large industrial firms:** the probability is 5–6.5% in counties with fewer than 1 per 10,000 people and falls to about 3.2% with 4 or more. More firms mean a broader and more stable tax base.
- **Self-sufficiency and loans relative to their own base:** risk starts to rise below −1 standard deviation and reaches about 6.3% at −2.
- **Higher self-sufficiency relative to the province means slightly higher risk** (about 2.9% to 5.7%). This is mild residual mean reversion.

> [!TIP]
> **Interpretation**
> **Credit contracts before fiscal conditions worsen.** The model relies most on current-year loan growth well below the province. This fits a common intuition in credit analysis: banks often react to regional risk before it shows up in fiscal data.

## 5. 2024 risk list

The model was retrained on all labelled data from 2008–2022 and applied to 2023 features of 1,851 counties to predict the probability of new stress in 2024. The national average prediction is 4.2%, and 51 counties exceed 20%.

In the table, "deteriorated" means the fiscal or credit component had already triggered in 2023 (z ≤ −2), so the model is predicting whether the deterioration will persist and become a stress event. Counties marked "not yet" are pure early warnings and are the most informative. In the top 30, 53% had deteriorated and 47% had not.

| Rank | Province | Prefecture | County | Predicted probability, 2024 | Status in 2023 | Main upward drivers (Shapley contribution) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Heilongjiang | Jiamusi | Fujin | 57% | Deteriorated | Loan growth below province (+14pp); high loan-to-deposit ratio (+11pp) |
| 2 | Inner Mongolia | Alxa League | Alxa Left Banner | 44% | Deteriorated | Loan growth below province (+11pp); self-sufficiency below own base (+6pp) |
| 3 | Hebei | Langfang | Yongqing | 44% | Not yet | Loan growth below province (+10pp); loans below own base (+7pp) |
| 4 | Hebei | Langfang | Sanhe | 40% | Deteriorated | Loan growth below province (+15pp); low loan growth (+6pp) |
| 5 | Henan | Luoyang | Yichuan | 39% | Deteriorated | Loan growth below province (+11pp); high loan-to-deposit ratio (+6pp) |
| 6 | Heilongjiang | Hegang | Luobei | 39% | Deteriorated | Loan growth below province (+12pp); high loans / GDP (+5pp) |
| 7 | Xinjiang | Ili | Yining City | 35% | Not yet | Loan growth below province (+14pp); loans below own base (+5pp) |
| 8 | Hebei | Langfang | Xianghe | 33% | Deteriorated | Loan growth below province (+10pp); low loan growth (+4pp) |
| 9 | Sichuan | Liangshan | Xichang | 33% | Deteriorated | Loan growth below province (+12pp); high loans / GDP (+4pp) |
| 10 | Jiangxi | Ganzhou | Chongyi | 31% | Deteriorated | Loan growth below province (+11pp); low loan growth (+4pp) |
| 11 | Inner Mongolia | Ordos | Uxin Banner | 31% | Not yet | Loan growth below province (+10pp); self-sufficiency above province (+4pp) |
| 12 | Shaanxi | Xianyang | Changwu | 30% | Not yet | Low fiscal revenue growth (+6pp); change in self-sufficiency weaker than province (+6pp) |
| 13 | Hebei | Langfang | Gu'an | 30% | Deteriorated | Loan growth below province (+6pp); high loans / GDP (+3pp) |
| 14 | Shanxi | Lüliang | Jiaokou | 30% | Deteriorated | Loan growth below province (+7pp); low loan growth (+2pp) |
| 15 | Sichuan | Leshan | Ebian | 30% | Deteriorated | Loan growth below province (+10pp); high loans / GDP (+3pp) |
| 16 | Hunan | Xiangxi | Huayuan | 30% | Not yet | Loan growth below province (+8pp); loans below own base (+4pp) |
| 17 | Guangxi | Guilin | Xing'an | 29% | Deteriorated | Loan growth below province (+9pp); high loans / GDP (+3pp) |
| 18 | Shaanxi | Yulin | Dingbian | 29% | Deteriorated | Loan growth below province (+9pp); low loan growth (+3pp) |
| 19 | Tibet | Chamdo | Jomda | 28% | Not yet | High loan-to-deposit ratio (+8pp); loan growth below province (+8pp) |
| 20 | Hebei | Baoding | Zhuozhou | 28% | Deteriorated | Change in self-sufficiency weaker than province (+7pp); loan growth below province (+6pp) |

The full list of 1,851 counties is in `out/risk_2024.csv`, and all Shapley values for the top 30 are in `risk_2024_top30_drivers.csv`. Loan growth below the province is the leading driver for 23 of the top 30.

**Points to note:**
- **Counties around Beijing cluster near the top.** Yongqing, Sanhe, Xianghe and Gu'an in Langfang and Zhuozhou in Baoding are all in the top 20, mainly because their loan growth is well below that of other Hebei counties. These places depend heavily on real estate, which fits the sector's adjustment in recent years.
- **For most high-risk counties the leading driver is credit contraction, followed by high leverage** (high loans / GDP or loan-to-deposit ratio).
- **Fujin (rank 1) has been checked.** Its loan-to-deposit ratio of about 3.0 and loans / GDP of 3.7 are real, and its 2022–2024 values match the [official bulletins](https://fujin.gov.cn/f/view-33738-3513c6bd3d954ac0b6cc45555064d76d.html). Loans to enterprises and public bodies jumped 1,568.8% in 2021 and then fell year by year. The wrong 2020–2021 values in the county database have been corrected from the bulletins (see [Data quality](data_quality.md)). After the correction Fujin still ranks first but is classed as "deteriorated": by 2023 its loans were already below the normal level of its own 3-year base. Its signal reflects the unwinding of very large loans, not only banks cutting local credit.

![fig14_risk_prov.png](../reports/figures/fig14_risk_prov.png)

> [!WARNING]
> **How to use this list**
> This is model output based on public statistics and a proxy label. **It is not a credit rating** and does not mean these counties will run into trouble. It is better suited to deciding where to look first, together with finer information such as LGFV bonds and land sales.

## 6. LightGBM + SHAP cross-check

LightGBM 4.7 repeats the exercise with exactly the same data, splits and procedure. Parameters were chosen from 72 sets on validation (learning rate 0.05, 15 leaves per tree, at least 50 samples per leaf, a random 80% of features per tree, 148 trees, scaled up for the training + validation sample), followed by a single evaluation on the test set.

| Model | AUC | PR-AUC | Captured in top 10% | Brier score |
| --- | --- | --- | --- | --- |
| **LightGBM** | **0.772** | **0.174** | **36.4%** | 0.0484 |
| scikit-learn gradient-boosted trees | 0.766 | 0.168 | 34.6% | 0.0488 |
| Logit | 0.708 | 0.143 | 28.8% | 0.0497 |

- **No significant difference between implementations:** the 95% confidence interval for the PR-AUC difference between LightGBM and scikit-learn is [−0.003, 0.018], which includes 0.
- **Rankings agree closely:** the rank correlation of test-set predictions is 0.95, and that of the 2024 risk lists is 0.96, with **27 of the top 30 in common**.
- Conclusion: performance comes from the data and the label, not from the choice of tool.

**SHAP overview:** each point is a county-year in the test set. The horizontal axis shows whether the feature pushes risk up (right) or down (left). Color shows the feature value (red high, blue low, gray missing).

![fig15_shap_summary.png](../reports/figures/fig15_shap_summary.png)

By mean |SHAP|, the top five are loan growth relative to the province, fiscal revenue growth, change in self-sufficiency relative to the province, density of large firms and volatility of fiscal revenue. This is broadly consistent with the permutation importance of the scikit-learn model.

- **Loan growth relative to the province (`rel_g_loan`) still ranks first.** Low growth (blue points) raises risk by up to about 1.8 log-odds.
- **Low fiscal revenue growth (`g_rev`) and weak change in self-sufficiency (`rel_d_ss`) mean higher risk.**
- **Counties with many large firms (`firms_pc`) have clearly lower risk.**
- **Volatile fiscal revenue (`vol_g_rev`), high loans / GDP and a high loan-to-deposit ratio (`ldr`) mean higher risk; high deposits / GDP means lower risk.**
- **Traces of mean reversion:** counties with self-sufficiency above the province (`rel_ss`) or a large rise over the past 3 years (`d3_ss`) have slightly higher risk. When provincial revenue growth (`prov_g_rev`) is very high, the risk of a single county falling behind is also higher.

**Breakdown for one county: Fujin (rank 1 for 2024)**

![fig16_shap_top_county.png](../reports/figures/fig16_shap_top_county.png)

The figure uses the corrected data and so shows Fujin's real signal:
- The main upward drivers are loan growth 18 points below the province (+1.29), a loan-to-deposit ratio of 3.0 (+0.67), loans / GDP of 3.7 (+0.41) and loans well below the county's own 3-year base (z = −4.2, +0.34).
- The push from "missing history" in the previous version is gone, because the 2021 data have been filled in from the bulletin.
- The total is 1.25 log-odds, or about 78% for this single model. Averaged over 5 seeds, LightGBM's 2024 probability is 68%.

The LightGBM top 30 for 2024 and each county's SHAP values are in `out/shap_2024_top30.csv`. Low loan growth is the leading driver for 26 of the top 30.

## 7. External check: priority debt-resolution provinces in Document No. 35

Because the label is self-defined, everything above tests the model on the project's own data. For an independent reference, the model's provincial risk ranking is compared with the 12 priority debt-resolution provinces named in the State Council General Office's Document No. 35 of September 2023: Tianjin, Inner Mongolia, Liaoning, Jilin, Heilongjiang, Guangxi, Chongqing, Guizhou, Yunnan, Gansu, Qinghai and Ningxia. The list is based on how the debt of financing vehicles compares with local fiscal capacity. The model uses no LGFV debt data at all.

The check uses test-set predictions. The model was first trained on feature years 2008–2015 and tuned on 2016–2017, then refitted on 2008–2017; training did not use this list, which was published only in 2023. Each year, 28 provinces are ranked by the mean predicted probability of their counties (Tianjin has only urban districts and is not in the sample), and the number of listed provinces in the top 12 is counted.

![fig17_key_provinces.png](../reports/figures/fig17_key_provinces.png)

| Scoring year | Listed provinces in top 12 / listed provinces in sample | Expected by chance | Permutation p | Mann-Whitney p |
| --- | --- | --- | --- | --- |
| 2018 | 8 / 11 | 4.7 | 0.014 | 0.005 |
| 2019 | 8 / 11 | 4.7 | 0.015 | 0.004 |
| 2020 | 7 / 11 | 4.7 | 0.085 | 0.024 |
| 2021 | 8 / 11 | 4.7 | 0.014 | 0.001 |
| 2022 | 9 / 11 | 4.7 | 0.001 | 0.0005 |

The permutation test is significant in four of the five years: the model already ranked these provinces near the top one to five years before the list appeared. In the 2024 scores (retrained on all data), 6 of the top 12 are on the list, including the top four: Heilongjiang, Jilin, Inner Mongolia and Guangxi. Tibet, Hainan and Xinjiang rank high but are not on the list.

> [!WARNING]
> **This is only a coarse, province-level check**
> There are only 28 provinces. The list measures debt pressure on financing vehicles, which is related to county-level fiscal and credit deterioration but is not the same thing. The check shows that the model's ranking points in the same direction as the official risk assessment. It does not show that the model can identify risk county by county.

## 8. Limitations
- **The label is a proxy.** It measures fiscal and credit deterioration relative to similar counties in the same province, not actual default. External validation with real credit events, such as widening LGFV bond spreads or defaults on non-standard debt, would test the list more directly.
- **Coal dependence contains look-ahead information.** It uses total closures over 2016–2020 and 2012 GDP, but is also applied to earlier feature years. AUC does not fall when all coal features are removed (see Section 3).
- **There is no gap between the training and test periods.** Labels for feature year 2017 need 2019 data for the persistence test and so overlap the test period. The effect has not been measured; that requires a rerun with a gap.
- **The 2024 list has not been validated.** A true out-of-sample test needs 2025 data.

## Files
- Code: `src/model_lib.py` (shared functions), `src/model.py` (training and evaluation), `src/robust.py` (robustness checks), `src/explain.py` (interpretation and scoring), `src/model_figs.py` (figures), `src/model_lgbm.py` (LightGBM + SHAP cross-check), `src/external_check.py` (external check)
- Results: `out/model_results.json`, `model_valid_grid.csv`, `test_predictions.csv`, `robust.csv`, `importance_group.csv`, `importance_feature.csv`, `pdp.json`, `risk_2024.csv`, `risk_2024_top30_drivers.csv`, `risk_2024_by_prov.csv`, `lgbm_results.json`, `lgbm_valid_grid.csv`, `lgbm_test_predictions.csv`, `shap_2024_top30.csv`, `external_check.json`
- Models: `models/models_trainvalid.pkl` (training + validation), `models/model_all.pkl` (all data, used for scoring)
