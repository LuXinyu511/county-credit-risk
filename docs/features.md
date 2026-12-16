# Features

[Data quality](data_quality.md) · [Label design](label_design.md) · [Features](features.md) · [Modeling and evaluation](modeling.md) · [中文](zh/features.md)

> [!NOTE]
> **Summary**
> The project builds 61 features in 8 groups and keeps 54 after screening. Coal-dependence features contain look-ahead information; see Section 1. The target is **new** stress in the following year (see [Label design](label_design.md)). The best single features are current-year loan growth (lower means higher risk), fiscal revenue growth and the change in fiscal self-sufficiency, with training-period AUCs of 0.60–0.65 when read as "lower value, higher risk".
>
> No single feature is strong on its own. The model works by combining many weak signals; results are in [Modeling and evaluation](modeling.md).

## 1. Principle: no information from the future

- Apart from the coal features described below, features for year t use data up to year t only. The target is a stress event in year t+1.
- **Known exception:** coal dependence `coal_int` uses total closures over 2016–2020 and 2012 GDP. This also affects `coal_shock` and `coal_shock_lag`, which are derived from it, `closed_share`, whose denominator includes total closures, and `coal_county`, which is identified partly from closure records. AUC does not fall when all coal features are removed; see Section 3 of [Modeling and evaluation](modeling.md).
- **An easy mistake to make:** the stress label for year t itself needs data from year t+1 (the persistence test). Stress-history features can therefore only use labels up to year t−1. For year t, only the raw triggers without the persistence test are allowed (`evF_t`, `evL_t`).
- All "relative to province" features use the provincial median of the same year, which is knowable at the end of year t.
- Check: any feature with a training-period AUC above 0.8 or below 0.2 is reviewed by hand. None triggered the rule.

## 2. Feature list

| Group | Count | Main features |
| --- | --- | --- |
| Fiscal | 12 | Fiscal self-sufficiency, its 1-year and 3-year changes and its level relative to the province; revenue, expenditure and fiscal gap as shares of GDP; volatility of revenue growth; `z_ss`, the continuous version of the label's fiscal component (relative to the county's own 3-year base) |
| Credit | 10 | Loans / GDP, deposits / GDP, loan-to-deposit ratio; loan and deposit growth, including relative to the province; `z_loan`, the continuous version of the label's credit component (relative to the county's own 3-year base) |
| Economy | 14 | GDP level and growth, GDP per capita, primary and secondary sector shares, density and growth of large industrial firms, retail sales / GDP, fixed investment / GDP, rural income |
| Coal | 7 | Coal-county flag, coal dependence, national coal-price change, dependence × price (current and previous year), closure flag, cumulative closure share |
| Province | 6 | Provincial medians of county GDP, revenue and loan growth; region dummies |
| Population | 4 | Registered population and its 3-year change, 3-year change in primary-school pupils, hospital beds per 10,000 people |
| Stress history | 4 | Whether the fiscal or credit component triggered in year t, whether year t−1 was a stress event, number of stress events in the past 5 years |
| Data quality | 4 | Number of break-level and definition-level issues this year, number of missing core variables, number of persistent level shifts in the past 3 years |

The full dictionary is in `out/feature_dict.csv`.

### How the coal features are built
- **Coal dependence** = (baseline capacity + capacity closed in 2016–2020) ÷ 2012 GDP, in 10,000 t per CNY 100 million. The baseline table may be a snapshot taken after closures (see [Data quality](data_quality.md)), so closed capacity is added back to approximate total capacity before closures.
- **National coal-price change** = log change in the National Bureau of Statistics producer price index for coal mining and washing (previous year = 100). Values for 2002–2012 come from successive issues of the *China Statistical Yearbook* (97.0 for 2012, from Table 10-11 of the 2013 issue). Values for 2013–2024 are National Bureau of Statistics data compiled by 中商情报网 (AskCI).
- **Coal-price shock** = coal dependence × coal-price change. The same price fall hits a more coal-dependent county harder.

> [!NOTE]
> **Closed capacity comes from the `close_num` column**
> Two columns in the thesis closure table are swapped: `close_num` is actually closed capacity (10,000 t/yr) and `capacity` is actually the number of mines. This was verified county by county against Hebei's first closure notice of 2016; see Section 5 of [Data quality](data_quality.md).

## 3. Screening results

![fig10_feature_auc.png](../reports/figures/fig10_feature_auc.png)

**Main findings (single features, all directions confirmed on the validation period):**
- **Lower current-year loan growth means more new stress the following year.** Raw growth, growth relative to the province and deviation from the county's own 3-year base are all among the strongest single signals. Credit often contracts before fiscal conditions worsen.
- **Weaker revenue growth and weaker changes in self-sufficiency mean higher risk.**
- **More volatile fiscal revenue means higher risk.** Counties with unstable revenue are more likely to deteriorate suddenly.
- **Higher self-sufficiency relative to the province means slightly higher risk.** This is mild residual mean reversion and contributes little to the model.
- **Counties with a high retail share and fast deposit growth have lower risk.** These reflect resilient local consumption and saving.
- **Coal features separate poorly on their own** (AUC 0.46–0.50) and contribute almost nothing to the model; see [Modeling and evaluation](modeling.md).

**Seven features were dropped** because they separated poorly on their own and changed direction between training and validation: `beds_pc`, `n_missing`, `gap_gdp`, `fai_gdp`, `exp_gdp`, `ln_inc_rural` and `coal_county`. None was dropped for high correlation in this version.

The other coal features and the closure features, which only vary from 2016, were kept whatever their single-feature results, so that the model could test them.

> [!NOTE]
> **Screening is only a first pass**
> Single-feature screening misses features that are useless alone but useful in combination. The dropped features remain in `features.csv`. A model trained without screening performs about the same on the test set as the 54-feature model (AUC 0.766 against 0.763).

## 4. Outputs
- `out/features.csv`: 26,472 rows × 61 features. `y_next` is the main target (new stress; empty for the 2,452 rows already under stress this year). `y_next_any` includes continuing stress. The file also has `y_next_v1`, `y_next_b` and the split column `split`.
- `out/features_score2023.csv`: 2023 features for 1,851 counties, used to predict 2024.
- `out/feature_screen.csv`: for each feature, the missing rate, training and validation AUC, direction, whether it was kept and why.
- Positive rate for new stress: 4.7% in training, 6.4% in validation, 5.5% in test.

## Files
- Code: `src/features.py` (construction), `src/feature_screen.py` (screening and plotting)
- Data: `out/features.csv`, `features_score2023.csv`, `feature_dict.csv`, `feature_screen.csv`, `feature_corr_pairs.csv`, `coal_ppi.csv` (coal price series and sources)
