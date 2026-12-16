# Label Design

[Data quality](data_quality.md) · [Label design](label_design.md) · [Features](features.md) · [Modeling and evaluation](modeling.md) · [中文](zh/label_design.md)

> [!NOTE]
> **Summary**
> A county-year is marked as a "fiscal / credit stress event" if the county's fiscal self-sufficiency or loan balance **falls below its own normal level of the past three years**, by more than the usual variation among similar-size counties in the same province, and has not recovered a year later. The model predicts **stress events that are new in the following year**.
> - **Positive rate:** 7.8% of county-years in 2003–2023 are under stress (1,851 counties, 3,027 positives). In the modeling window, 5.2% are new events.
> - **Valid:** over the next 3 years, GDP growth in flagged counties is 4.3 percentage points lower than in other counties of the same province (p < 10⁻²²), and loan growth is 5.3 points lower.
> - **Stable:** the coefficient of variation across years is 0.13, the lowest of all candidate definitions.
> - **Balanced:** counties with strong or weak finances, and large or small counties, are flagged at broadly similar rates.
>
> This version is the result of three rounds of revision, described in Section 3.

## 1. Label definition

| Component | Measure | Trigger |
| --- | --- | --- |
| F, fiscal | ln(self-sufficiency this year) − ln(median self-sufficiency of the past 3 years) | At least 2 robust standard deviations below the provincial median for the year, with the standard deviation computed among counties with similar fiscal expenditure in the previous year |
| L, credit | ln(loan balance this year) − ln(median loan balance of the past 3 years) | At least 2 robust standard deviations below the provincial median for the year, with the standard deviation computed among counties with similar loan balances in the previous year |

- Self-sufficiency = general budget revenue ÷ general budget expenditure. "Similar" means the same national quintile. Robust standard deviation = median absolute deviation × 1.4826.
- **Persistence:** a year later, the standardized value relative to the same base is still ≤ −1, meaning it has not returned to normal.
- **Clean data:** neither the current nor the previous year has an error-level issue in the data-quality checks, and the relevant variables (F: fiscal revenue and expenditure; L: loans) show no persistent level shift between t−3 and t+1 (see round three in Section 3).
- **Target `y_next`:** features from year t predict whether a **new** stress event occurs in year t+1. County-years already under stress in year t are excluded, just as a default model covers only loans that are still performing.

> [!NOTE]
> **In one sentence**
> "The county's own fiscal capacity or bank credit has fallen below its normal level of recent years, by more than the usual variation among similar-size counties in the same province."

## 2. Why measure relative to the province

With an absolute threshold, such as "self-sufficiency down 5 points or negative loan growth", 52% of counties would be flagged in 2004 and 42% in 2008. Most of these reflect nationwide institutional changes such as the rural credit cooperative reform of 2004–2005. Comparing with the provincial median of the same year removes such effects.

![fig7_label_abs_vs_rel.png](../reports/figures/fig7_label_abs_vs_rel.png)

## 3. Three rounds of revision: from v1 to the final version

### Round 1: v1 over-flagged fiscally strong and small counties
The original option A (v1) used fixed thresholds: self-sufficiency falling 8 points more than the province, or loan growth 20 points below the province. Feature screening showed that **counties with higher self-sufficiency were more likely to be flagged the following year**, which is the opposite of what one would expect.

- **Fiscal component:** a county at 60% self-sufficiency can easily fall 8 points, while a county at 8% has barely 8 points to lose.
- **Credit component:** small counties have a small loan base, so their growth is naturally more volatile and more likely to be flagged.

Fix: use log changes divided by the robust standard deviation of similar-size counties.

### Round 2: excluding one-off spikes followed by a return to normal
After round 1, most counties at the top of the risk list had "suddenly improved finances the year before". A county that receives one-off revenue sees self-sufficiency spike, and when it returns to normal the next year, a year-on-year comparison shows a large fall that the persistence test does not catch. At that point 25% of fiscal events followed an abnormal spike in the previous year, against 7% in the full sample.

Fix: change the base from "the previous year" to "the median of the past 3 years", which a single spike does not move. The share of events following an abnormal spike then fell to 4.4%, below the full-sample rate.

### Round 3: excluding data breaks
While checking Fujin, the top county for 2024 risk, I found that the county database recorded its 2020–2021 loans far above the official figures, up to more than ten times the true value, and that they stayed at that high level. The single-year spike check does not catch errors that jump and stay.

Fix: correct Fujin's values from official bulletins; add a "persistent level shift" check (a jump or drop of 3 times or more that is maintained the following year); and leave a component undetermined if a shift falls inside its window (t−3 to t+1). This removed 131 fiscal events and 72 credit events, and positives fell from 3,178 to 3,027.

### Effect of the revisions
Stress rates by quintile, with quintiles based on the year **before** the event:

| Grouped by | v1 | Final version |
| --- | --- | --- |
| Previous-year self-sufficiency, low → high | 5.3% · 4.6% · 5.7% · 7.9% · 15.2% | 9.3% · 8.7% · 7.3% · 6.9% · 6.9% |
| Previous-year loan balance, small → large | 8.1% · 6.7% · 7.0% · 7.4% · 9.6% | 8.0% · 7.3% · 7.7% · 8.4% · 7.5% |
| Current self-sufficiency → new events next year (2008–2015) | 5.4% · 4.3% · 4.8% · 8.0% · 14.3% | 3.9% · 4.1% · 4.4% · 5.7% · 5.1% |

The final version leans slightly toward fiscally weak counties (9.3% against 6.9%). This is reasonable, since counties with weak finances are more exposed to stress.

> [!WARNING]
> **Two easy mistakes**
> 1. **Checking balance on levels in the event year is misleading.** By then the county has already fallen and lands in a lower band, so the label looks balanced. Bands must be based on the level **before** the event.
> 2. **"Easier to predict" does not mean "a better label".** A model trained on v1 reaches a test AUC of 0.81, well above the 0.76 of the final version, but only because v1's bias lets the model guess from the level of self-sufficiency alone. See [Modeling and evaluation](modeling.md).

## 4. Is the label valid?

**County economies do weaken after a stress event.** The table compares cumulative growth over the next 3 years with other counties in the same province, winsorized at 1% and 99%:

| Relative growth over next 3 years | Difference (final version) | p-value | Difference (v1) |
| --- | --- | --- | --- |
| Nominal GDP | −4.3 pp | 2×10⁻²³ | −2.7 pp |
| Loan balance | −5.3 pp | 2×10⁻⁸ | −0.7 pp (not significant) |
| Number of large industrial firms | −0.9 pp | 0.30, not significant | −2.4 pp |

GDP is not part of the label definition, so this is not circular.

**Stress persists.** A county under stress this year has a 38% chance of being under stress next year, against 5.2% for other counties. Real fiscal deterioration usually lasts a year or two. For this reason the model predicts only **new** events; otherwise it could guess many cases from "already under stress", which would overstate its early-warning ability.

**Coal counties moved from below to above the rest after 2014.** In 2008–2013 the stress rate in closure counties (5.1%) was below that in counties without mines (7.4%). From the start of the coal-price fall in 2014, closure counties averaged 10.3%, about 24% higher than counties without mines (8.3%). The rate reached 14.1% in 2015 and rose again to 12.5% when coal prices fell back in 2023.

![fig8_label_coal.png](../reports/figures/fig8_label_coal.png)

**By province:** rates are highest in Inner Mongolia (13.6%), Qinghai (13.0%), Heilongjiang (12.7%), Hainan (12.0%) and Jilin (11.7%), and lowest in Zhejiang (1.9%), Jiangsu (3.3%) and Jiangxi (3.8%).

![fig9_label_prov.png](../reports/figures/fig9_label_prov.png)

## 5. Alternative definitions (for robustness checks)

| Option | Definition | Positive rate | Variation across years | 3-year GDP difference |
| --- | --- | --- | --- | --- |
| **Final version** | Relative to own 3-year base, size-standardized z ≤ −2, data breaks excluded | 7.8% | 0.13 | −4.3 pp |
| v1 (original option A) | Relative to previous year, −8 pp / −20 pp | 7.8% | 0.30 | −2.7 pp |
| Option B | v1 + fiscal revenue (−25 pp) | 10.8% | 0.23 | −3.5 pp |
| v1 loose | −6 pp / −15 pp | 12.6% | 0.26 | −3.4 pp |
| v1 strict | −10 pp / −25 pp | 5.0% | 0.32 | −2.4 pp |

The final version and v1 overlap little: the intersection is only 22% of the union. The revisions changed which counties are flagged; they were not just fine-tuning.

## 6. Modeling window

| Set | Feature years | Rows (new-stress basis) | Positive rate |
| --- | --- | --- | --- |
| Training | 2008–2015 | 12,832 | 4.7% |
| Validation (tuning) | 2016–2017 | 3,174 | 6.4% |
| Test (used once) | 2018–2022 | 8,014 | 5.5% |

Another 2,452 county-years were already under stress and are excluded from the main model. They are used only in the comparison that includes continuing stress.

## 7. Limitations
- This is a proxy for fiscal and credit stress, not an actual default event. It should be tested against LGFV bond data once available.
- The loan balance covers all financial institutions in the county, not only government-related loans.
- There are no labels for 2024 because the persistence test needs the following year's data.

## Files
- Code: `src/labels.py`, `src/label_sensitivity.py`, `src/label_figs.py`
- Data: `out/county_labels.csv` (`stress` is the final version; `stress_v1`, `stress_b` and `stress_c` are alternatives; `y_next` is the new-stress target and `y_next_any` includes continuing stress), `label_eval.json`, `label_sensitivity.csv`
