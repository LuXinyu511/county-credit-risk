# Data Quality Report

[Data quality](data_quality.md) · [Label design](label_design.md) · [Features](features.md) · [Modeling and evaluation](modeling.md) · [中文](zh/data_quality.md)

> [!NOTE]
> **Summary**
> The county database is usable, but the closed-capacity data from the undergraduate thesis ("thesis data" below) must be corrected first. With the sample limited to 1,851 counties and county-level cities, the five core variables (GDP, fiscal revenue, fiscal expenditure, deposits, loans) are 96% complete. The real problems are in three places:
> 1. **Two columns in the thesis closure table are swapped** (verified against official notices). `exit_ratio` must be recalculated; the binary DID is not affected.
> 2. **GDP contains breaks from statistical revisions.** Nominal GDP fell in 27% of counties in 2019.
> 3. **Data are not missing at random.** Urban districts are only 24% complete, and counties with missing data are richer.
>
> About 2.2% of county-years (1,552) also contain likely entry or unit errors. These are blanked in the flagged panel, with the original values stored separately. A further type of error, the persistent level shift, is covered at the end of Section 3.

## 1. Scope and method

The main source is the raw county database: 2,771 counties × 2000–2024, 69,275 rows, with no duplicate county-years. The linearly interpolated and ARIMA versions are used only to see which values were filled in.

| File | Contents | Size |
| --- | --- | --- |
| China county database v202603 | 83 variables in raw, linearly interpolated and ARIMA versions | 2,771 counties, 2000–2024 |
| data_FYP | County closure records (`capacity`, `close_num`) | 513 rows, 284 counties, 2016–2025 |
| coal_capacity_adjusted | County baseline coal-mine capacity and details of notice-based adjustments | 654 counties, 3,104.85 million t/yr in total |
| fyp_env_panel | PM2.5, wind speed, precipitation, SO₂ and treatment variables | 2,877 counties, 2014–2020 |
| fyp_econ_panel | GDP per capita, secondary sector, population, public finance, income and treatment variables | 2,771 counties, 2014–2021 |
| Raw environmental data | Source table for the environmental panel | SO₂ covers only 264 counties in 11 provinces |

There are five types of check: structure, missingness, logical consistency (13 rules), time-series anomalies and breaks from statistical revisions. Issues are graded as follows:

| Level | Meaning | Treatment | Count |
| --- | --- | --- | --- |
| error | Probably an entry or unit error | Blanked, original value stored separately | 1,737 |
| break | Doubled or halved in one year, cause to be determined | Flagged | 10,420 |
| definition | Difference in statistical definition, mostly not an error | Kept | 8,999 |
| low | Same value for 3 years running | Kept, as a hint | 7,873 |
| shift | Persistent level shift: a jump or drop of 3 times or more that is maintained the following year (added later) | Value kept; affected windows excluded when building the label | 554 |

## 2. County database: structure of missing data

Almost all missing data are in the 920 urban districts. For counties (1,467) and county-level cities (384), coverage of public finance, deposits, loans and GDP is 98–99%.

| Variable | All county-years | Counties + county-level cities | Urban districts |
| --- | --- | --- | --- |
| Fiscal revenue | 89% | 99% | 69% |
| Fiscal expenditure | 89% | 99% | 67% |
| Loan balance of financial institutions | 77% | 99% | 33% |
| Household savings deposits | 76% | 99% | 32% |
| GDP | 85% | 98% | 59% |
| Registered population | 89% | 99% | 69% |
| Number of large industrial firms | 79% | 96% | 43% |
| Retail sales of consumer goods | 75% | 83% | 58% |
| Rural disposable income per capita | 63% | 74% | 41% |
| GDP per capita | 59% | 70% | 37% |
| Urban fixed-asset investment | 57% | 69% | 33% |
| Urban disposable income per capita | 38% | 40% | 33% |
| Tax revenue | 25% | 29% | 17% |

![fig1_coverage.png](../reports/figures/fig1_coverage.png)

- **Missingness is related to county characteristics.** The 638 counties with no loan data in 2014 had a median GDP of about CNY 24.6 billion and median fiscal self-sufficiency of 0.74. For the 2,133 counties with data, the figures were CNY 11.0 billion and 0.30. Simply dropping rows with missing data would tilt the sample toward poorer counties.
- **By province, the richer east looks worse.** All five core variables are present in only 7% of county-years in Shanghai, 25% in Tianjin and 30% in Beijing, against 94% in Chongqing, because urban districts make up a large share of those places.
- **The interpolated version cannot be used for prediction.** Linear interpolation uses values from future years, which creates look-ahead bias in features, and it fills only 0.3–1.4% more of the core variables.
- Other: one advertising footer row and one empty column in the raw table were removed. "Total power of agricultural machinery" appears twice with different units, but the ratio of the two columns is 1.0.

![fig4_prov_complete.png](../reports/figures/fig4_prov_complete.png)

## 3. County database: outliers and logical consistency

There are few definite errors. Most of the numerous "inconsistencies" are differences in statistical definition and should not be deleted as errors.

| Check | Count | Level | Assessment |
| --- | --- | --- | --- |
| Single-year spike (years before and after are close, this year deviates by more than 2 times) | 629 | error | Typical entry errors, most often in urban fixed investment, fiscal revenue and deposits |
| Ratio to adjacent years close to 10 / 100 / 1,000 | 258 | error | Unit errors (CNY vs CNY 10,000) |
| Rural population > resident population | 372 | error | Mixed definitions or entry errors |
| Industrial value added > secondary sector | 166 | error | Part larger than whole |
| Rural households > total households | 115 | error | Same as above |
| Loans or deposits / GDP > 5 | 76 | error | Mostly unit errors |
| Resident / registered population < 0.3 or > 3 | 62 | error | Unit or definition errors in population |
| Sum of three sectors differs from GDP by > 5% | 52 | error | Components and total not revised together |
| Tax revenue > general budget revenue | 3,209 | definition | Concentrated in 2013–2017; tax revenue probably includes the central government's share |
| On-post staff > employees of units | 2,417 | definition | Median ratio of the two columns is 1.0; mostly the same number |
| Fiscal revenue > expenditure | 1,978 | definition | 81% are urban districts; may be real |
| GDP per capita differs from GDP / resident population by > 30% | 1,395 | definition | Concentrated in 2010–2013; different population definitions |
| Growth > 100% or fall > 50% in one year | 10,420 | break | To be judged together with statistical revisions |
| Identical value for 3 years running | 7,873 | low | Mainly registered population and number of large firms; no cases for GDP |

For example, loans and deposits for Taibai County, Shaanxi, in 2006 are both about one-thousandth of the previous year's values and return to normal the next year, which is a unit error. There are 2 negative values: industrial value added for Yanhe County, Guizhou, in 2013, and fiscal revenue for Luquan County, Yunnan, in 2022.

### Persistent level shifts and manual corrections

While checking Fujin, the top county for 2024 risk, I found that its 2020–2021 loan balances in the county database (CNY 118.5 billion and CNY 122.2 billion) contradict the official bulletins. The [2021 bulletin](https://fujin.gov.cn/f/view-33738-ee8739401798493085c3ba76ad7ee429.html) gives CNY 79.05 billion, up 938.1% on the year, which implies about CNY 7.6 billion in 2020. This error is not a single-year spike but a jump that stays high, so the checks above do not catch it.

**Treatment:**
1. **Manual correction** (`data/manual_corrections.csv`): Fujin's 2021 loans and household deposits were changed to the bulletin values. No bulletin value was available for 2020, so those cells were blanked.
2. **New check:** a jump or drop of 3 times or more that is still maintained the following year relative to the median of the previous 3 years (≥ 2.5 times or ≤ 0.4 times) is recorded at the shift level.

| Variable | Persistent jumps | Persistent drops | Counties |
| --- | --- | --- | --- |
| Loan balance | 122 | 34 | 117 |
| Fiscal revenue | 116 | 55 | 147 |
| Savings deposits | 88 | 32 | 83 |
| Fiscal expenditure | 61 | 5 | 66 |
| GDP | 35 | 6 | 40 |

(Full sample including urban districts, 2000–2024.) Some of these shifts are real, such as Fujin's large 2021 loans; others are unit or definition errors. They cannot be told apart automatically, so the values are kept and only the affected windows are excluded when building the label; see [Label design](label_design.md).

## 4. County database: breaks from statistical revisions

Many GDP declines in these data are statistical revisions rather than recessions. This finding matters most for the modeling that follows.

![fig2_gdp_neg.png](../reports/figures/fig2_gdp_neg.png)

| Province-year | Median county GDP growth | Counties with negative growth | Most likely cause |
| --- | --- | --- | --- |
| Tianjin 2019 | −29% | 100% | Downward revision for Binhai New Area + Fourth Economic Census |
| Jilin 2019 | −26% | 85% | Fourth Economic Census revision |
| Inner Mongolia 2017 | −26% | 100% | Regional government removed inflated figures |
| Liaoning 2016 | −20% | 92% | Removal of inflated figures + downturn in the northeast |
| Shandong 2019 | −15% | 86% | Fourth Economic Census revision |
| Jilin 2017 | −10% | 76% | Downward data revision |

Fiscal revenue also fell for policy reasons: it declined in 35% of counties in 2020 (pandemic, tax and fee cuts) and 42% in 2022 (VAT credit refunds). These falls were nationwide and do not indicate risk in an individual county.

![fig3_prov_breaks.png](../reports/figures/fig3_prov_breaks.png)

## 5. Thesis data: two swapped columns in the closure table

`capacity` is most likely the number of mines closed, and `close_num` is the closed capacity (10,000 t/yr).

| Evidence | Reading the columns as named | After swapping |
| --- | --- | --- |
| Pattern of values | 87% of `capacity` values are small integers from 1 to 5 | `close_num` clusters at standard capacity tiers such as 30, 60, 45, 15, 6, 120, 90 and 9 |
| Median capacity per mine | About 450 t/yr, impossible | About 220,000 t/yr, plausible |
| Shanxi, 2016–2018 | Only 0.69 million t | 69 mines, 50.90 million t; official figures are 88 mines and 88.41 million t (excluding centrally owned firms) |
| Total | 14.87 million t | 350 million t (11 provinces only); about 980 million t were closed nationwide in 2016–2020 |

![fig5_close_num_tiers.png](../reports/figures/fig5_close_num_tiers.png)

> [!CAUTION]
> **Effect on the thesis**
> `exit_capacity` and `cum_exit_capacity` in the panel are taken entirely from the `capacity` column (checked row by row, 100% match). `exit_ratio` is therefore "number of mines ÷ capacity in 10,000 t", which has no economic meaning. Regressions using continuous intensity need to be recalculated and rerun. `did`, `ever_exit` and `first_exit_year` are not affected, and their definitions were checked and are consistent.

> [!TIP]
> **Verified**
> In Hebei's first coal-mine closure notice of 2016, the number of mines and the capacity (10,000 t/yr) for Fengfeng Mining District (2 mines, 40 + 55 = 95), Jingxing Mining District (1 mine, 30), Shangyi County (1 mine, 30), Kangbao County (1 mine, 15) and Zhuolu County (1 mine, 15) match `capacity` / `close_num` in the thesis data exactly. Wu'an's first batch was 3 mines, Taoyi (65), Kangcheng (50) and Yangyi (36), 151 in total. The thesis data record 4 mines and 166, probably because a later batch was added. **The two columns are indeed swapped.**
> Source: [Hebei 2016 notice on coal mines closed to reduce excess capacity, first batch (in Chinese)](https://www.mysteel.com/16/1209/13/F3128B918A6BE808.html)

## 6. Thesis data: baseline capacity, SO₂ and panel merging

**The baseline capacity table may not be from 2014.**
- By `close_num`, cumulative closures exceed "baseline" capacity in 56 of the 205 counties that can be matched, and another 79 closure counties (28%) are not in the baseline table at all. The most plausible explanation is that the table comes from a later notice that already excludes closed mines.
- 213 notice-based adjustments, 280.67 million t in total or 9% of the overall amount, could not be assigned to a county. Of the 470 that were applied, 116 were matched only to the prefecture level.

![fig6_exit_vs_base.png](../reports/figures/fig6_exit_vs_base.png)

**Panel merging lost part of the control group.**
- For the 302 counties that have mines but never closed any, `base_capacity_2014` has a value only in 2014, so `exit_ratio` is empty for 2015–2020. The best control group for the intensity regression was lost.
- `exit_ratio` is empty for 25% of county-years in closure counties from 2016 onward.
- 11 closure counties are missing from the environmental panel, and 7 closure records fall in 2021–2025, outside the panel. Administrative codes not found in the county database number 28 in the closure table, 82 in the baseline table and 128 in the environmental panel, mostly old and new codes around county-to-district conversions.

**Environmental variables and the economic panel.**
- **SO₂:** only 395 of the 1,827 observations in the environmental panel are original values; 78% are filled in, and 22% of the filled values are identical to the previous year's.
- **Weather:** coverage of wind speed and precipitation in 2014 is only 44% and 43%. Precipitation ranges from 0.0007 to 0.0079; the unit should be stated in the thesis.
- **Economic panel:** 128 GDP values are empty in the raw database but match the interpolated version, so interpolated values have been mixed into the panel. Coverage of resident population falls from 95% in 2014 to 50% in 2021.

## 7. Treatment in the early-warning model

1. **Sample:** 1,851 counties and county-level cities; urban districts are reported separately or excluded.
2. **Errors:** the cleaned columns of the flagged panel are used (1,040 cells blanked in the sample without urban districts), and ratio features are winsorized at 1% / 99%.
3. **Missing values:** the interpolated version is not used. Tree models handle missing values directly, with added missing-value indicators.
4. **Risk label:** uses only fiscal self-sufficiency and loan balance, not GDP, which is heavily affected by revisions. Nationwide shocks are removed by measuring deviation from the provincial median. Events with a persistent level shift inside the window are left undetermined.
5. **Coal features:** `close_num` is used as closed capacity; coal dependence = (baseline capacity + closed capacity) / 2012 GDP.
6. **Not used:** tax revenue, electricity use, SO₂.

## Sources
- [China Energy News, 28 September 2020 (in Chinese)](https://paper.people.com.cn/zgnyb/html/2020-09/28/content_2011731.htm): number of mines and capacity closed in Shanxi, 2016–2018
- [Industry research report hosted by Eastmoney, June 2021 (in Chinese)](https://pdf.dfcfw.com/pdf/H3_AP202106071496498035_1.pdf): about 980 million t closed nationwide in 2016–2020
