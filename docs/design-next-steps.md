# Design: flood peaks, and choosing visit days during the monsoon

Written and committed 28 December 2026, before any result below was computed. The first study's results on the same rivers were known.

## 1. Flood peaks

The first study scored overall flow. Floods are what people worry about, and a model can do well overall and still miss them.

The predictions are **not** changed or tuned again. The same ones are scored on peaks, for the test years 2007 to 2018.

| Score | Meaning |
|---|---|
| High-flow volume error | Total of the highest 2% of predicted days against the highest 2% of measured days, as an absolute share. 0 is perfect |
| Peak size error | For each year's highest measured day: the highest predicted flow within 2 days of it, against the measured peak. Median over years of the absolute error |
| Peaks caught | Share of those yearly peaks where the prediction within 2 days is among its own highest 2% of days. This needs only good timing, not the right size |

**Main comparison:** change in high-flow volume error from 30 days of measurements in August (the published rule: partial belief, blend with GR4J, starting from the average of three models) against no measurements. Median over catchments, 95% range from resampling river systems.

**Expected:** all models underestimate peaks, and one month in August helps little, because it was tuned for overall flow.

## 2. Choosing the days during the season

Five visits on fixed dates worked about as well as five days in a row. But a person can look at the weather. Compare:

- **Fixed:** five days spread evenly from 15 June to 30 September, as before.
- **Responsive:** from 15 June, go on the first day when the regional model says the flow is above its own 90th percentile for that river, then wait at least 10 days. Visits not used by early September are made at the end, 5 days apart, the last on 30 September, so there are always five. The 90th percentile comes from predictions for the training years, which need no gauge.

The decision uses only that day's prediction, made from weather up to that day. The belief in each plan is learned on donor rivers exactly as before.

**Main comparison:** responsive minus fixed, change in KGE, same catchments and years.

**Expected:** responsive is better, because high flows fix the scale of the prediction.

## Not done

**Forecast rain.** Archived rain forecasts for these catchments and years (2007 to 2018) are not in CAMELS-IND, and building them from global reforecast archives is a project of its own. It stays a next step.

## What came out

Added 28 December 2026. The method did not change.

- **Flood peaks.** As expected, every model underestimates them. August helped slightly more than expected: high-flow volume error changed by -0.040 (-0.093 to -0.015). The size error of single peaks also fell, by 0.028 (0.015 to 0.050). The share of peaks caught did not change.
- **Visit days.** The expectation was wrong. Responsive minus fixed is -0.001 (-0.013 to 0.014) for the blend and -0.002 (-0.018 to 0.008) for the ratio. The trust learned for each is in `results/visit_trust.csv`.
- **Units.** The README gives the changes in percentage points. The median river's change (4 points) is not exactly the difference between the two medians (31% and 28%).

## Added after an independent review

- **Size without timing.** The planned peak size error looks within 2 days of the measured peak, so a flood of the right size on the wrong day counts as too small. The highest predicted day of each year against the highest measured one, whatever the date, was added: 25% too low for the average of three models, not 40%. The README now leads with that number.
- **The trigger is slightly generous.** It uses the whole of the same day's measured rain, which a person would not have that morning. It still did not help.
