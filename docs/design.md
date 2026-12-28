# Design, written before any model was scored

Written 26 December 2026, after looking at the data's coverage and errors, and before training or scoring a model. Changes made afterwards are listed at the end.

## Question

Most rivers have no flow gauge. A model trained on gauged rivers can predict an ungauged one from weather and terrain, but it does not know that river. If someone could put a temporary gauge there for a month:

1. How much better would the prediction get, for the following years?
2. Does it matter which month?
3. How does one month compare with a few visits, or with a full year?

## Data

CAMELS-IND v2.2 (242 catchments with enough flow data, 15 river systems of peninsular India, daily, 1980 to 2020).

Removed before modelling:

- catchments whose two published areas differ by more than 20 to 25% (7),
- catchments where more water leaves than falls as rain, which means a wrong area, a transfer from elsewhere, or a wrong record (15),
- single days with over 30 mm of runoff and more than twice the last three days' rain (0.03% of days).

## Keeping the test honest

- **By river.** The 15 systems are split into 5 folds. A system is never split, because its catchments can sit inside each other. The model for a fold never sees any river of that fold.
- **By time.** Donor rivers are used up to May 2004. The temporary gauge runs between June 2004 and May 2007. Scoring uses June 2007 to May 2018.
- **By input.** No attribute computed from streamflow is used. Climate averages come from the training years only.
- **Tuning.** The number of epochs and all correction settings come from donor rivers only: models trained with two folds left out predict the second one, which gives honest donor errors to learn from.

## Models

| Name | What it knows about the target river |
|---|---|
| Seasonal average | Mean runoff of donor rivers for that day of the year |
| Nearest gauge | Runoff on the same day at the nearest gauge in another river system (needs that gauge to be running) |
| GR4J, regional | A standard 4-parameter water balance model, with the parameters that work best over the donors |
| LightGBM | Weather over the last 1 to 270 days, and terrain |
| LSTM | The same weather and terrain, as daily sequences |

Using the campaign's measurements:

| Name | How |
|---|---|
| Ratio | Multiply by measured total / predicted total |
| GR4J, local | Choose GR4J parameters on the campaign days only |
| Fine-tuned | Continue training the LSTM on the campaign days |
| Bayesian correction | Start from how much donor rivers usually differ from the LSTM, then update with the measurements. Accounts for neighbouring days carrying nearly the same information |

For reference: an LSTM trained with the target river's own 1981 to 2004 record.

## Main test, fixed in advance

- **Score:** Kling-Gupta efficiency (KGE) on daily flow in the test years, for each catchment with at least 3 years of test data. 1 is perfect. Always guessing the river's true mean gives -0.41.
- **Main comparison 1:** median over catchments of the change in KGE from 30 days of measurements in August, Bayesian correction against no measurements.
- **Main comparison 2:** August against February, same method.
- **Uncertainty:** 95% interval from resampling whole river systems, since catchments in one system are not independent.

Everything else (other months, lengths, methods, NSE, groups of rivers) is secondary.

## Changes made after seeing results

Recorded 27 December 2026.

1. **The planned correction failed.** The Bayesian correction gave no gain from 30 days in August (-0.01, 95% range -0.14 to 0.09) and made predictions worse after 5 days in August. It assumes errors of the same size all year and no difference between one year and the next. Both are false in the monsoon. It is still reported, in `results/main_result.csv`.
2. **It was checked that this was not a mistake in the code.** The ratio of measured to predicted flow in a single year is correlated with the same ratio in the test years (0.5 to 0.8), and correcting with the whole test period raises the median score from 0.37 to 0.57. So the information is there, but one year carries a lot of that year's own weather.
3. **A simpler rule was added:** believe the campaign only in part. How far is one number for each kind of campaign, chosen on donor rivers in 1988 to 2003 with predictions from models that never saw them (`src/one_month_gauge/trust.py`). The target rivers played no part in choosing it.
4. **The average of the LSTM, LightGBM and regional GR4J was added** as a starting point, because averaging models could by itself explain a gain. It scored better than any one of them, so the main results now start from it. The rule was learned again for this starting point. In all, two forms of the rule were scored from two starting points, and all four are in `results/table_campaigns.csv`. The README leads with the blend from the average, which also did best on donor rivers.
5. **Campaign years are combined with the median, not the mean.** KGE has a long negative tail, and one bad year could dominate a river's mean. With the mean, the planned test gives -0.06 (-0.21 to 0.04), which leads to the same conclusion.

Because of points 3 to 5, the August result is not a clean test of a plan made in advance. The rule itself never used the target rivers.

An independent review of the code then found three small departures from the plan. None changes a number in the README.

- The fine-tuning settings and the number of epochs were chosen on donors pooled over all folds, so a target river's record before 2004 had a small say in them.
- Catchments are excluded using their whole flow record, including the test years. Using only earlier years would change two borderline cases.
- The review also led to more careful wording about which month is best.

## Numbers updated after a full rerun

28 December 2026. Everything was run again from a fresh copy of the public code, including all 28 LSTMs. The LSTMs, GR4J and the learned beliefs came out identical. LightGBM did not: its saved predictions came from an earlier version of the code that drew the training days in a different order. So every result that uses LightGBM moved a little. All results now come from the public code.

| | Before | Now |
|---|---|---|
| LightGBM, no gauge | 0.400 | 0.405 |
| Average of three models | 0.417 | 0.422 |
| 30 days in August | 0.050 (0.006 to 0.097) | 0.052 (0.005 to 0.097) |
| 30 days in February | 0.003 | 0.004 |
| Gain where the models start below 0.3 | 0.19 | 0.25 |

No conclusion changed. The same rerun found a dependency missing from the install list, and that dropout was left on while choosing the fine-tuning settings. The same settings were chosen after the fix.
