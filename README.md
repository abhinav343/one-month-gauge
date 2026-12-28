# One-Month Gauge

Most rivers have no flow gauge. If you could put one on an Indian river for just a month, how much would it help you predict that river for the next ten years? And which month should you pick?

I tested this on 203 catchments in peninsular India. Each was treated as if it had no gauge, given a short one, and scored on the 11 years that followed.

## What I found

**1. Measure in the monsoon, and believe it only in part.** With thirty days of measurements in August, the typical river's score rises by 0.05 (95% range 0.005 to 0.10). With thirty days in February it does not change (0.00, -0.01 to 0.01). August scored highest, but September and October were not clearly worse. Taken at face value, the measurements did not help in any month: one month in one year is a poor guide to the next ten.

![Change in score by month](figures/months.png)

**2. A few monsoon days already help.** Five days add 0.03, whether they are spread from June to September or taken in a row in August. A full year adds 0.08 (0.04 to 0.12).

![Change in score by plan](figures/plans.png)

**3. With no gauge at all, a deep network was not better than simpler models.** An LSTM scored 0.37, gradient-boosted trees 0.40, and GR4J, a water balance model with four parameters, 0.37. Averaging the three gave 0.42, better than the LSTM alone. With 23 years of its own records, a river reaches about 0.52.

![Scores with and without a gauge](figures/ungauged.png)

**4. Predicted floods are too small.** The highest day of the year comes out 25% too low (95% range 13% to 32%), and even a model trained on 23 years of the river's own records is 24% too low. LightGBM comes closest, at 12% too low (28% too low to 1% too high). On the day itself it is worse: within two days of the real peak, the prediction is 40% too low, though the timing is right about 7 times in 10. The month in August helps a little. The error in the total of the highest 2% of days falls from 31% to 28%.

![Size of the yearly peak](figures/floods.png)

**5. Going out when the river should be high did not help.** I expected five visits on days when the model says the flow is high to beat five fixed dates. They came out the same: 0.00 (-0.01 to 0.01). I tried only one rule for when to go, so a better one may exist. Until then, fixed dates are easier to plan.

The score in points 1, 2, 3 and 5 is the Kling-Gupta efficiency (KGE): 1 is perfect, and always guessing the river's true mean gives -0.41.

## What to be careful about

- **The planned method failed.** I first wrote down a Bayesian correction, and it gave no gain: -0.01 (-0.14 to 0.09). The rule above replaced it after I had seen that. It was learned only on other rivers and earlier years, but it is not a clean test of a plan made in advance. The [design document](docs/design.md) lists every change. Points 4 and 5 came later, with a [plan committed before any of their results](docs/design-next-steps.md).
- **The method matters.** I tried two forms of the rule from two starting points, and fine-tuning the LSTM. In August they gained between 0.04 and 0.09. Fine-tuning also gained a little in February, 0.02 (0.01 to 0.03), starting from the weaker LSTM. All are in `results/main_result.csv`.
- **It does not help every river.** With August measurements, 62% of rivers got better and 38% got worse. Nearly all the gain is in rivers the models predict badly (0.25, against 0.01 for the rest), and it is hard to tell in advance which those are.
- **There are only 15 river systems,** and they are very unequal in size. The ranges account for that, but not for the luck of training the models once more.
- **Do not use this for flood warnings.** See point 4. The models were tuned for overall flow, and I did not tune them again for peaks.
- **The records are imperfect.** Of 242 catchments I removed 15 where more water leaves than falls as rain, 7 whose published areas disagree, and 17 with too little test data. Many rivers are dammed, and dam releases are not in the data.
- **The rainfall is measured rainfall.** A real forecast would have to use predicted rain and would do worse.

## How it works

**No river helps predict itself.** The 15 river systems are split into five groups. The models for a group are trained without any river of that group, because catchments in one system can sit inside each other. Donor rivers are used up to 2004, the short gauge runs between 2004 and 2007, and scoring uses 2007 to 2018.

**How far to believe a campaign** is one number between 0 and 1 for each kind of campaign:

```
prediction = (1 - trust) x regional average + trust x water balance model fitted to the measured days
```

It is chosen on other rivers, using predictions from models that never saw them. For August it comes out at 0.42 on average, and for February at 0.12.

**Uncertainty** comes from resampling whole river systems, not single catchments.

| Part | Where |
|---|---|
| Data, checks and exclusions | `src/one_month_gauge/data.py` |
| LSTM | `src/one_month_gauge/lstm.py` |
| GR4J water balance model | `src/one_month_gauge/gr4j.py` |
| How far to believe a campaign | `src/one_month_gauge/trust.py` |
| The planned correction that failed | `src/one_month_gauge/correct.py` |
| Flood scores, and choosing visit days | `src/one_month_gauge/peaks.py` |
| Every choice in one place | `src/one_month_gauge/config.py` |
| Scores behind each number | `results/` |

## Run it

You need [uv](https://docs.astral.sh/uv/). The first command downloads the data (178 MB). Training takes about 1.5 hours on two ordinary CPU cores, and the rest about an hour.

```
git clone https://github.com/abhinav343/one-month-gauge
cd one-month-gauge
uv run pytest
uv run python scripts/train_lstm.py     # 28 models; add 0/2 and 1/2 to split over two terminals
uv run python scripts/evaluate.py       # baselines and the planned correction
uv run python scripts/learn_trust.py    # the partial-belief rule
uv run python scripts/finetune.py       # comparison: fine-tuning the LSTM
uv run python scripts/next_steps.py     # flood peaks and visit days
uv run python scripts/summarise.py
uv run python scripts/figures.py
```

To redraw the figures from the saved scores, run only the last command.

## Earlier work

The question is not new. [Seibert and Beven (2009)](https://doi.org/10.5194/hess-13-883-2009) asked how many flow measurements an ungauged catchment needs, in Sweden and with a simple model. [Staudinger et al. (2025)](https://doi.org/10.5194/hess-29-5005-2025) compared models trained on few days in three German catchments. [Ougahi et al. (2026)](https://doi.org/10.1029/2025WR041194) fine-tuned LSTMs with short records from half of a region's rivers. For India, the [CAMELS-IND paper](https://doi.org/10.5194/essd-17-461-2025) trained an LSTM and tested it on 17 catchments treated as ungauged.

I did not find a study that leaves out whole Indian river systems and compares months for a short campaign, but my search was limited.

**Data:** CAMELS-IND v2.2, Mangukiya et al. (2025), [Zenodo](https://doi.org/10.5281/zenodo.14999580), CC BY 4.0. Flow records come from India-WRIS. **GR4J:** Perrin et al. (2003). **LSTM setup:** after Kratzert et al. (2019).

**Next steps:** use forecast rain, and train a model for floods directly.
