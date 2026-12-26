# One-Month Gauge

Most rivers have no flow gauge. If you could put one on an Indian river for just a month, how much would it help you predict that river for the next ten years? And which month should you pick?

I tested this on 203 catchments in peninsular India. Each was treated as if it had no gauge, given a short one, and scored on the 11 years that followed.

## What I found

**1. Pick August, and believe it only in part.** Thirty days of measurements in August raise the median score by 0.05 (95% range 0.01 to 0.10). Thirty days in February add nothing. Taking the measurements at face value does not help in any month, because they mostly reflect that year's weather.

![Change in score by month](figures/months.png)

**2. Five visits get most of what a month gets.** Five single days spread over the monsoon add 0.03 (0.02 to 0.05). A full year adds 0.07 (0.04 to 0.12).

![Change in score by plan](figures/plans.png)

**3. With no gauge at all, a deep network was not better than simpler models.** An LSTM scored 0.37, gradient-boosted trees 0.40, and a four-parameter water balance model from 2003 0.37. Averaging the three gave 0.42, better than the LSTM alone. With 23 years of its own records, a river reaches about 0.52.

![Scores with and without a gauge](figures/ungauged.png)

The score is the Kling-Gupta efficiency (KGE): 1 is perfect, and always guessing the river's true mean gives -0.41.

## What to be careful about

- **The planned method failed.** I first wrote down a Bayesian correction, and it gave no gain: -0.01 (-0.14 to 0.09). The rule above replaced it after I had seen that. It was learned only on other rivers and earlier years, but it is not a clean test of a plan made in advance. The [design document](docs/design.md) lists every change.
- **It does not help every river.** With August measurements, 62% of rivers got better and 38% got worse. Nearly all the gain is in rivers the models predict badly (0.19, against 0.01 for the rest), and without a gauge you cannot tell which those are.
- **It is about overall flow, not floods.** Peaks were not tested separately.
- **The records are imperfect.** I removed 15 catchments where more water leaves than falls as rain, and days where the flow is impossible for the rain. Many rivers are dammed, and dam releases are not in the data.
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
uv run python scripts/summarise.py
uv run python scripts/figures.py
```

To redraw the figures from the saved scores, run only the last command.

## Earlier work

The question is not new. [Seibert and Beven (2009)](https://doi.org/10.5194/hess-13-883-2009) asked how many flow measurements an ungauged catchment needs, in Sweden and with a simple model. [Staudinger et al. (2025)](https://doi.org/10.5194/hess-29-5005-2025) compared models trained on few days in three German catchments. [Ougahi et al. (2026)](https://doi.org/10.1029/2025WR041194) fine-tuned LSTMs with short records from half of a region's rivers. For India, the [CAMELS-IND paper](https://doi.org/10.5194/essd-17-461-2025) trained an LSTM and tested it on 17 catchments treated as ungauged.

I did not find a study that leaves out whole Indian river systems and compares months for a short campaign, but my search was limited.

**Data:** CAMELS-IND v2.2, Mangukiya et al. (2025), [Zenodo](https://doi.org/10.5281/zenodo.14999580), CC BY 4.0. Flow records come from India-WRIS. **GR4J:** Perrin et al. (2003). **LSTM setup:** after Kratzert et al. (2019).

**Next steps:** test flood peaks, use forecast rain, and choose the visit days while the monsoon is running instead of in advance.
