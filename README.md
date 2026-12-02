# grid-forecast

[![ci](https://github.com/vajralakushal/grid-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/vajralakushal/grid-forecast/actions/workflows/ci.yml)

Day-ahead electricity demand forecasts for **PJM**, the largest US grid operator (all or parts of 13 states plus DC, including Chicago), tested against PJM's own published forecast on 677 days, using only free public data.

## Result

A pretrained time-series model, **Google's TimesFM 3.0, used zero-shot** (not fine-tuned on PJM data; its pretraining corpus is not public) and given 2-day-ahead weather forecasts, **matches PJM's own day-ahead forecast**. With more weather variables and holiday types it scores lower than PJM, but that version was designed after seeing these results, so the win is provisional until it is tested on new data.

| Jan 2025 to Nov 2026, 16,169 hours | MAPE | daily peak error | 80% interval coverage |
|---|---|---|---|
| PJM's own forecast | 2.55% | **1.87%** | n/a (not published) |
| TimesFM 3, zero-shot, 6 weather variables + holiday types (`timesfm3_full`) | **2.34%** | 2.72% | 83.6% |
| TimesFM 3, zero-shot, temperature + one holiday flag (`timesfm3`) | 2.47% | 2.74% | 82.4% |
| LightGBM, trained on our data | 2.89% | 3.27% | 54.6% |
| Copy last week (baseline) | 8.58% | 9.22% | 80.4% |

- **`timesfm3` ties PJM overall.** The 95% interval for its daily MAPE minus PJM's is −0.26 to +0.10 points (Diebold–Mariano p = 0.43). It is better in summer (June–August, by 0.62 points a day, p = 0.001) and worse in winter (December–February, by 0.37 points, p = 0.051).
- **`timesfm3_full` beats PJM by 0.20 points a day** (95% interval −0.38 to −0.04, p = 0.022). Hansen's SPA test, which corrects for picking the best of 13 models, gives p = 0.016, but its conservative bound is 0.075. SPA does not correct for the inputs we tried before settling on `timesfm3_full`, so a live test is the real check. TimesFM joins the live job (below) once it can download the model weights.
- **PJM forecasts the daily peak better**, at 1.87% error vs. 2.72% for `timesfm3_full`, and wins on holidays (2.72% vs. 3.87%).
- **No sign of training-data leakage:** on the 70 days after TimesFM 3's release, which cannot be in its training data, `timesfm3_full` scores 1.82% vs. PJM's 2.26%. On the same window a year earlier (Sep 1 to Nov 10, 2025), it tied PJM (2.11% vs. 2.12%), so its edge grew after the release instead of shrinking.

The full write-up is [`docs/report.pdf`](docs/report.pdf) (41 pages). Part 1 covers the data, the cleaning, the test rules, and LightGBM. Part 2 covers every model family, the significance tests, high-load-day alerts, and how PJM's forecast could be beaten.

![MAPE by month for PJM, TimesFM 3, and LightGBM](docs/img/by_month.png)

## How the test works

Every model makes the forecast PJM makes. At **10:00 Eastern on day D-1**, it forecasts **each hour of day D** (14 to 37 hours ahead). The backtest replays this for every day from January 1, 2025, and enforces three rules in one shared harness (`src/gridfc/harness.py`):

1. **Demand only up to 08:00 on D-1.** Meter data arrives with a delay, so the last two hours before the forecast are hidden.
2. **Weather only from forecasts made about 2 days ahead.** Actual weather is never a model input, because nobody knows tomorrow's actual temperature at 10 am. `harness.allowed_features()` enforces this, and tests check it.
3. **Training only on data from before each forecast.** Models retrain as the replay moves forward. Training LightGBM on all data and scoring it on the same hours gave 1.36% MAPE instead of 2.94% (Nov 12 run), which shows how much a leaky test flatters a model.

PJM's forecast as published in EIA-930 is labeled one hour early (it scores 3.49% as published, 2.55% shifted). The benchmark uses the shifted, harder-to-beat version.

## Where PJM still wins

On cold snaps and holidays. During the January 2025 cold snap, load peaked at 144.4 GW. TimesFM forecast 142.6 GW (`timesfm3_full` 141.6 GW), PJM 139.3 GW, and LightGBM 122.9 GW. LightGBM fails because trees cannot forecast past the coldest day in their training data.

![Forecasts during the January 2025 cold snap](docs/img/cold_snap.png)

## High-load days as a yes/no forecast

Many users of a day-ahead forecast only need to know whether tomorrow will be a high-load day. Counting a day as high-load when its peak reaches the 90th percentile of daily peaks over the previous year (84 of 677 days), and alerting when the forecast peak reaches that threshold:

| | ROC AUC | PR AUC | caught | missed | false alarms |
|---|---|---|---|---|---|
| PJM's own forecast | 0.991 | 0.946 | 69 | 15 | 5 |
| `timesfm3_full` | 0.986 | 0.905 | 65 | 19 | 13 |

PJM is the better classifier. ROC AUC is near 1 for every model with weather inputs because most days are mild and easy to call; precision-recall AUC, which ignores those easy days, separates the models more. The report has the ROC and precision-recall curves and confusion matrices for every model.

## Combining models

Our models win at different hours (TimesFM overnight, PJM in the afternoon and evening), so a combination can use each where it is best. Per-hour weights fitted on 2025 only and scored on the 313 days of 2026 give 2.04% MAPE against PJM's 2.63%. Without the TimesFM models, which may have seen 2026 data in pretraining, the combination scores 2.36% (p = 0.041). The list of models was chosen after seeing results, so the live forecast is the real test.

## Live forecasts

Every morning at 13:05 UTC (before PJM's 10:00 Eastern issue time), a GitHub Action (`.github/workflows/live-forecast.yml`) downloads the latest demand and 2-day-ahead weather forecasts, makes tomorrow's forecast with `lgbm`, `linear`, and `weekly_naive`, and commits it to the [`forecasts`](https://github.com/vajralakushal/grid-forecast/tree/forecasts) branch, so each forecast is timestamped before the actual load exists. It also scores past days once EIA publishes their load (`forecasts/scores.csv`). `gridfc.live` applies the backtest's rules to a single day, and a test checks it gives the same forecast as the backtest. The pretrained models will join once the job downloads their weights.

## Models

All run through the same harness, on the same hours.

| Model | Family | MAPE |
|---|---|---|
| `timesfm3_full` | Google TimesFM 3.0, pretrained, zero-shot, 6 weather variables + holiday types | 2.34% |
| `timesfm3` | Google TimesFM 3.0, pretrained, zero-shot, temperature + holiday flag | 2.47% |
| `lgbm` | LightGBM, 7 quantiles + mean, retrained every 30 days | 2.89% |
| `lgbm_linear` | LightGBM with a linear model in each leaf | 2.98% |
| `chronos2` | Amazon Chronos-2, pretrained, zero-shot, with weather | 3.08% |
| `linear` | Ridge regression per hour on heating and cooling degree-hours | 3.26% |
| `timesfm3_uni`, `chronos2_uni` | The pretrained models without weather inputs | 4.83%, 4.89% |
| `prophet` | Prophet with degree-hour regressors | 5.86% |
| `mstl` | Seasonal decomposition + exponential smoothing, no weather | 6.14% |
| `weekly_naive` | Same hour last week | 8.58% |

Weather inputs matter more than the choice of model. Without them, the pretrained models score about 4.8–4.9%.

## Data

All free and public, so anyone can reproduce every number.

| Source | What | Since | Key |
|---|---|---|---|
| [EIA-930](https://www.eia.gov/opendata/) (EIA API v2) | PJM hourly demand, PJM's day-ahead forecast, 20 subregions | 2019 | free API key |
| [Open-Meteo](https://open-meteo.com/) Previous Runs API | 1- and 2-day-ahead weather forecasts, 10 PJM cities | Jan 2024 | none |
| Open-Meteo Archive (ERA5) | Observed weather, for exploration only | 2015 | none |

Weather is averaged across 10 cities, weighted by each subregion's load. A GitHub Action also saves the daily ECMWF and NOAA ensemble weather forecasts to monthly Releases (`ensemble-YYYY-MM`).

## Reproduce

Needs [uv](https://docs.astral.sh/uv/) and a free [EIA API key](https://www.eia.gov/opendata/register.php). Tested on macOS (Apple silicon, 10 cores) and Ubuntu (CI).

```bash
cp .env.example .env                    # paste your EIA key into .env
uv sync                                 # installs everything, including CPU torch
uv run python -m gridfc.fetch_eia       # ~5-15 min the first time
uv run python -m gridfc.fetch_weather   # ~5 min
uv run python -m gridfc.clean           # screen bad values -> data/clean/
uv run python -m gridfc.backtest --model all          # every model + PJM benchmark
uv run python -m gridfc.report          # comparison table on common hours
uv run python scripts/readme_figures.py # the figures above
uv run pytest                           # offline tests, no data needed
```

`backtest --model all` runs every model one after another, which takes a few hours. To run them in parallel, start one process per model with `--model NAME --no-benchmark`. All 8 newer models took about 18 minutes side by side on a 10-core Mac. The pretrained models download their weights from Hugging Face on first use, and run on CPU.

Data lands in `data/` (gitignored). Numbers will shift slightly with later EIA revisions and a longer test period.

## Layout

```
src/gridfc/
  fetch_eia.py, fetch_weather.py, collect_ensemble.py   downloads
  clean.py                  screening, PJM forecast alignment, weather weighting
  harness.py                the backtest rules every model goes through
  metrics.py                MAPE, pinball, coverage, peak metrics, significance tests
  models/                   baselines, gbm, linear, stats, prophet_model, pretrained
  backtest.py, report.py    run models, compare on common hours
  provenance.py             run records, so reports flag results made with older code or data
  live.py                   tomorrow's forecast with the backtest's rules; scoring
scripts/                    README figures, numbers for the results page
site/                       results page (Astro), for kushalvajrala.com
docs/report.pdf             the full report
tests/                      offline tests (fake data, stand-in models)
```

## Tests

34 offline tests run on every push (CI badge above). They check, among other things:

- No model ever sees demand after the cutoff, observed weather, or PJM's forecast.
- Forecast features are identical whether or not future data exists.
- The linear model forecasts higher load for a day colder than any training day.
- Quantile columns map correctly from each pretrained model.
- The significance tests (Diebold–Mariano, bootstrap, SPA) detect a known gap and ignore pure noise.
- ROC AUC and precision-recall AUC match a brute-force count and scikit-learn; the alert threshold never uses the day being forecast.
- Each day gets one forecast, with 23 and 25 hours on daylight-saving days.
- The live forecast matches the backtest's forecast for the same day.

## Limitations

- **One test period, many models.** Picking the best of many models on the same hours flatters the winner. The live forecast, saved before the actual load arrives, is the clean test; it started in December 2026.
- **The pretrained models' training data is unknown.** The post-release check argues against leakage, but it covers only 70 autumn days.
- **One weather average for all of PJM.** PJM uses many weather stations per zone. Per-zone weather is the most likely next gain.
- **TimesFM 3.0 weights are licensed for non-commercial use only.** Chronos-2 is Apache 2.0.

## Next

- Publish the live forecasts and their scores on the results page as they come in.
- Add the pretrained models to the live forecast.
- More weather inputs (humidity, precipitation, snowfall, pressure) and holiday types for the pretrained models.
- Training forecast-weather models on NOAA GFS forecasts back to 2021, to cover more cold snaps.

## License

Code: MIT (see `LICENSE`). Data and model weights keep their own terms (see Credits).

## Credits

Demand data from the U.S. Energy Information Administration (EIA-930). Weather data from [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Models: [TimesFM](https://github.com/google-research/timesfm) (Google Research), [Chronos](https://github.com/amazon-science/chronos-forecasting) (Amazon), [LightGBM](https://github.com/microsoft/LightGBM), [statsforecast](https://github.com/Nixtla/statsforecast), [Prophet](https://github.com/facebook/prophet).
