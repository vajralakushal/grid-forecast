# grid-forecast log

Newest at the bottom. Plain language.

## Nov 11, 2026: kickoff

- Question: can an open pipeline match or beat PJM's own day-ahead demand forecast with calibrated uncertainty, and which model families win at which horizons (ETS through TimesFM, zero-shot vs. trained)?
- Region: PJM, because it covers Chicago (ComEd subregion "CE") and has the most free data.
- Writeup plan: whitepaper built on an SR 11-7-style validation report, then a short blog post, then a Loom.
- Set up the repo: EIA-930 fetcher (PJM demand + PJM day-ahead forecast from 2015; 20 subregions from 2018), Open-Meteo fetcher (actual weather from 2015; 1- and 2-day-ahead weather forecasts from Jan 2024), a data check script, offline tests.
- Key handling: the EIA key lives only in `.env` (gitignored) on Kushal's Mac; later it becomes a GitHub Actions secret. Claude never sees it.
- Claude's sandboxes can't reach EIA or Open-Meteo, so Kushal runs the downloads.
- Deferred: Monte Carlo over weather ensembles (needs a daily collector, since Open-Meteo keeps ensemble members only ~3 days), the ComEd bill page, the static site.
- Next: Kushal runs the fetchers and check_data; then set up dbt models and the first round of models (baselines, ETS/MSTL, LightGBM, Prophet, TimesFM/Chronos zero-shot).

## Nov 11, 2026: data in, harness built, first findings

- Data downloaded on Kushal's Mac: PJM demand + PJM's day-ahead forecast and 20 subregions (2019 onward; EIA's API returned nothing earlier, though EIA's bulk CSVs go back to 2015 if ever needed), actual weather 2015+, 1/2-day-ahead weather forecasts 2024+.
- Data problems found (validation report material): an overflow value of 2,147,480,000 MWh (2^31) in Oct 2021, spikes 2-4x real load in 2019-2020, ~8,800 zero hours for the RECO subregion. `clean.py` flags and screens them; `data/clean/flags.csv` has the counts.
- Big finding: PJM's day-ahead forecast is labeled 1 hour early in EIA-930. Aligned, its MAPE is 2.54% (2025-26); as published it looks like 3.48% with a fake midnight error spike. The benchmark uses the aligned version (the harder bar).
- Even aligned, PJM's forecast runs 2-4% low overnight. Hypothesis to test: round-the-clock data-center load raising overnight demand. Not claimed yet.
- Built the shared backtest harness (issue 10 am ET day before; 24 local hours; harness controls what models see and tests check it), metrics (MAPE, pinball, 80/90% coverage), report, and a weekly-naive model with quantiles: 8.58% MAPE, intervals well calibrated (80.4% / 90.2%).
- Built the daily ensemble collector + GitHub Actions workflow (saves to monthly Releases, not git).
- Repo will be private on GitHub for now.
- Next: models into the harness (ETS/MSTL, LightGBM quantile, Prophet, TimesFM and Chronos zero-shot), then dbt for the cleaning layer.
- Nov 12: ensemble collector verified live from Kushal's Mac. Per city: 72 hours x 82 runs (ECMWF 51 members incl. control + NOAA GEFS 31) = 5,904 rows. All 10 cities: 0.22 MB/day, about 80 MB/year. Open-Meteo labels the models `ecmwf_ifs025_ensemble` and `ncep_gefs025`; the parser now reads names generically.
- Nov 12: first GitHub Actions run failed: Open-Meteo hung for 120 s from the GitHub runner, and the code didn't retry timeouts. Fixed: retries with backoff on timeouts/429/5xx, a failed city no longer kills the run, the workflow tries 3 times 5 minutes apart, and Python is pinned to 3.12 (`.python-version`).
- Nov 12: the GitHub Actions ensemble collector succeeded (4.5 min, so some retries were probably needed). It runs daily at 13:17 UTC and saves to the `ensemble-YYYY-MM` release. The data side is done; next is the modeling phase in a new thread.
- Nov 12: the successful run needed the 5th (last) attempt for 2 cities: Open-Meteo is often slow from GitHub's runners. Added a second pass that retries any failed city after 60 s, plus a test for it.

## Nov 12, 2026: modeling phase starts, first LightGBM

- Harness: models can set `hist_weather = "actual"` to train on observed weather (shown under the d2 forecast column names) for hours more than 7 days before issue, with the d2 forecast after that. Targets always get the d2 forecast. This lets models train on 2019-2023, before weather forecasts exist (Jan 2024). Tests check it. Added a US federal holiday flag to the calendar features.
- LightGBM (mean + 7 quantiles, refit every 30 days, lags/levels built as of each day's cutoff) run both ways, 2025-01 to 2026-11, same hours as everything else:
  - `lgbm` (forecast weather, trains from 2024): MAPE 2.94%. PJM is 2.54%. Beats PJM in July (2.55 vs 3.02) and August (2.97 vs 3.08); loses most in winter (Jan 3.90 vs 2.40).
  - `lgbm_wxact` (actual weather back to 2019): MAPE 3.45%, forecasts 2.7% too low on average. More history hurt: trees can't extrapolate, so old lower load levels drag it down (load growth). Fixing that may change this result.
  - Intervals are much too narrow: 55% coverage for the 80% interval, 71% for the 90% interval (weekly naive: 80/90). Quantile trees fit on their own training data are overconfident.
- Runtime: ~35 min for both run side by side. Too slow, mostly thread overhead (8 models x 24 rows/day, two processes fighting over cores), not training.
- Next: speed fix; predict a ratio to a recent load level instead of raw MWh (for growth); calibrate intervals on out-of-sample errors (conformal); then rerun both ways.
- Nov 12: full report. `reports/` is gitignored (source, figures, PDFs). `uv run python reports/build.py` recomputes every number from data/backtests and writes `reports/out/report_YYYY-MM-DD.pdf`; one living report, dated copies. Needs xelatex (MacTeX) and the matplotlib dev dependency.
- Nov 12: winter diagnosis. On days forecast below -5 C, `lgbm` 3.95% MAPE vs PJM 2.34% (33 days). Its first fits had 1 training day that cold: forecast weather starts Jan 20, 2024, at the tail of a Jan 14-21 cold spell. It under-forecast the Jan 20-22, 2025 cold snap by up to 12.6% (actual peak 144.4 GW, lgbm 122.3, PJM 139.3). `lgbm_wxact` (33 cold training days) scored 3.51% on those days. Other bad winter days are holidays (Dec 24, Jan 1, Presidents' Day): one holiday flag is too coarse.
- Nov 12: speed. Full run of both variants went from ~35 min to 15 min (lgbm 592 s, lgbm_wxact 896 s, in parallel). Fixes: LightGBM n_jobs=1 (fit 31.8 s -> 7.2 s), harness matches timestamp units (pandas 3 makes us, data is ns; each lookup was 152 ms, now 0.1 ms), lag lookups on a recent slice. Forecasts identical to the first run. Training is now most of the time.
- Nov 12: added a user-level `technical-writing` skill (HumanLayer prose guide + no-LLMism rules + number rules) for all writing.

## Nov 15, 2026: six more model families

- New models, all through the harness: `linear` (ridge per hour on degree-hours), `lgbm_linear` (linear leaves), `mstl`, `prophet`, and two pretrained models used zero-shot, Chronos-2 and TimesFM 3.0 (each with and without weather inputs). Harness option `future_from_cutoff` gives sequence models d2 weather for the 15 hours between the 08:00 cutoff and day D (all issued before 10:00, so honest). Metrics score 80% coverage even when q05/q95 are missing (TimesFM has deciles only). `backtest --no-benchmark` for parallel runs.
- Results, 16,207 hours, 2025-01-01 to 2026-11-10 (hours with a weather forecast):
  - `timesfm3` 2.47% MAPE vs PJM 2.54%: first model to beat PJM overall, without training on PJM data (later found to be a statistical tie; see the next entry). 80% coverage 82.4%. After its Aug 2026 release (Sep 1-Nov 10, 1,677 h): 1.89% vs PJM 2.26%, so not explained by leakage, but that's 70 autumn days.
  - `chronos2` 3.08%, `lgbm_linear` 2.93%, `lgbm` 2.94%, `linear` 3.25%, `prophet` 5.87%, `mstl` 6.14%. Without weather the pretrained models score 4.82-4.89%.
  - Winter: PJM 2.38%, `timesfm3` 2.75%, `chronos2` 2.83%, `lgbm` 3.54%. Days below -5 C: PJM 2.34%, `chronos2` 2.50%, `timesfm3` 2.81%, `linear` 3.98%. Extrapolating in temperature (`linear`, `lgbm_linear`) did not fix cold days; the pretrained models did. Jan 20-22, 2025 peak 144.4 GW: `timesfm3` 142.6, PJM 139.3, `lgbm` 122.3.
  - By hour: `timesfm3` wins overnight (1.8% vs PJM up to 3.9%), PJM wins every hour 11:00-23:00.
- `lgbm_linear` quantiles were broken (q05 down to -157,766 MWh; linear leaves are least squares regardless of objective), so it is mean-only now.
- Run time: 8 backtests in parallel in ~18 min; `timesfm3` 818 s, `chronos2` 520 s (CPU, 2 threads each).
- Part 2 report: `uv run python reports/build_models.py` -> `reports/out/models_YYYY-MM-DD.pdf`.
- Next: live daily forecasts this winter (timesfm3, chronos2, lgbm, a fixed average) saved before actuals arrive, as the clean test; better covariates for the pretrained models; drop Prophet and MSTL.

## Nov 15, 2026 (later): is the gap real, peaks, CI, public repo

- Significance (daily MAPE difference vs PJM, Diebold-Mariano with 7-day Newey-West, 7-day block bootstrap): `timesfm3` minus PJM = -0.07 points/day, 95% CI -0.26 to +0.10, p = 0.44. A tie overall. Summer (Jun-Aug) -0.62, p = 0.001; winter (Dec-Feb) +0.37, p = 0.051. `chronos2`, `lgbm`, `linear` are significantly worse than PJM.
- Daily peaks: PJM 1.87% peak-size error, `timesfm3` 2.74%, `lgbm` 3.28%. Peak hour exactly right: `timesfm3` 63.3% of days, PJM 63.0%; within 1 hour: PJM 88.9%, `timesfm3` 84.4%. PJM as published gets the peak hour right on 12.5% of days, more evidence of the 1-hour label shift.
- Harness: holiday types (`cal_hol_major`, `cal_hol_minor`, `cal_hol_near` for Dec 24, Dec 26-31, Friday after Thanksgiving). Experiment running: pretrained models with all 6 weather variables + holiday types (`timesfm3_full`, `chronos2_full`).
- Weather fetch now also asks for humidity, precipitation, snowfall, sea-level pressure (needs `fetch_weather --only forecast --refresh-all`). Open-Meteo docs say GFS 2 m temperature forecasts go back to March 2021: a way to get honest forecast weather for more cold snaps (Winter Storm Elliott, Dec 2022).
- Model libraries moved to a `models` dependency group; the ensemble collector installs only the core (`uv sync --no-default-groups`). Linux gets CPU-only torch (no CUDA downloads in Actions).
- CI (`.github/workflows/ci.yml`) runs the offline tests on every push. README rewritten with results; `scripts/readme_figures.py` draws its figures.
- Repo made public. Data stays EIA + Open-Meteo so anyone can reproduce results.
- Hansen's SPA test (11 candidates vs PJM, daily MAPE, stationary bootstrap, mean block 7 days, 5,000 reps): overall p = 0.229 (no model beats PJM), winter p = 1.000, summer p = 0.001 (best: `timesfm3`). The summer edge survives the correction for searching over models; season picked after looking, x4 seasons still 0.004.
- Added MIT license.

## Dec 2, 2026: audit, high-load-day alerts, combining models

- Independent audit of the evaluation setup. Leakage controls, metric formulas, DM, block bootstrap, and SPA all check out, and the headline numbers reproduce. Found:
  - DST bug in `issue_times`/`target_hours`: the day after spring-forward was never forecast and spring-forward day was forecast twice (48 duplicate rows per backtest); 23/25-hour days got the wrong hours. Fixed, with a test.
  - `screen()` filled the first 3 hours of long gaps using values from after the gap (8 scored PJM hours were interpolated). Now fills only gaps of 3 hours or less, with a test.
  - README says TimesFM ties PJM (SPA p = 0.23, 11 candidates); the report says `timesfm3_full` beats PJM (SPA p = 0.016, 13 candidates, conservative bound 0.073). `timesfm3_full` was designed after seeing this test period, so the report now calls the win provisional. README still to update after the rerun.
  - The Sep-Nov window a year earlier (2025) is a stronger leakage check: TimesFM does relatively better after its release, not worse.
- High-load-day alerts (report Part 2, new section). Event: the day's peak reaches the 90th percentile of daily peaks over the 365 days ending D-2; 84 of 678 days. Alert when the forecast peak reaches the threshold. PJM: ROC AUC 0.991, PR AUC 0.946, 69 caught, 15 missed, 5 false alarms. `timesfm3_full`: 0.986, 0.905, 65 / 19 / 13. AUC difference -0.006 (95% CI -0.012 to +0.001). ROC AUC is near 1 for every weather model because most days are easy; PR AUC separates them more.
- Combination test: per-hour non-negative least-squares weights fitted on 2025, scored on 2026. All 7 of our weather models: 2.04% vs PJM 2.63% (p < 0.001). Without TimesFM (may have seen 2026 in pretraining): 2.36% vs 2.63%, p = 0.041. The model list was picked after seeing results, so the live winter is the real test. New report section on how to beat PJM.
- Reran the non-pretrained backtests with both fixes. HuggingFace models (TimesFM, Chronos-2) kept from Nov 15 to save time; loaders drop their duplicate DST rows, and the shared-hours rule drops the days where old and new files disagree. Shared hours: 16,190 (16,169 with a weather forecast). `lgbm` 2.94% -> 2.89%, `prophet` 5.87% -> 5.85%; PJM 2.54% and `timesfm3` 2.47% unchanged. Prophet's "Importing plotly failed" message is silenced (plotly is optional and unused).
- Report numbers can no longer go stale silently. Three pieces:
  - Run records: every `gridfc.backtest` run writes `data/backtests/<name>.meta.json` and appends to `runs.jsonl`: time, git commit (+ uncommitted edits flag), rows, seconds, and fingerprints of the code (harness + the model's source file) and of the cleaned data.
  - Provenance check: both report builds compare each backtest's fingerprints with today's code and data and print a table (appendix of each PDF): current / code changed / data changed / no record. `--strict` fails the build unless all are current. All 15 backtests show "no record" until rerun.
  - Typed-in numbers: the build refuses to compile if a decimal in the report text is neither computed (`\V{key}`) nor marked `\fixed{...}` (versions, settings, worked examples, dated measurements). The check found 31 lines; the data-derived ones are now computed (monthly ranges, hour-of-day errors, cold-snap temperatures, LightGBM settings) and reproduce the old text, except the cold-snap under-forecast (12.6% -> 15.4% after the rerun) and Prophet's December bias (+9.06% -> +9.01%).
  - Each PDF in `reports/out/` now has a `.numbers.json` beside it, so two report versions can be diffed number by number.

## Dec 2, 2026 (later): results page and live forecasts

- `site/`: standalone Astro results page in kushalvajrala.com's design (Literata, ink only, its layout, fonts, and footer seal copied over). Charts are SVG drawn at build time in ink and gray, since the site's night mode inverts colors. Every number comes from `site/src/data/results.json`, written by `scripts/site_data.py` with the README's scoring rule; it matches the README (PJM 2.55%, `timesfm3` 2.47%, `timesfm3_full` 2.34%, `lgbm` 2.89%).
- `gridfc.live`: tomorrow's forecast with the backtest's rules for one issue time (demand to issue - 2 h or the last published hour, d2 weather only, fit before every run). Refuses to run if any target hour lacks a d2 weather forecast, and never overwrites a saved day. `fetch_weather --live` fetches d2 forecasts 2 days ahead (for tomorrow that is yesterday's run, the backtest's definition). Tests check live = `run_backtest` for a past day; on real data for Nov 9, 2026, `linear` and `weekly_naive` match exactly and `lgbm` differs by up to 1,024 MWh because live refits daily instead of every 30 days.
- `.github/workflows/live-forecast.yml`: 13:05 UTC daily, caches `data/raw`, commits `forecasts/` to a `forecasts` branch, scores past days. Pretrained models are left out until the HuggingFace token is sorted.
- First live run (Dec 2, 14:30 ET, so marked late): forecast for Dec 3 from `lgbm`, `linear`, `weekly_naive`, peak 100.5 / 103.5 / 99.9 GW. Open-Meteo returns 2-day-ahead values for all 24 hours of tomorrow, as `fetch_weather --live` assumed. Demand was published through 13:00 ET, so the cutoff was the full issue - 2 h. EIA's subregion download was very slow (over 15 minutes for one year); the workflow now downloads subregions only when the cache lacks them, since they only set the weather weights.
- Repo cleanup for the public version: one report, `docs/report.pdf` (Parts 1 and 2 joined, 41 pages); `CLAUDE.md`, `forecasts/` (own branch), and `site/public/` (kushalvajrala.com's fonts and scripts) are now gitignored. Report fixes: p-values below 0.001 print as "< 0.001" instead of 0.000, the tests table no longer overlaps, and the combination CIs show 3 decimals.

## Dec 2, 2026 (later): honest framing pass

- Checked every "beats PJM" claim for a caveat. The results page already had one. Added: README and report now say the live test is the clean check and that TimesFM joins the live job once it can download its weights (it runs `lgbm`, `linear`, `weekly_naive` today); the report's summary bullet on combining models now says the model list was picked after seeing results; the Nov 15 "first model to beat PJM" line points to the later tie.
- Rebuilt both report parts and joined them into `docs/report.pdf` with Ghostscript.
