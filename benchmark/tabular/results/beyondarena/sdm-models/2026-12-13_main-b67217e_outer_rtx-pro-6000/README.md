# BeyondArena, outer protocol, RTX PRO 6000 on AWS (2026-12-13): SDM models

Every row of every leaderboard, plot and table in this folder is a model we ran ourselves on one RTX PRO 6000 (AWS g7e), with the same protocol. There are no hosted results.

## Setup

- **Benchmark:** BeyondArena, core subset: 142 datasets, 507 splits.
- **Protocol:** outer, meaning one fit on all training rows per split, with no bagging (the official BeyondArena submissions used 8-fold bagging with refit). Default config of each model only.
- **Hardware:** one NVIDIA RTX PRO 6000 Blackwell Server Edition per job, on AWS g7e. Mostly g7e.8xlarge; the largest TabFM datasets ran on g7e.12xlarge or g7e.24xlarge (more host memory, still one GPU). Spot instances where available, on-demand as fallback.
- **GPU health:** instances whose thermal-slowdown counters were non-zero at boot took no work, and a non-zero counter after or during a job would have marked its timings unreliable. None did, so no split is excluded from the time statistics.
- **Elo anchor:** "TabICLv2 (16-bit)" is pinned to Elo 1000. Elo is computed among the 35 arms listed here only, so values are not comparable with the BeyondArena website. Elo anchors and imputation come only from our own runs.
- **Imputation:** a split an arm could not finish is imputed from the anchor arm. The model name carries "[x% IMPUTED]" in the website-format file, where x is the share of datasets with at least one imputed split (the per-split flag is the `imputed` column of `results_per_split.csv`). Only TabFM arms are imputed.
- **Plot names:** the PDF plots keep the model names without parentheses or commas (for example "KumoTabular-Large FP8 compiled"). All CSV and HTML files use the display names.

## SDM models

- **Code:** NVIDIA/structured-data-models main at b67217e3c, unpatched, run with `python -m benchmark.tabular.beyondarena.main`.
- **Models:** KumoTabular-Large, KumoTabular-Medium, KumoTabular-Small, TabFM and TabICLv2.
- **Arms:** each model with 16-bit attention, FP8, FP8 query-scale and INT8, each of the three 8-bit variants also compiled. 7 arms per model, 35 in total.
- **Compile:** `--compile` warms up on synthetic data before the timed region and then forbids recompiles, so compile time is not part of train or predict time.
- **Batch size:** the default; a job that ran out of GPU memory was rerun once with `--batch_size 5000`.

## Context caps

Official BeyondArena settings were read from autogluon/tabarena main at ec893f436 on 2026-12-13. We pass the matching `--max_context_size` where one exists. There is no equivalent flag for the official TabICLv2 settings, which are recorded as known differences.

- **KumoTabular (Large, Medium, Small):** official cap is 200,000 context rows. We passed 200,000. It applied to the 16 datasets with more than 200,000 training rows (amex_non_iid_1m, climate_model_weather_forecasting_1m, consumer_complaints_1m, cooking_time_1m, covertype, delivery_eta_1m, electric_motor_temperature_prediction, home_credit_default_risk, home_credit_default_stability_1m, ieee_fraud_detection, lending_club_1m, maps_router_eta_1m, mercari_price_suggestion_1m, porto_seguro, rossmann_store_sales, sepsis_prediction_1m). One case did not fit: Large on maps_router_eta_1m ran out of GPU memory at 200,000 on all arms, so it uses 140,000 for all arms (our choice, the largest value tried that fit).
- **TabICLv2:** the official wrapper has no row cap (it uses one estimator at 700,000 rows or more and a size-based batch size, neither of which we can set). We passed none, except two 1M-row datasets that ran out of GPU memory: home_credit_default_stability_1m with 200,000 and maps_router_eta_1m with 100,000 rows (our choices, the largest tried that fit).
- **TabFM:** the official run only covered tables of up to 100,000 rows, using a cell-budget rule (about 15.2M cells). We apply the same rule per dataset (cap, then the dataset's largest training set): amex_non_iid_1m 76,706 of 1,000,350; climate_model_weather_forecasting_1m 139,338 of 1,000,000; delivery_eta_1m 64,905 of 1,000,000; cooking_time_1m 74,087 of 1,000,000; consumer_complaints_1m 133,227 of 1,000,000; mercari_price_suggestion_1m 116,829 of 1,000,000; maps_router_eta_1m 15,233 of 1,000,000; home_credit_default_stability_1m 21,094 of 1,000,000; electric_motor_temperature_prediction 139,338 of 968,996; lending_club_1m 54,632 of 814,751; covertype 75,000 of 482,741; ieee_fraud_detection 34,206 of 417,559; home_credit_default_risk 30,134 of 205,004; homesite_quote_conversion 49,960 of 173,835; acquire_valued_shoppers_challenge 126,565 of 140,701; santander_customer_transaction_predictio 25,313 of 133,333; kickstarter 73,727 of 131,836; allstate_claims_severity 116,829 of 125,544; pva_revenue_prediction_kddcup98 8,442 of 96,063; sf_permit_time 31,641 of 90,784; wids_diabetes_mellitus 62,501 of 84,905; labour_inspection_compliance 30,375 of 42,422. covertype needed a lower cap than the rule gives (our choice): 300,000 rows ran out of GPU memory in predict, 150,000 was killed for host memory on the smaller machine and not retried on a larger one, 75,000 fit. Provenance caveat: for TabFM INT8 compiled on covertype (3 splits) the job record in `hardware_per_split.csv` has no launch flag and a non-zero exit code (the record of a failed GPU-out-of-memory attempt), so the cap is not recorded for those results. Their train time (about 1,145 s) and error match the INT8 arm that ran with the 75,000 cap to within 0.3 percent, and an uncapped or 300,000-row run could not have finished predict, so we believe they used 75,000, but the record does not prove it.
- **Known differences from the official submissions:** bagging versus single fit, 16-hour time limits versus none, different hardware, and the TabICLv2 settings above.

## Failures and imputation (TabFM only)

- **More than 10 classes (unsupported by TabFM):** asp_potassco_classification, ljubljana_primary_tumor and micro_mass are not run for TabFM and are imputed.
- **GPU out of memory at the cap:** porto_seguro, rossmann_store_sales and sepsis_prediction_1m, on most arms. Each failed twice quickly, including the retry at batch size 5,000, and was not retried at a lower cap. Imputed for the splits missing.
- **Host memory exhausted:** TabFM 16-bit on mercari_price_suggestion_1m (twice on g7e.12xlarge, not retried on a larger machine). TabFM FP8, FP8 query-scale and INT8 on sepsis_prediction_1m also failed on a g7e.24xlarge.
- **Recovered on a g7e.24xlarge:** TabFM 16-bit on amex_non_iid_1m and consumer_complaints_1m, after host-memory failures on g7e.12xlarge.
- `sdm_arm_status.csv` lists every arm with its splits finished and the cause of each gap.

## Run notes

- A worker's disk filled up on one instance and the worker process crashed. The instance kept running idle for about 8 hours because idle shutdown only watched a live worker, and it held claims on three jobs that had to be released.
- Cloud login expired once and stopped the launcher; workers kept running and the launcher was restarted.
- A process cleanup on the launch machine killed our launcher once early on; we renamed our scripts and it did not recur.

## Files

- `leaderboard_website.csv`, `tabarena_leaderboard.csv`, `leaderboard_own_arms.csv` and `.png` (with splits done and total), `leaderboard.tex`: leaderboards among our 35 arms only.
- `sdm_arm_status.csv`: datasets and splits finished per arm, with causes.
- `pareto_front_*.pdf` / `*.html`, `winrate_*`, `tuning-impact-elo*.pdf`: Elo, improvability and win-rate plots.
- `results_per_split.csv`: the per-split results the leaderboard was scored from.
- `speedup_8bit_vs_16bit.csv`: each 8-bit arm against the same model's 16-bit arm on common splits, median seconds per 1,000 rows and summed time, train and predict separately.
- `speedup_vs_dataset_size.png`, `speedup_per_dataset.csv`, `elo_vs_time_all_arms.png`, `elo_vs_time_compact.png`, `arm_summary.csv`: speedup against dataset size, Elo against time, and per-arm time and error summaries.
- `method_info.csv`, `pareto_front_points.csv`: supporting tables.
