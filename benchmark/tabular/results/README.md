Small benchmark result files.

- One folder per run: `<benchmark>/<model>/<date>_<short sha>_<gpu>/`, e.g. `tabarena/kumotabular-large/2026-12-07_2285ec9d9_rtx-pro-6000/`. Add `-2`, `-3`, ... for another run with the same name.
- `run.json` holds structured fields only: benchmark, model, commit, GPU, settings, start/end, dataset count, 8-bit coverage, command, harness versions and environment (`null` when unknown).
- `leaderboard.csv`, when present, is the benchmark's own leaderboard with the SDM settings and the upstream methods.
- `<setting>/results_per_split.csv` holds one row per dataset split with metric error and train/predict time.
  - TabArena runs use TabArena's schema, see `benchmark/tabular/tabarena/evaluate.py`.
  - BeyondArena runs use the run script's summary columns.
- `<setting>/runs.csv` holds one row per dataset with status, wall time and peak memory.
- TALENT runs have no `runs.csv`. `<setting>/results_per_dataset.csv` holds one row per dataset (seed-averaged loss and its std, fit and predict time, attention backend used) and `<setting>/leaderboard.csv` holds the average ranks against TALENT's published methods.
- Synthetic runs live under `synthetic/<model>/<date>_<short sha>_<gpu>/` with a `run.json` (grid definition and timing method), `runtime_grid.csv` (one row per shape and setting: fit and predict seconds, peak GPU memory, probability difference and argmax agreement against 16-bit) and optional older sweeps.
- Kernel microbenchmarks live under `benchmark/kernels/results/<kernel>/<date>_<short sha>_<gpu>/` with a `run.json` and the raw CSV/JSON numbers, e.g. `int8-split-kv/`.
- Runs from the Dec 4 H100 and RTX 5080 release benchmarks use the bundle summary columns for TabArena too (`task,dataset,fold,repeat,metric_error,...`). Their `leaderboard.csv` sits at run level when both settings share one file, otherwise per setting.
- ScoringBench runs (`--lite`, 2 folds) use the harness's own per-split columns (CRPS, RMSE, R2, coverage, fit/predict time) in `results_per_split.csv`, and `runs.csv` has per-dataset status and wall time (derived from result file times); datasets that failed to load are listed under `excluded_datasets` in `run.json`.
- `tabarena/reference-models/<date>_tabarena-<harness sha>-outer_<gpu>/` holds TabArena results for non-SDM models re-run with the outer protocol (one fit per split, no bagging) on AWS g7e.8xlarge. It has its own `README.md` (setup, models, failures, time sources), `results_per_split.csv`, the leaderboards and Pareto plots; instance ids in `hardware_per_split.csv` and `variance_check.csv` are anonymised.
- `tabarena/sdm-models/<date>_main-<sha>_outer_<gpu>/` holds TabArena results for the SDM models (KumoTabular-Large/Medium/Small, TabFM, TabICLv2; 16-bit, FP8, INT8 and compiled arms) together with the non-SDM reference models, same outer protocol on AWS g7e.8xlarge. It has its own `README.md`, `results_per_split.csv`, the leaderboards, `sdm_arm_status.csv` and an anonymised `hardware_per_split.csv`.
- `tabarena/sdm-models/<date>_main-<sha>_outer_<gpu>_fp8qs/` extends the run of the same name without the suffix with 10 FP8 query-scale arms (eager and compiled, five SDM models). It holds only the new arms' `results_per_split.csv` and anonymised `hardware_per_split.csv`, plus the leaderboards of all 73 own methods and `sdm_arm_status.csv`.
