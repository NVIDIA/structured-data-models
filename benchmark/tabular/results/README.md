Small benchmark result files.

- One folder per run: `<benchmark>/<model>/<date>_<short sha>_<gpu>/`, e.g. `tabarena/kumotabular-large/2026-12-07_2285ec9d9_rtx-pro-6000/`. Add `-2`, `-3`, ... for another run with the same name.
- `run.json` holds the benchmark, model, commit, GPU, settings, start/end and dataset count, plus an optional note.
- `leaderboard.csv`, when present, is the benchmark's own leaderboard with the SDM settings and the upstream methods.
- `<setting>/results_per_split.csv` holds one row per dataset split with metric error and train/predict time.
  - TabArena runs use TabArena's schema, see `benchmark/tabular/tabarena/evaluate.py`.
  - BeyondArena runs use the run script's summary columns.
- `<setting>/runs.csv` holds one row per dataset with status, wall time and peak memory.
