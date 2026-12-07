Small benchmark result files, one folder per run: `<benchmark>/<date>_<short sha>_<gpu>/`.

- `run.json`: benchmark, model, commit, GPU, settings, and start/end time of the run.
- `leaderboard.csv`: TabArena's own leaderboard with both SDM settings and the upstream methods.
- `<setting>/method_results_per_split.csv`: per-split results in TabArena's schema, see `benchmark/tabular/tabarena/evaluate.py`.
- `<setting>/runs.csv`: one row per dataset with the run status and timing.
