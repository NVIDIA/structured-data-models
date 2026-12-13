# TabArena, outer protocol, RTX PRO 6000 on AWS (2026-12-13): SDM FP8 query-scale arms

Extension of the 2026-12-12 run (same code, protocol and hardware). Ten new SDM arms: `--attention-backend fp8_query_scale` (reuses the query scale computed at fit time), eager and compiled (`--compile`), for KumoTabular-Large, KumoTabular-Medium, KumoTabular-Small, TabFM and TabICLv2.

- **Code:** NVIDIA/structured-data-models main at b67217e3c, unpatched, `python -m benchmark.tabular.tabarena.main`.
- **Protocol:** TabArena outer (one fit per split, no bagging), 51 datasets, 816 splits per arm, default config, one RTX PRO 6000 (AWS g7e) per job. All 10 arms finished all 816 splits. 0 splits are timing-unreliable (no thermal counter moved).
- **Host memory:** TabFM jobs on the largest datasets ran on g7e.12xlarge using one GPU (same GPU): SDM-TabFM-fp8qs on 12xlarge (5 datasets); SDMC-TabFM-fp8qs on 12xlarge (5 datasets).
- **Scoring:** Elo anchor RealMLP_GPU = 1000, imputation from RealMLP_GPU, own results only, together with all other own methods (73 methods in total).

## Files

- `results_per_split.csv`: per-split results of the 10 new arms, same columns as the 2026-12-12 run's file.
- `hardware_per_split.csv`: instance type, GPU temperature, clocks, thermal counters and reliability flag per split (instance ids anonymised).
- `tabarena_leaderboard.csv`, `leaderboard_website.csv`, `leaderboard.tex`, `method_info.csv`, `pareto_front_points.csv`, `winrate_matrix.csv`: scoring of all 73 own methods (the 2026-12-12 per-split results plus the 10 new arms).
- `sdm_arm_status.csv`: datasets and splits finished per SDM arm.
- `run.json`: run metadata.
