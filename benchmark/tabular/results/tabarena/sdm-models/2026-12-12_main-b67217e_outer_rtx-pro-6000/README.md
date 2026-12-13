# TabArena, outer protocol, RTX PRO 6000 on AWS (2026-12-12): SDM models and reference models

Every row of every leaderboard, plot and table in this folder is a model we ran ourselves on one RTX PRO 6000 (AWS g7e), with the same protocol. There are no hosted results.

## Setup

- **Benchmark:** TabArena, 51 datasets, 816 splits, scored with tabarena 54351ca.
- **Protocol:** outer, meaning one fit on all training rows per split, with no bagging. Default config of each model only.
- **Hardware:** one NVIDIA RTX PRO 6000 Blackwell Server Edition per job (RTX PRO 6000 (AWS g7e) in the Hardware column). Spot instances where available, on-demand as fallback. `hardware_per_split.csv` has per-split GPU health; instance ids are anonymised.
- **GPU health:** instances whose thermal-slowdown counters were non-zero at boot took no work, and a non-zero counter after or during a job would mark its results unreliable. 0 SDM and TabH2O/SAP-RPT-OSS splits are unreliable.
- **Elo anchor:** RealMLP_GPU, one of our own models, is pinned to Elo 1000. TabArena's default anchor, RandomForest, is a hosted CPU model and is not used. Elo values are therefore not comparable with the TabArena website.
- **Imputation:** a split a model could not finish is imputed from RealMLP_GPU (our own model), and the model name carries "[x% IMPUTED]". Imputed models here are marked in the model name with their exact share (FTFM, FirePFN, LimiX, TabDPT_GPU, TabICL_GPU, Nori-30M, OrionMSP, TabFM (16-bit) and TabFM (INT8)). No hosted model is used for imputation.

## SDM models

- **Code:** NVIDIA/structured-data-models main at b67217e3c, unpatched, run with `python -m benchmark.tabular.tabarena.main`.
- **Models:** KumoTabular-Large, KumoTabular-Medium, KumoTabular-Small, TabFM and TabICLv2.
- **Arms:** each model with 16-bit attention, FP8 (`--attention-backend fp8`) and INT8 (`--attention-backend sage`), each also compiled (`--compile`) for FP8 and INT8. That is 25 arms. 8-bit attention is only used when a dataset has at least 4096 context rows (as in the code); smaller datasets run the 16-bit path in every arm.
- **Names:** "KumoTabular-Large (FP8, compiled)" and so on.
- **Compile:** `--compile` warms up on synthetic data before the timed region and then forbids recompiles. The compile time is therefore not part of train or predict time, and the harness does not report it separately.
- **Batch size:** the default; a job that ran out of GPU memory would be rerun once with `--batch_size 5000`.
- **Host memory:** TabFM on the largest datasets needs more host memory than a g7e.8xlarge (256 GB). Those jobs were rerun on a larger g7e size, using one GPU only (same GPU): SDM-TabFM-16bit on 12xlarge (3 datasets); SDM-TabFM-16bit on 24xlarge (1 datasets); SDM-TabFM-fp8 on 12xlarge (2 datasets); SDM-TabFM-int8 on 12xlarge (1 datasets); SDMC-TabFM-fp8 on 12xlarge (3 datasets); SDMC-TabFM-int8 on 12xlarge (2 datasets). Run on the larger size for host memory; same GPU.
- **Failed on host memory:** TabFM (16-bit): 1 datasets failed: host memory > 512 GB; no 1 TB capacity; TabFM (INT8): 1 datasets failed: host memory > 512 GB; no 1 TB capacity. These jobs needed more than 512 GB of host memory and no 1 TB g7e capacity was available (the g7e.24xlarge attempt for TabFM 16-bit on GiveMeSomeCredit also failed; the TabFM INT8 customer_satisfaction_in_airline job was stopped at the 18:00 PT cutoff). Their splits are imputed from RealMLP_GPU like any other failed split, so those two arms show an imputed share in the leaderboard. `sdm_arm_status.csv` lists every arm.

## Other methods

- **Reference models, run by us:** Causilo, Causilo-1.5, EXAONE-Tabular, FTFM, FirePFN, Inpriora, Kumo-Tabular, Kumo-Tabular-Medium, Kumo-Tabular-Small, Lattice, Lattice-tiny, LightPFN, LightPFN-2, LimiX, LimiX-2-1016, MLP-A, Mitra-v2, ModernNCA_GPU, Nori-30M, OrionMSP, RealMLP_GPU, TabAbax, TabDPT-1.3, TabDPT-Turbo, TabDPT_GPU, TabFM, TabICL_GPU, TabICLv2, TabM, TabM-A, TabPack, TabSTAR-v1.1, TabSil-1.5, TabSwift, Xiaomi-TabLDM, iLTM, each at its default config on the same hardware and protocol, plus TabH2O and SAP-RPT-OSS (official TabArena wrappers, Hugging Face terms accepted by the user).
- **Not run:** Seldon, Seldon-Mini and the TabPFN family (license), models without a TabArena wrapper, xRFM_GPU (needs a validation split), CPU and API models. They are not in this folder.
- **Partly failed:** OrionMSP, FTFM, FirePFN (classification only), Nori-30M (regression only), LimiX (some large-dataset splits ran out of GPU memory), TabDPT_GPU (some splits failed with a compile error), TabICL_GPU. Their missing splits are imputed as above.

## Files

- `tabarena_leaderboard.csv`: the full leaderboard. `leaderboard_website.csv`: the same in the website format.
- `sdm_arm_status.csv`: datasets and splits finished per SDM arm.
- `winrate_matrix.csv`: pairwise win rates.
- `results_per_split.csv`: the per-split results the leaderboard was scored from.
- `leaderboard.tex`, `method_info.csv`, `pareto_front_points.csv`, `hardware_per_split.csv`. Plots are not included.
