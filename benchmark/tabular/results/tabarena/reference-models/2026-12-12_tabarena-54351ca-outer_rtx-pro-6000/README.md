# TabArena, outer protocol, RTX PRO 6000 on AWS (2026-12-12)

This folder holds the non-SDM TabArena models re-run on g7e.8xlarge (1x NVIDIA RTX PRO 6000 Blackwell Server Edition), compared with the hosted entries of every other method. Models we ran replace the hosted entries of the same model.

## Setup

- **Benchmark:** TabArena, 51 datasets, 816 splits, scored with tabarena 54351ca.
- **Protocol:** outer, meaning one fit on all training rows per split, with no bagging (`outer_experiments=True`). Bagging was verified disabled in a pilot.
- **Config:** the default config of each model only.
- **Hardware:** g7e.8xlarge, one instance per job, each with 1 NVIDIA RTX PRO 6000 Blackwell Server Edition. Spot instances where available, on-demand as fallback (33 spot and 23 on-demand g7e instances launched over the run). Per split, `hardware_per_split.csv` records the instance id, type, region, GPU name, driver, temperature, clocks and thermal-slowdown counters before and after.
- **GPU health:** an instance whose thermal-slowdown counters were non-zero at boot took no work. A non-zero counter after a job marks that result unreliable. 0 splits are unreliable. Instance ids are anonymised as `inst-01`, `inst-02`, ... and are consistent across `hardware_per_split.csv` and `variance_check.csv`. Retried splits (see Interruptions) use only their own fresh complete run. Two Causilo splits (diamonds, repeat 0, folds 0 and 1) had a thermal counter increase during their first run and were rerun once on a fresh instance; only the rerun is used.
- **Interruptions:** 1 spot instance was interrupted, and 13 on-demand instances were drained on purpose when spot capacity came up. 8 splits were retried after one of these events (flagged `retry_after_interruption` in `hardware_per_split.csv`).
- **Timing:** TabArena's own timing method, with the untimed warm-up kept and weights downloaded before the timed region.
- **Cost:** about $938.

## Which times are ours and which are hosted

Each row of `leaderboard_website.csv`, `tabarena_leaderboard.csv` and `pareto_front_points.csv` has a time source label.

- **ours:** g7e.8xlarge, 1x RTX PRO 6000, one fit per split, no bagging. Models: Causilo, Causilo-1.5, EXAONE-Tabular, FTFM, FirePFN, Inpriora, Kumo-Tabular, Kumo-Tabular-Medium, Kumo-Tabular-Small, Lattice, Lattice-tiny, LightPFN, LightPFN-2, LimiX, LimiX-2-1016, MLP-A, Mitra-v2, ModernNCA_GPU, Nori-30M, OrionMSP, RealMLP_GPU, TabAbax, TabDPT-1.3, TabDPT-Turbo, TabDPT_GPU, TabFM, TabICL_GPU, TabICLv2, TabM, TabM-A, TabPack, TabSTAR-v1.1, TabSil-1.5, TabSwift, Xiaomi-TabLDM, iLTM.
- **hosted:** all other methods. Their times come from the hosted hardware and the bagged protocol, so they are not comparable with our times.
- The Pareto plots at the top level (`pareto_front_*_by_time_source.pdf`) show hosted entries as hollow grey points and our runs as filled blue points. The stock TabArena plots, which put both on one time axis, are kept in `mixed_time_sources/` for reference only.

## Models and deviations

| model               | official_suite      | official_date | config                                | package_version                                                                                                                                                                                                                                                          | autogluon.tabular | checkpoint  | deviations                  |
|:--------------------|:--------------------|:--------------|:--------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------|:------------|:----------------------------|
| Causilo             | tabarena-2026-09-16 | 2026-09-16    | Causilo_c1_default_BAG_L1             | causilo==1.5.1 -> installed 1.5.1                                                                                                                                                                                                                                        | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| Causilo-1.5         | tabarena-2026-11-26 | 2026-11-26    | Causilo-1.5_c1_default_BAG_L1         | causilo==1.5.1 -> installed 1.5.1                                                                                                                                                                                                                                        | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| EXAONE-Tabular      | tabarena-2026-09-16 | 2026-09-16    | EXAONE-Tabular_c1_default_BAG_L1      | exaonetabular @ git+https://github.com/LGAI-Research/EXAONE-Tabular.git@8638e07d09fad154249bd75ba4786181491f7025 -> installed git+https://github.com/LGAI-Research/EXAONE-Tabular.git@8638                                                                               | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| FTFM                | tabarena-2026-10-21 | 2026-10-21    | default                               | ftfm @ git+https://github.com/machinelearningnuremberg/ftfm-official.git@7e5e237daa26ef20f0faec1650d000b04de5122e -> installed git+https://github.com/machinelearningnuremberg/ftfm-officia                                                                              | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| FirePFN             | tabarena-2026-12-07 | 2026-12-07    | FirePFN_c1_default_BAG_L1             | FirePFN==0.0.3 -> installed 0.0.3                                                                                                                                                                                                                                        | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| Inpriora            | tabarena-2026-11-16 | 2026-11-16    | Inpriora_c1_default_BAG_L1            | inpriora[triton] @ git+https://github.com/ai-for-data/inpriora.git@dde547d0559ee825a5e3830825c2bfff9badc6ab -> installed git+https://github.com/ai-for-data/inpriora.git@dde547d0559e                                                                                    | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| Kumo-Tabular        | tabarena-2026-10-06 | 2026-10-06    | Kumo-Tabular_c1_default_BAG_L1        | structured-data-models @ git+https://github.com/NVIDIA/structured-data-models.git@98f61289c7a4e1bce3b33771223ac2e123b63f19 -> installed git+https://github.com/NVIDIA/structured-data-models.git@98f                                                                     | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| Kumo-Tabular-Medium | tabarena-2026-10-06 | 2026-10-06    | Kumo-Tabular-Medium_c1_default_BAG_L1 | structured-data-models @ git+https://github.com/NVIDIA/structured-data-models.git@98f61289c7a4e1bce3b33771223ac2e123b63f19 -> installed git+https://github.com/NVIDIA/structured-data-models.git@98f                                                                     | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| Kumo-Tabular-Small  | tabarena-2026-10-06 | 2026-10-06    | Kumo-Tabular-Small_c1_default_BAG_L1  | structured-data-models @ git+https://github.com/NVIDIA/structured-data-models.git@98f61289c7a4e1bce3b33771223ac2e123b63f19 -> installed git+https://github.com/NVIDIA/structured-data-models.git@98f                                                                     | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| Lattice             | tabarena-2026-11-24 | 2026-11-24    | Lattice_c1_default_BAG_L1             | lattice @ git+https://github.com/hachure-ai/Lattice.git@4ab2558dba4001cb69dfd552ace14358a8af1b7d -> installed git+https://github.com/hachure-ai/Lattice.git@4ab2558dba4001; torch==2.14.1 -> installed 2.14.1; triton==3.8.0; sys_platform == 'linux' -> installed 3.8.0 | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| Lattice-tiny        | tabarena-2026-11-24 | 2026-11-24    | Lattice-tiny_c1_default_BAG_L1        | lattice @ git+https://github.com/hachure-ai/Lattice.git@4ab2558dba4001cb69dfd552ace14358a8af1b7d -> installed git+https://github.com/hachure-ai/Lattice.git@4ab2558dba4001; torch==2.14.1 -> installed 2.14.1; triton==3.8.0; sys_platform == 'linux' -> installed 3.8.0 | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| LightPFN            | tabarena-2026-11-11 | 2026-11-11    | LightPFN_c1_default_BAG_L1            | lightpfn==1.5.1 -> installed 1.5.1; tabpfn-extensions[many_class]>=0.6.1 -> installed 0.7.0                                                                                                                                                                              | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| LightPFN-2          | tabarena-2026-12-08 | 2026-12-08    | LightPFN-2_c1_default_BAG_L1          | lightpfn==2.0.1 -> installed 2.0.1                                                                                                                                                                                                                                       | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| LimiX               | tabarena-2026-05-13 | 2026-05-13    | LimiX_c1_BAG_L1                       | einops -> installed 0.9.0.dev0; kditransform -> installed 1.2.0                                                                                                                                                                                                          | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| LimiX-2-1016        | tabarena-2026-11-12 | 2026-11-12    | LimiX-2-1016_c1_default_BAG_L1        | LimiX @ git+https://github.com/limix-ldm-ai/LimiX.git@a917fa052eb637db98318b65712def280055ec34 -> installed git+https://github.com/limix-ldm-ai/LimiX.git@a917fa052eb637; nvtx -> installed 0.2.17                                                                       | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| MLP-A               | tabarena-2026-11-05 | 2026-11-05    | MLP-A_c1_default_BAG_L1               | agentic-tabular[torch] @ git+https://github.com/yandex-research/agentic-hpset.git@3d7349b36df9bea48a5c236830a8f313ba1819c9 -> installed git+https://github.com/yandex-research/agentic-hpset.git@3d7                                                                     | 1.6.4b20261211    | none needed | no bagging (outer protocol) |
| Mitra-v2            | tabarena-2026-09-16 | 2026-09-16    | Mitra-v2_c1_default_BAG_L1            | autogluon.tabular[mitra]>=1.6,<1.7 -> installed n/a                                                                                                                                                                                                                      | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| ModernNCA_GPU       | tabarena-2025-06-12 | 2025-06-12    | ModernNCA_GPU_c1_BAG_L1               | category_encoders -> installed 2.13.0                                                                                                                                                                                                                                    | 1.6.4b20261211    | none needed | no bagging (outer protocol) |
| Nori-30M            | tabarena-2026-09-16 | 2026-09-16    | Nori-30M_c1_default_BAG_L1            | synthefy-nori>=0.10.0 -> installed 0.24.0                                                                                                                                                                                                                                | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| OrionMSP            | tabarena-2026-05-13 | 2026-05-13    | OrionMSP_c1_BAG_L1                    | tabtune @ git+https://github.com/Lexsi-Labs/TabTune.git -> installed git+https://github.com/Lexsi-Labs/TabTune.git@b784028c95f66d                                                                                                                                        | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| RealMLP_GPU         | tabarena-2025-09-03 | 2025-09-03    | RealMLP_GPU_c1_BAG_L1                 | pytabkit>=1.5.0,<2.0 -> installed 1.8.0                                                                                                                                                                                                                                  | 1.6.4b20261211    | none needed | no bagging (outer protocol) |
| TabAbax             | tabarena-2026-11-02 | 2026-11-02    | TabAbax_c1_default_BAG_L1             | tababax @ git+https://github.com/tababax-research/TabAbax.git@1de24dd94ab40dc7671543c5c1575f7c8b908be0 -> installed git+https://github.com/tababax-research/TabAbax.git@1de24dd9                                                                                         | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| TabDPT-1.3          | tabarena-2026-09-21 | 2026-09-21    | TabDPT-1.3_c1_default_BAG_L1          | tabdpt>=1.3.1 -> installed 1.3.2                                                                                                                                                                                                                                         | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| TabDPT-Turbo        | tabarena-2026-07-13 | 2026-07-15    | TabDPT-Turbo_c1_default_BAG_L1        | tabdpt>=1.2.0,<1.3 -> installed 1.2.0                                                                                                                                                                                                                                    | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| TabDPT_GPU          | tabarena-2025-10-20 | 2025-10-20    | TabDPT_GPU_c1_BAG_L1                  | tabdpt<1.2 -> installed 1.1.14                                                                                                                                                                                                                                           | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| TabFM               | tabarena-2026-09-16 | 2026-09-16    | TabFM_c1_default_BAG_L1               | tabfm[pytorch] @ git+https://github.com/google-research/tabfm.git@fbb665569425fd2f490c6576b3af967876fe11ff -> installed git+https://github.com/google-research/tabfm.git@fbb66556942; tabpfn-extensions[many_class]>=0.6.1 -> installed 0.7.0                            | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| TabICL_GPU          | tabarena-2025-06-12 | 2025-06-12    | TabICL_GPU_c1_BAG_L1                  | tabicl>=2.0.0 -> installed 2.2.1                                                                                                                                                                                                                                         | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| TabICLv2            | tabarena-2026-09-16 | 2026-09-16    | TabICLv2_c1_default_BAG_L1            | tabicl>=2.0.0 -> installed 2.2.1                                                                                                                                                                                                                                         | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| TabM                | tabarena-2026-06-26 | 2026-06-26    | TabM_c1_default_BAG_L1                | torch -> installed 2.13.0; tabm>=0.0.3 -> installed 0.0.3; rtdl_num_embeddings>=0.0.12 -> installed 0.0.12                                                                                                                                                               | 1.6.4b20261211    | none needed | no bagging (outer protocol) |
| TabM-A              | tabarena-2026-11-05 | 2026-11-05    | TabM-A_c1_default_BAG_L1              | agentic-tabular[torch] @ git+https://github.com/yandex-research/agentic-hpset.git@3d7349b36df9bea48a5c236830a8f313ba1819c9 -> installed git+https://github.com/yandex-research/agentic-hpset.git@3d7; loguru>=0.7.0 -> installed 0.8.0                                   | 1.6.4b20261211    | none needed | no bagging (outer protocol) |
| TabPack             | tabarena-2026-11-08 | 2026-11-08    | TabPack_c1_default_BAG_L1             | tabpackage[sklearn]==0.0.2.dev0 -> installed 0.0.2.dev0                                                                                                                                                                                                                  | 1.6.4b20261211    | none needed | no bagging (outer protocol) |
| TabSTAR-v1.1        | tabarena-2026-10-19 | 2026-10-19    | default                               | tabstar==1.2.0 -> installed 1.2.0                                                                                                                                                                                                                                        | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| TabSil-1.5          | tabarena-2026-12-06 | 2026-12-06    | TabSil-1.5_c1_default_BAG_L1          | tabsil==0.2.2 -> installed 0.2.2                                                                                                                                                                                                                                         | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| TabSwift            | tabarena-2026-09-16 | 2026-09-16    | TabSwift_c1_default_BAG_L1            | (none beyond autogluon.tabular)                                                                                                                                                                                                                                          | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| Xiaomi-TabLDM       | tabarena-2026-09-16 | 2026-09-16    | Xiaomi-TabLDM_c1_default_BAG_L1       | Xiaomi-TabLDM @ git+https://github.com/xiaomi-research/xiaomi-tabldm.git@19e752a7f09ec7e3d4bf2e04e6a45c4170f8e518 -> installed git+https://github.com/xiaomi-research/xiaomi-tabldm.git@19e                                                                              | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |
| iLTM                | tabarena-2026-05-13 | 2026-05-29    | iLTM_c1_BAG_L1                        | iltm==0.1.8 -> installed 0.1.8                                                                                                                                                                                                                                           | 1.6.4b20261211    | prefetched  | no bagging (outer protocol) |

### Models not run, and why

- **Seldon, Seldon-Mini, TabH2O, SAP-RPT-OSS, RealTabPFN-v2.5, TabPFN-v2.6, TabPFN-3, TabPFN-3.5, TabPFN-3.5-Fast:** license-gated; not run, hosted results used
- **BetaTabPFN, TabFlex:** no wrapper in tabarena main
- **TabFM+, Xiaomi-TabLDM+, TabSil, TabPFNv2_GPU:** name not in the tabarena registry (TabFM, Xiaomi-TabLDM and TabSil-1.5 were run); hosted results used
- **xRFM_GPU:** requires a validation split; the outer protocol has none
- **Nori:** the wrapper's default config names no checkpoint (`download_checkpoint requires model=`), so the warm-up fails on all 13 regression datasets; Nori-30M ran; hosted result used
- **Mitra_GPU:** TabArena's own model limit of at most 10k training rows, 500 features and 10 classes excludes most splits, and every attempt failed; `results_per_split.csv` has no Mitra_GPU rows. Mitra-v2 ran on all 816 splits; the hosted Mitra result is used
- **TabDPT_GPU:** the 20 failing splits on one dataset are a deterministic torch inductor `CantSplit` compile error; each was retried once on a fresh instance and failed again (see below). The other 796 splits ran
- **LimiX:** ran out of CUDA memory on the largest datasets (APSFailure, kddcup09_appetency) on the 96 GB card; 17 splits are imputed. The other 799 splits ran
- **CPU models (incl. LightGBM-Prep-FTE200):** out of scope for this run; hosted results used
- **API models and AutoGluon presets:** out of scope

### Other deviations

- **LimiX out of memory:** the 17 failed splits (APSFailure and kddcup09_appetency) ran out of GPU memory on the 96 GB card (one job per instance, nothing else on the GPU). They stay recorded as failures and are imputed.
- **TabDPT_GPU:** some splits failed with an inductor `CantSplit` compile error. All 20 failing splits (the Another-Dataset-on-used-Fiat-500 dataset, 10 repeats x 2 folds) were retried once on fresh instances with an empty inductor cache and failed again with the same error, so the error is deterministic and they stay recorded as failures. The model is imputed on those splits.
- **Classification-only and regression-only models:** OrionMSP, FTFM, FirePFN (classification) and Nori, Nori-30M (regression) were only run on matching tasks; other tasks are imputed as for their hosted entries.

### Failed attempts by model

Each job is tried twice (a failed job is retried once on another instance) before it stays failed, so these counts are attempts, not jobs. Models listed here as skipped above account for most of them.

- **Mitra_GPU:** 436
- **TabDPT_GPU:** 80
- **TabSil:** 55
- **TabFM+:** 44
- **Nori:** 26
- **BetaTabPFN_GPU:** 12
- **LimiX:** 12
- **xRFM_GPU:** 11
- **OrionMSP:** 7
- **Xiaomi-TabLDM+:** 6
- **LightGBM-Prep-FTE200:** 3
- **FTFM:** 1
- **aplr:** 1

## Checks

- **Counts:** 36 models were run. `results_per_split.csv` holds 29,376 rows for them (36 x 816), of which 27,831 ran (one row each in `hardware_per_split.csv`) and 1,545 are imputed. `tabarena_leaderboard.csv` has all 115 methods, 36 with time source `ours`. In `leaderboard_website.csv`, imputed methods carry an `[x% IMPUTED]` suffix in the model name, and our 7 imputed models (FTFM, FirePFN, LimiX, TabDPT_GPU, TabICL_GPU, Nori-30M, OrionMSP) are labelled `ours` like the other 29.
- **TabICLv2 vs the earlier Colossus RTX PRO 6000 run** (SDM wrapper, eager; a different implementation of the model and not a like-for-like timing check): 816 splits matched. Median ratio (ours / Colossus eager SDM TabICLv2 wrapper): train 0.36, infer 2.41.
- **Variance across instances** (the same TabICLv2 splits on different instances):

| split   |   n |   n_instances |   train_spread_pct |   infer_spread_pct | regions             |
|:--------|----:|--------------:|-------------------:|-------------------:|:--------------------|
| r0f0    |   6 |             5 |               10.1 |                3.7 | eu-west-2,us-east-2 |
| r0f1    |   6 |             5 |               11.0 |                4.2 | eu-west-2,us-east-2 |
| r0f2    |   6 |             5 |               11.7 |                4.6 | eu-west-2,us-east-2 |
| r1f0    |   2 |             2 |                8.6 |                4.3 | eu-west-2,us-east-2 |
| r1f1    |   2 |             2 |               10.3 |                3.1 | eu-west-2,us-east-2 |
| r1f2    |   2 |             2 |                9.4 |                3.9 | eu-west-2,us-east-2 |
| r2f0    |   2 |             2 |                9.4 |                3.4 | eu-west-2,us-east-2 |
| r2f1    |   2 |             2 |                9.5 |                3.6 | eu-west-2,us-east-2 |
| r2f2    |   2 |             2 |                8.6 |                3.3 | eu-west-2,us-east-2 |
| r3f0    |   2 |             2 |               10.2 |                4.0 | eu-west-2,us-east-2 |
| r3f1    |   2 |             2 |                9.5 |                4.2 | eu-west-2,us-east-2 |
| r3f2    |   2 |             2 |                8.4 |                2.9 | eu-west-2,us-east-2 |
| r4f0    |   2 |             2 |                9.1 |                3.3 | eu-west-2,us-east-2 |
| r4f1    |   2 |             2 |               10.1 |                3.4 | eu-west-2,us-east-2 |
| r4f2    |   2 |             2 |                9.8 |                3.6 | eu-west-2,us-east-2 |
| r5f0    |   2 |             2 |                9.3 |                4.2 | eu-west-2,us-east-2 |
| r5f1    |   2 |             2 |                8.4 |                3.3 | eu-west-2,us-east-2 |
| r5f2    |   2 |             2 |                9.0 |                2.8 | eu-west-2,us-east-2 |
| r6f0    |   2 |             2 |                9.6 |                4.2 | eu-west-2,us-east-2 |
| r6f1    |   2 |             2 |                9.0 |                4.3 | eu-west-2,us-east-2 |
| r6f2    |   2 |             2 |                8.5 |                3.5 | eu-west-2,us-east-2 |
| r7f0    |   2 |             2 |                9.3 |                3.7 | eu-west-2,us-east-2 |
| r7f1    |   2 |             2 |                9.1 |                2.7 | eu-west-2,us-east-2 |
| r7f2    |   2 |             2 |                9.9 |                4.0 | eu-west-2,us-east-2 |
| r8f0    |   2 |             2 |               10.2 |                4.7 | eu-west-2,us-east-2 |
| r8f1    |   2 |             2 |                7.6 |                2.1 | eu-west-2,us-east-2 |
| r8f2    |   2 |             2 |                6.1 |                1.8 | eu-west-2,us-east-2 |
| r9f0    |   2 |             2 |                6.0 |                2.0 | eu-west-2,us-east-2 |
| r9f1    |   2 |             2 |                6.6 |                1.7 | eu-west-2,us-east-2 |
| r9f2    |   2 |             2 |               10.1 |                3.0 | eu-west-2,us-east-2 |

## Splits by hardware

| instance_type   | region         |   splits |
|:----------------|:---------------|---------:|
| g7e.8xlarge     | ap-southeast-2 |     2954 |
| g7e.8xlarge     | eu-central-1   |      738 |
| g7e.8xlarge     | eu-north-1     |      187 |
| g7e.8xlarge     | eu-west-2      |    10412 |
| g7e.8xlarge     | us-east-1      |    10594 |
| g7e.8xlarge     | us-east-2      |     2946 |

## Files

- `tabarena_leaderboard.csv`: the full leaderboard, with the time source.
- `leaderboard_website.csv`: the same leaderboard in the website format.
- `pareto_front_*_by_time_source.pdf`: Elo and improvability vs. train or inference time, hosted and own times shown separately.
- `pareto_front_points.csv`: the points behind them, with the time source.
- `mixed_time_sources/`: the stock Pareto plots (mixed times).
- `winrate_*`: pairwise win rates.
- `results_per_split.csv`: the per-split results the leaderboard was scored from.
- `hardware_per_split.csv`: hardware and thermal telemetry per split.
- `variance_check.csv`: the cross-instance variance rows.
- `run.json`: protocol, hardware, harness commit and per-model table.
