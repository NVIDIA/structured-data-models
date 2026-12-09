# TLP on Storm Outages

This example reproduces the storm outages case study from the ["Tabular-Language Predictor: Empowering LLMs with Tabular In-Context Learning"](https://arxiv.org/abs/2612.11190) paper with [`KumoLabsTLP`](https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoLabsTLP) and [`KumoTabular`](https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoTabular).
A row is a US county at a moment: when a severe thunderstorm or tornado warning is issued (each warned county plus an unwarned county of the same state, nearest in size) or at a quiet hour.
The target counts the county's electricity customers newly without power within six hours: `none` (under 100), `minor` (100 to 1,000) or `major` (over 1,000); the thresholds were chosen for this case study.
Training rows date from March 2024 to May 2025 and carry no text.
Test rows date from June 2025 on, after the language model's knowledge cutoff, and each test event has accompanying text: the warning as issued with its counties' names withheld, plus nearby storm reports, or a statement that no warning is in effect.
The text says where the storm goes; the table says how large the county's grid is and how it responded before.

`storm_outages.py` compares, for context sizes of 4 to 8,192 rows:

- [`KumoLabsTLP`](https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoLabsTLP) on the table alone.
- [`KumoTabular`](https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoTabular) on the table alone.
- [`KumoLabsTLP`](https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoLabsTLP) with column and class descriptions.
- [`KumoLabsTLP`](https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoLabsTLP) with column and class descriptions and each test row's event text.

Error is 1 - macro one-vs-rest AUROC over the test rows, averaged over three random seeds and over the context sizes of a band, with 95% intervals over resamples of whole events.

## Run

`build_storm_outages_dataset.py` builds the dataset from [EAGLE-I outage records](https://doi.org/10.6084/m9.figshare.24237376.v4), [National Weather Service warnings](https://mesonet.agron.iastate.edu), [Storm Prediction Center reports](https://www.spc.noaa.gov/climo/reports), and U.S. Census Bureau county data, caching several GB of raw downloads in `--raw-dir`:

```bash
pip install pandas "transformers>=5.15,<5.16" "kernels>=0.16.0,<0.17" "accelerate>=0.30"
python build_storm_outages_dataset.py --raw-dir /path/to/raw
python storm_outages.py
```

## Options

- `--k`: Context size; repeat to run several (default: `4` to `8_192`).
- `--seed`: Seed; repeat to run several (default: `0`, `1` and `2`).
- `--batch-size`: Number of query rows [`KumoLabsTLP`](https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoLabsTLP) predicts at once (default: `256`).
- `--data`: Directory of the built dataset (default: `data`).
