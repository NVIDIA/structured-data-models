# TLP on storm_outages

This example reproduces the experiment TLP paper's storm_outages case study with `KumoLabsTLP` and `KumoTabular`.
A row is a US county at a moment: when a severe thunderstorm or tornado warning is issued (each warned county plus an unwarned county of the same state, nearest in size) or at a quiet hour.
The target counts the county's electricity customers newly without power within six hours: `none` (under 100), `minor` (100 to 1,000) or `major` (over 1,000); the thresholds were chosen for this case study.
Train rows date from March 2024 to May 2025 and carry no text.
Test rows date from June 2025 on, after the language model's knowledge cutoff, and each test event has a text: the warning as issued with its counties' names withheld, plus nearby storm reports, or a statement that no warning is in effect.
The text says where the storm goes; the table says how large the county's grid is and how it responded before.

`storm_outages.py` compares, for context sizes of 4 to 8,192 rows and seeds 0, 1 and 2:

- `TLP, no descriptions`: `KumoLabsTLP` on the table alone.
- `TLP + descriptions, no event text`: with the table, column and class descriptions.
- `TLP + descriptions`: with the descriptions and each test row's event text as its `query_descriptions`.
- `Kumo Tabular`: `KumoTabular` (the large model TLP builds on) on the table alone, with 8 estimators, as many views as TLP uses.

Error is 1 - macro one-vs-rest AUROC over the test rows, averaged over seeds and over the context sizes of a band, with 95% intervals over resamples of whole events.

_*NOTE:*_ The KumoLabsTLP model slightly underperforms on this case study compared to the figures in the paper, which
uses an early unpublished version of the model. The uplift against the baseline tabular foundation model persists in spite of this.

## Run

`build_storm_outages_dataset.py` builds the dataset from its public sources, caching several GB of raw downloads in `--raw-dir`:

```bash
pip install pandas "transformers>=5.15,<5.16" "kernels>=0.16.0,<0.17" "accelerate>=0.30"
python build_storm_outages_dataset.py --raw-dir /path/to/raw
python storm_outages.py
```

The build writes `data/table.csv` and `data/descriptions.json`.
`storm_outages_withheld_counties.json` holds the edits, curated per event text, that withhold every mention of an event's own counties; the build fails if an edit no longer matches its source text.

## Options

- `--k`: Context size; repeat to run several (default: 4 to 8,192).
- `--seed`: Seed; repeat to run several (default: `0`, `1` and `2`).
- `--batch-size`: Number of query rows `KumoLabsTLP` predicts at once (default: `256`).
- `--data`: Directory of the built dataset (default: `data`).

## Sources

- [EAGLE-I recorded electricity outages 2014-2025](https://doi.org/10.6084/m9.figshare.24237376.v4), Oak Ridge National Laboratory, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): Brelsford, C., Tennille, S., Myers, A., Chinthavali, S., Tansakul, V., Denman, M., Coletti, M., Grant, J. (2023). The Environment for Analysis of Geo-Located Energy Information's Recorded Electricity Outages 2014-2025. figshare, version 4 (2026-02-25); files `eaglei_outages_2024.csv`, `eaglei_outages_2025.csv`, `MCC.csv`.
- National Weather Service severe thunderstorm and tornado warnings (public domain), via the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), Iowa State University.
- Storm Prediction Center [filtered local storm reports](https://www.spc.noaa.gov/climo/reports/) (public domain).
- U.S. Census Bureau Vintage 2024 county population estimates and 2024 Gazetteer files (public domain).
