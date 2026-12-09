# Tabular-Language Predictor (TLP)

This directory reproduces the benchmark experiments from the ["Tabular-Language Predictor: Empowering LLMs with Tabular In-Context Learning"](https://arxiv.org/abs/2612.11190) paper with [`KumoLabsTLP`](https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoLabsTLP).

The benchmark sweeps over different context sizes on 31 tables from [TabArena](https://tabarena.ai), [BeyondArena](https://tabarena.ai), and [STRABLE](https://soda-inria.github.io/strable).
The tables are selected as those supporting up to 8,192 context rows, with a maximum of 8 classes for classification.
Evaluation is done via class-stratified context windows of 2 to 8,192 rows, averaged over three different random splits.
Pre-generated table descriptions and column descriptions are given in [`descriptions/`](descriptions/).

Run the commands below from the repository root:

```bash
pip install . \
  "autogluon.tabular>=1.6.4b20260924,<=1.7.0" \
  "tabarena[data-foundry,plot,preprocessing]>=0.1.1.dev20260924104714,<=0.2.0" \
  "torch<2.15" \
  "transformers>=5.15,<5.16" \
  "kernels>=0.16.0,<0.17.0" \
  "accelerate>=0.30"
python -m benchmark.tabular.tlp.main
```

Pass `--table <suite>/<dataset>` or `--seed` to run a subset.
Results are written to `tlp_out/<suite>/<dataset>/predictions.csv`.
