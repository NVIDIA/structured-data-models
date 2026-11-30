# Examples

This folder contains runnable examples of `structured-data-models`:

- [**`tabular/`**](tabular/): Tabular foundation model examples
- [**`relational/`**](relational/): Relational foundation model examples
- [**`timeseries/`**](timeseries/): Time series foundation model examples

See [`tabular/quickstart.py`](tabular/quickstart.py) for a minimal runnable `structured-data-models` example with `KumoTabular`.

[`tabular/captum_attributions.py`](tabular/captum_attributions.py) explains pretrained `TabICLv2` with Integrated Gradients on raw logits and Feature Ablation on predicted probabilities. Install the example dependencies and run it from the repository root:

```bash
pip install captum scikit-learn pandas
python examples/tabular/captum_attributions.py
```
