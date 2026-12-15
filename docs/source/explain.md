# Explainability

The [`sdm.explain`](api/explain) package provides methods for explaining predictions from an {py:class}`~sdm.models.ICLModel`.
It includes both wrappers around external libraries such as [`shapiq`](https://shapiq.readthedocs.io) as well as native implementations that require no additional dependencies.
Attribution methods from [`captum`](https://captum.ai) can be used directly on any fitted model.

Explainers in [`sdm.explain`](api/explain) follow a similar interface, but their arguments and return types vary by method.
Some explain preprocessed numerical features rather than raw inputs, and some require a fitted model.
Once initialized, an explainer can be reused across different models and inputs:

```python
import sdm

explainer = sdm.explain.SaliencyExplainer()
explanation = explainer(model, x_query, output="True")
```

## Choosing an Explainer

**Prediction explanations** explain individual query predictions:

| Explainer                                                 | Question                                                          | Background Data     |
| --------------------------------------------------------- | ----------------------------------------------------------------- | ------------------- |
| {py:class}`~sdm.explain.SaliencyExplainer`                | How sensitive is the prediction to a small change in an input?    |                     |
| {py:class}`~sdm.explain.ShapleyExplainer`                 | How much does each column contribute to the prediction of a row?  | Reference rows      |
| {py:class}`~sdm.explain.RecontextualizedShapleyExplainer` | The same, for a model that never sees the removed columns.        | In-context examples |
| {py:class}`~sdm.explain.ICEExplainer`                     | How does the prediction of a row respond when one column changes? |                     |
| {py:class}`~sdm.explain.PartialDependenceExplainer`       | How does the mean prediction respond when one column changes?     |                     |
| [`CaptumExplainer`](https://captum.ai)                    | How do individual features contribute to a prediction?            | Method-dependent    |

**Feature importances** measure each column's contribution to prediction quality on
labeled queries:

| Explainer                                     | Question                                                    | Background Data                    |
| --------------------------------------------- | ----------------------------------------------------------- | ---------------------------------- |
| {py:class}`~sdm.explain.PermutationExplainer` | How much does the fitted model rely on a column?            | Query labels                       |
| {py:class}`~sdm.explain.LOCOExplainer`        | How much does including a column improve model performance? | Query labels + in-context examples |

```{note}
See [`examples/tabular/explain.py`](https://github.com/NVIDIA/structured-data-models/blob/main/examples/tabular/explain.py) for an example of all different methods.
```

## Shapley Values

{py:class}`~sdm.explain.ShapleyExplainer` distributes the prediction of each row over its columns.
It evaluates a fitted model on subsets of the columns of a row, and an imputer decides how columns outside a subset are removed:

| Imputer      | Replacement Values                                        | Reference Prediction                         |
| ------------ | --------------------------------------------------------- | -------------------------------------------- |
| `"baseline"` | Column means or modes from `background`                   | Prediction for the resulting reference row   |
| `"marginal"` | Values from sampled `background` rows                     | Mean prediction over the sampled rows        |
| `"missing"`  | Missing values handled by the recipe (`space="raw"` only) | Prediction for a row with all values missing |

```python
explainer = sdm.explain.ShapleyExplainer(imputer="baseline")
explanation = explainer(
    model,
    x_query,
    output="True",
    background=x_context,
    budget=256,
)
```

The explainer returns one {py:class}`shapiq.interaction_values.InteractionValues` object per query row.
The Shapley values of a row and its reference prediction sum to its prediction.
They are exact when `budget` covers all {math}`2^D` subsets of the {math}`D` columns, and approximated from sampled subsets otherwise.
The `output` names one column of the {py:meth}`~sdm.models.ICLModel.predict` output, *e.g.*, a class for classification or the median `"q500"` for regression.

The `space` argument decides which features the columns of a row are:

| Space                      | Features                                     | Estimators | Prediction Explained                                |
| -------------------------- | -------------------------------------------- | ---------- | --------------------------------------------------- |
| `"preprocessed"` (default) | Preprocessed numerical features of the model | One        | The model on its preprocessed features              |
| `"raw"`                    | Numerical and categorical input columns      | All        | {py:meth}`~sdm.models.ICLModel.predict` on raw rows |

```python
sdm.explain.ShapleyExplainer(space="raw", imputer="baseline")
```

With `space="raw"`, the values use the input column names and sum to the prediction of the full ensemble, at the cost of running every estimator for each evaluated subset.
The query rows and `background` must share their categories, *e.g.*, by slicing both from the same table.

Passing `max_order=2` returns k-Shapley interaction values (k-SII) instead, which split the prediction into main effects and pairwise interactions:

```python
sdm.explain.ShapleyExplainer(imputer="baseline", max_order=2)
```

{py:class}`~shapiq.interaction_values.InteractionValues` can be plotted by [`shapiq`](https://shapiq.readthedocs.io) itself:

```python
values = explanation[0]
values.plot_waterfall(feature_names=values.feature_names, show=True)
values.plot_network(feature_names=values.feature_names, show=True)
```

An in-context model can also remove a column by never seeing it.
{py:class}`~sdm.explain.RecontextualizedShapleyExplainer` drops the columns outside a subset from both the in-context and the query examples.
It takes the in-context examples instead of a fitted model:

```python
explainer = sdm.explain.RecontextualizedShapleyExplainer()
explanation = explainer(
    model,
    x_context=x_context,
    y_context=y_context,
    x_query=x_query,
    output="True",
    budget=256,
)
```

Both explainers return the same kind of values, but answer different questions: {py:class}`~sdm.explain.ShapleyExplainer` explains how the fitted model uses the value of a column, and {py:class}`~sdm.explain.RecontextualizedShapleyExplainer` explains what the model gains from having the column at all.
When columns are dependent, replacing individual values can create unrealistic combinations of original and replacement values.
Recontextualization instead removes the column from both the in-context examples and query rows, letting the model use the remaining columns.
However, recontextualization is more expensive because it reprocesses the in-context examples for each model call.

## ICE and Partial Dependence

{py:class}`~sdm.explain.ICEExplainer` sets a column to each value of a grid in all rows.
The predictions of a single row trace its individual conditional expectation (ICE) curve:

```python
explainer = sdm.explain.ICEExplainer(grid_resolution=5)
explanation = explainer(model, x_query, output="True", inputs="age")
grid, curve = explanation["age"]  # [G], [R, G]
```

{py:class}`~sdm.explain.PartialDependenceExplainer` takes the same options and returns the mean of these curves over rows, which is the partial dependence of the column:

```python
explainer = sdm.explain.PartialDependenceExplainer(grid_resolution=5)
explanation = explainer(model, x_query, output="True", inputs="age")
grid, average = explanation["age"]  # [G], [G]
```

The grid of a numerical column holds `grid_resolution` evenly spaced values between its 5th and 95th percentiles in the query rows, and the grid of a categorical column holds the categories of the query rows.
Plot the curves against the grid, *e.g.*, with [`matplotlib`](https://matplotlib.org):

```python
import matplotlib.pyplot as plt

plt.plot(grid.cpu(), curve.t().cpu(), color="gray")  # ICE
plt.plot(grid.cpu(), average.cpu(), color="black")  # Mean
```

## Feature Importance

{py:class}`~sdm.explain.PermutationExplainer` shuffles a column across rows and reports how much the score of the fitted model decreases.
{py:class}`~sdm.explain.LOCOExplainer` instead leaves the column out of both the in-context and the query examples (leave-one-covariate-out, LOCO), so that the model can fall back on related columns:

```python
explainer = sdm.explain.PermutationExplainer(num_repeats=10)
explanation = explainer(model, x_query, y_query)
explanation.to_pandas()  # [10, D]

explainer = sdm.explain.LOCOExplainer()
explanation = explainer(model, x_context, y_context, x_query, y_query)
explanation.to_pandas()  # [1, D]
```

Both explainers return a {py:class}`~sdm.tensor.TableTensor` of score decreases, named by column.
A column that is important under permutation but not when left out shares its information with other columns.
A nonpositive {py:class}`~sdm.explain.LOCOExplainer` value means the model predicts at least as well without the column.
For in-context learning models, this requires no retraining since we can simply omit the column from both the in-context examples and query rows.

## Saliency

{py:class}`~sdm.explain.SaliencyExplainer` measures how sensitive a prediction is to small changes in each preprocessed numerical feature.
It takes raw query rows and a fitted model, and returns the (absolute) gradients of the selected output:

```python
explainer = sdm.explain.SaliencyExplainer(signed=False)
explanation = explainer(model, x_query, output="True")
explanation.to_pandas()  # [R, D]
```

The result is a {py:class}`~sdm.tensor.TableTensor` with one value per query row and preprocessed numerical feature.
Larger values indicate greater local sensitivity.

## Captum

[`Captum`](https://captum.ai) provides further attribution methods, *e.g.*, [`IntegratedGradients`](https://captum.ai/api/integrated_gradients), [`GradientShap`](https://captum.ai/api/gradient_shap) or [`FeatureAblation`](https://captum.ai/api/feature_ablation).
These attribution methods explain the row-level output of a {py:meth}`sdm.models.ICLModel.predict` call, based on either raw or preprocessed inputs (whenever preprocessing is not differentiable):

```python
from torch import Tensor
from captum.attr import IntegratedGradients

model.fit(x_context, y_context, num_estimators=1)

processor = model.recipe.features
x = processor.transform(x_query)

def forward(values: Tensor):
    table = sdm.TableTensor.from_tensor(values, columns=x.numerical_columns)
    return model.predict(table)["True"].numerical.squeeze(-1)

try:
    model.recipe.features = None
    attr = IntegratedGradients(forward).attribute(x.numerical, baselines=0.0)
finally:
    model.recipe.features = processor
```

The attributions refer to the preprocessed features in `x.numerical_columns`.
