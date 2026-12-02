# In-Context Learning

In-context learning (ICL) treats predictions on structured data (*e.g.*, tabular, relational, time series) as an inference-time task: a model receives labeled context rows together with unlabeled query rows and predicts the query targets without updating its weights.
The `structured-data-models` package groups and unifies such foundation models behind a single interface:

1. Convert dataframe-like data into a {py:class}`~sdm.tensor.TableTensor` (see [here](tensor) for the accompanying tutorial).
2. Optionally define preprocessing and postprocessing routines through a {py:class}`~sdm.processing.recipe.Recipe` (see [here](processing) for the accompanying tutorial).
3. Instantiate and run an in-context model from [`sdm.models`](api/models).
4. Receive predictions as a {py:class}`~sdm.tensor.TableTensor`.

```{figure} images/pipeline_light.svg
:figclass: light-only
:width: 100%
```

```{figure} images/pipeline_dark.svg
:figclass: dark-only
:width: 100%
```

## The ICL Interface

An in-context learning task is described by **context features**, **context targets**, and **query features**, while model-specific details are handled by the model implementation and its preprocessing and postprocessing {py:class}`~sdm.processing.recipe.Recipe`.
As a result, single-table and multi-table models can share the same prediction workflow while consuming different forms of context.

Specifically, an in-context learning task has three core inputs, as defined in the {py:class}`~sdm.models.ICLModel` base class:

- `x_context` ({py:class}`~sdm.tensor.TableTensor` | {py:class}`torch.Tensor`): feature rows with observed targets.
- `y_context` ({py:class}`~sdm.tensor.TableTensor` | {py:class}`torch.Tensor`): the target column for those context rows.
- `x_query` ({py:class}`~sdm.tensor.TableTensor` | {py:class}`torch.Tensor`): feature rows whose targets should be predicted.

The context rows are not used to update model weights.
They are examples supplied at inference time, and the model predicts query rows by attending to that labeled context:

```python
from sklearn.datasets import load_breast_cancer

import sdm

df = load_breast_cancer(as_frame=True).frame

table = sdm.TableTensor.from_pandas(
    df=df,
    stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}),
    device="cuda",
)

model = sdm.models.KumoTabular(device="cuda")
out = model(
    x_context=table[:300].drop_columns("target"),
    y_context=table[:300, "target"],
    x_query=table[300:].drop_columns("target"),
)
```

This one-shot {py:meth}`~sdm.models.ICLModel.forward` call is the most direct form of the interface. Calling {py:meth}`~sdm.models.ICLModel.forward` while the model is in train mode (`model.train()`) enables gradient tracking so the returned predictions can be used in an ordinary training loop (`loss.backward()`) to fine-tune the model's parameters.

When the same context is reused for many query batches, call {py:meth}`~sdm.models.ICLModel.fit` once and then call {py:meth}`~sdm.models.ICLModel.predict` for each query batch.
This records reusable model state, including key/value projections, and avoids recomputing the context side of the model for every prediction:

```python
model.fit(
    x=table[:300].drop_columns("target"),
    y=table[:300, "target"],
)
for batch in table[300:].drop_columns("target").split(batch_size):
    out = model.predict(batch)
model.clear()
```

The cached interface has the same prediction contract as the one-shot call.
Use one-shot {py:meth}`~sdm.models.ICLModel.forward` calls for one-time calls when tasks change frequently, and use the {py:meth}`~sdm.models.ICLModel.fit`+{py:meth}`~sdm.models.ICLModel.predict` flow for large batch predictions over a single fixed task.

Unlike {py:meth}`~sdm.models.ICLModel.forward`, {py:meth}`~sdm.models.ICLModel.predict` does not support gradient-based fine-tuning and raises if the model is in train mode.

## Model Concepts

Structured data foundation models are not bound to a specific task type.
The same {py:class}`~sdm.models.ICLModel` instance can, *e.g.*, consume both classification and regression targets, depending on the input data it receives.
The {py:attr}`~sdm.models.ICLModel.supported_target_stypes` attribute of an {py:class}`~sdm.models.ICLModel` denotes which target semantic types the model accepts.
For example, a {py:attr}`~sdm.Stype.categorical` target is treated as classification, while a {py:attr}`~sdm.Stype.numerical` target is treated as regression.

Similarly, there are no task-specific constructor arguments when creating an {py:class}`~sdm.models.ICLModel`.
Instead, task behavior is determined at the data boundary.
A single {py:class}`~sdm.processing.recipe.Recipe` can express task-specific preprocessing and postprocessing through {py:class}`~sdm.processing.common.StypeDispatch` and {py:class}`~sdm.processing.common.TaskDispatch`.
While each model provides a default recipe, users can fully control or modify how inputs and outputs are processed (see [here](processing) for more information).

Lastly, the {py:attr}`~sdm.models.ICLModel.supported_feature_stypes` attribute denotes which feature semantic types a model accepts after preprocessing.
Semantic types outside this set need to be converted, dropped, or otherwise handled by the recipe before they reach the model.
For example, {py:class}`~sdm.models.TabICLv2` can only consume numerical features internally, so it is the recipe's job to convert any other semantic type into a numerical representation before it reaches the model, *e.g.*, via {py:class}`~sdm.processing.common.ToNumerical` on categorical columns.

Predictions are returned as a general {py:class}`~sdm.tensor.TableTensor`, where the output schema depends on the task, model, and postprocessing routine of the {py:class}`~sdm.processing.recipe.Recipe`:

- Classification predictions are generally returned as numerical probabilities, where each target category corresponds to one column in the output.
- Regression predictions are generally model-dependent.
  For example, {py:class}`~sdm.models.TabICLv2` outputs numerical quantiles named `"q001"` through `"q999"`, from which the (approximate) mean prediction can be derived via `out.numerical.mean(dim=-1)` and the median prediction is available via `out["q500"].numerical`.

Since predictions are returned as a {py:class}`~sdm.tensor.TableTensor`, you can zero-copy them to [`pandas`](https://pandas.pydata.org/docs), [`arrow`](https://arrow.apache.org/docs), or [`cudf`](https://docs.rapids.ai/api/cudf) via {py:meth}`~sdm.tensor.TableTensor.to_pandas`, {py:meth}`~sdm.tensor.TableTensor.to_arrow`, and {py:meth}`~sdm.tensor.TableTensor.to_cudf` for further downstream processing.

In order to simplify metric calculation (*e.g.*, via [`torchmetrics`](https://lightning.ai/docs/torchmetrics)), we provide helper functions in the [`sdm.evaluation`](api/evaluation) package to convert target columns to class indices and align prediction columns to them (see {py:func}`~sdm.evaluation.to_class_indices` and {py:func}`~sdm.evaluation.to_binary_class`).

## Ensembling

The interface of an {py:class}`~sdm.models.ICLModel` additionally supports estimator ensembling through the `num_estimators` argument in {py:meth}`~sdm.models.ICLModel.forward` and {py:meth}`~sdm.models.ICLModel.fit`.
When a recipe contains stochastic processors, such as {py:class}`~sdm.processing.common.ShuffleColumns`, preprocessing produces different transformed views of the same task, and model outputs on these views are stacked for postprocessing.

Beyond stochastic processors, ensembling can also provide distinct in-context examples per estimator.
By default, the leading dimension of higher-rank inputs is interpreted as the estimator dimension, which allows callers to customize the data seen by each estimator (*e.g.*, to scale to larger datasets):

```python
num_estimators = 4
rows_per_estimator = 1_000

row_index = torch.randperm(x.size(0), device=x.device)
row_index = row_index[:num_estimators * rows_per_estimator]
row_index = row_index.view(num_estimators, rows_per_estimator)

model(
    x_context=x_context[row_index],
    y_context=y_context[row_index],
    x_query=x_query.expand(num_estimators, *x_query.size()),
    num_estimators=None,
)
```

## Autocasting

An {py:class}`~sdm.models.ICLModel` does **not** enable mixed-precision autocasting by default.
Instead, the model respects the caller’s active PyTorch autocast context.
For example, to run the model forward pass in [`torch.float16`](https://docs.pytorch.org/docs/stable/tensor_attributes) mixed precision on CUDA with [`torch.amp.autocast()`](https://docs.pytorch.org/docs/stable/amp):

```python
with torch.amp.autocast("cuda", dtype=torch.float16):
    out = model(...)
```

Preprocessing and postprocessing routines remain outside the model’s autocast policy.
They will run with the dtypes of the model inputs.

## Attention Backends and Key/Value Cache Dtypes

Each attention layer of an {py:class}`~sdm.models.ICLModel` has its own attention backend and its own storage dtype for keys and values that it computes without gradients, *e.g.*, those cached by {py:meth}`~sdm.models.ICLModel.fit`.
By default, every layer uses PyTorch's scaled dot-product attention (`"torch"`) and leaves keys and values unquantized (`None`).
Models take both as `attention_backend` and `kv_cache_dtype` arguments, and {py:meth}`~sdm.models.ICLModel.set_attention` changes them and clears the fitted context.
Each takes one value for all layers, or a mapping from glob patterns over layer names to values, in which later patterns take precedence and `*` also matches dots.
For example, to store the cached keys and values of the in-context learning layers in FP8 and attend over them with FP8 matrix multiplications:

```python
icl = "*icl_block.layers.*"
model = sdm.models.KumoTabular(
    device="cuda",
    attention_backend={icl: "fp8"},
    kv_cache_dtype={icl: "fp8_per_head"},
)
```

| Backend   | Class                                      | Runs                                                          |
| --------- | ------------------------------------------ | ------------------------------------------------------------- |
| `"torch"` | {py:class}`~sdm.nn.TorchAttentionBackend`  | Every attention call                                          |
| `"fa3"`   | {py:class}`~sdm.nn.FlashAttention3Backend` | FP16/BF16 attention without masks on Hopper GPUs              |
| `"fp8"`   | {py:class}`~sdm.nn.FP8AttentionBackend`    | Inference over `"fp8_per_head"` keys and values without masks |

The key/value cache dtype `"fp8_per_head"` stores FP8 (E4M3) values with one scale per head.
Backends that cannot read them, such as `"torch"`, attend over dequantized values, which saves memory but not time.
A layer whose backend cannot run a call raises a `RuntimeError` instead of falling back to another backend.
New backends and key/value cache dtypes register their names with {py:meth}`~sdm.nn.AttentionBackend.register` and {py:meth}`~sdm.cache.KVCacheDType.register`.
The attention layers are named as follows:

| Model                                                | Attention layers                                                                                    |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `KumoTabular`, `TabICLv2`, `TabFM`, `KumoRelational` | `models.<task>.icl_block.layers.<i>.attn` (in-context learning) and `models.<task>.row_embedding.*` |
| `Chronos2`                                           | `model.icl_block.time_blocks.<i>.attn` and `model.icl_block.group_blocks.<i>.attn`                  |
| `TimesFM3`                                           | `model.icl_block.time_blocks.<i>.attn` and `model.icl_block.var_blocks.<i>.attn`                    |
| `KumoForecast`                                       | `model.icl.layers.<i>.attn` and `model.cross_channel.block.attn`                                    |

{py:func}`sdm.nn.set_attention` sets the same for the attention layers of any module.

## Context Selection

The context determines which labeled examples the model can use for prediction.
Its size and composition affect accuracy, memory use, and latency.
Using all available training rows as context is generally preferred, but may exceed your memory or latency budget.
When a smaller context is needed, useful selection strategies include:

- **Random sampling:** Use a representative subset as a baseline.
- **Stratified sampling:** Preserve class proportions or ensure rare classes are represented.
  If sampling changes class proportions, evaluate probability calibration on data with the expected deployment distribution.
- **Recency windows:** For changing data distributions, select examples from the period most relevant to the queries.
- **Retrieval:** Select relevant examples for each query, such as nearest neighbors.
  Query-specific contexts reduce opportunities to reuse cached context state.
- **Context ensembling:** Predict from several context samples and combine their predictions.
  This reduces the size of each context but increases total inference work.

Choose the strategy and context size using validation data, and include only labels that would be available at prediction time.

## Embeddings

Intermediate embeddings of an {py:class}`~sdm.models.ICLModel` can be captured by attaching a standard PyTorch hook at any child module, *e.g.*, via {py:meth}`torch.nn.Module.register_forward_pre_hook`.
For example, the following snippet records the query embeddings passed into the {py:class}`~sdm.models.TabICLv2` classification head:

```python
embeddings: list[torch.Tensor] = []

def embedding(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
    embeddings.append(args[0])

model = sdm.models.TabICLv2()
head = model.models["classification"].icl_block.head
handle = head.register_forward_pre_hook(embedding)
```

Such embeddings can be used for downstream analysis, such as clustering, retrieval, or similarity search.

(relational-context)=

## Relational Context

So far, we have described the single-table in-context learning paradigm.
A key design point of the `structured-data-models` package is that the same interface extends to relational prediction via the concept of {py:class}`~sdm.relational.RelatedTables`.
A {py:class}`~sdm.relational.RelatedTables` object provides additional relational context: a set of tables, relationships among those tables, and task links that act as entry points from rows in `x_context` and `x_query` into the related tables.
This gives foundation models extra context without changing the core ICL structure.

For example, a row in `x_context` or `x_query` might ask for a prediction about one entity at a particular time, such as whether a user will churn next month.
Through {py:class}`~sdm.relational.RelatedTables`, that row can be linked to the corresponding user record, that user's past behavior, and any other records connected through the relational schema.
The model can use this relational neighborhood as context for the prediction task, without requiring manual flattening of related information into one single wide table.

```{figure} images/graph_light.svg
:figclass: light-only
:width: 100%
```

```{figure} images/graph_dark.svg
:figclass: dark-only
:width: 100%
```

Specifically, {py:class}`~sdm.relational.RelatedTables` consist of three components:

- `tables`: mapping from table names to {py:class}`~sdm.tensor.TableTensor` objects containing the tabular data of related tables.
- `relationships`: (\[{py:class}`~sdm.relational.Relationship`\]): join relationships among the related tables.
  Supports single columns or composite keys.
- `task_links` (\[{py:class}`~sdm.relational.TaskLink`\]): entry points from rows in `x_context` and `x_query` into the related tables.
  Supports single columns or composite keys.

A {py:class}`~sdm.relational.Relationship` is defined by columns marked as {py:attr}`~sdm.Stype.id` semantic type.
An {py:attr}`~sdm.Stype.id` column can represent a primary key, a foreign key, or another identifier used to match rows.
Importantly, {py:attr}`~sdm.Stype.id` columns are used only to establish relationships among tables and are **not** used as input features during model processing:

```python
import sdm

x_context = sdm.TableTensor.from_columns(
    {"user_id": [0, 1, 2, 3]},
    stypes={"user_id": "id"},
    device="cuda",
)

related_context_tables = sdm.RelatedTables(
    tables={
        "users": sdm.TableTensor.from_columns(
            {"user_id": [0, 1, 2, 3], "age": [42, 23, 31, 26]},
            stypes={"user_id": "id", "age": "numerical"},
            device="cuda",
        ),
        "orders": sdm.TableTensor.from_columns(
            {
                "user_id": [0, 0, 1, 3, 3, 3],
                "amount": [9.99, 4.99, 15.0, 7.5, 12.0, 3.99],
            },
            stypes={"user_id": "id", "amount": "numerical"},
            device="cuda",
        ),
    },
    relationships=[{
        "left_table": "orders",
        "left_columns": "user_id",
        "right_table": "users",
        "right_columns": "user_id",
    }],
    task_links=[{
        "task_columns": "user_id",
        "table": "users",
        "table_columns": "user_id",
    }],
)
```

In some tasks, each row in `x_context` or `x_query` should receive its own disjoint relational context.
For example, two prediction rows may refer to the same user but different prediction times.
As such, each row should only be linked to the related records available at its prediction time, preventing temporal leakage.
{py:class}`~sdm.relational.RelatedTables` support this by allowing {py:class}`~sdm.relational.Relationship` and {py:class}`~sdm.relational.TaskLink` objects to be defined with composite keys.

For this, we add a primary-key column to `x_context` and `x_query`, and add the same value as a foreign key to every row in the {py:class}`~sdm.relational.RelatedTables` that belongs to that specific example.
This makes it possible to represent disjoint relational neighborhoods for different rows in `x_context` and `x_query` even when they refer to the same entity or share parts of the same local neighborhood.

```python
sdm.RelatedTables(
    tables=...,
    relationships=[{
        "left_table": "orders",
        "left_columns": ("task_id", "user_id"),
        "right_table": "users",
        "right_columns": ("task_id", "user_id"),
    }, ...],
    task_links=[{
        "task_columns": ("task_id", "user_id"),
        "table": "users",
        "table_columns": ("task_id", "user_id"),
    }],
)
```

{py:class}`~sdm.relational.RelatedTables` are then passed through the same ICL interface of the {py:class}`~sdm.models.ICLModel`:

```python
# Default in-context learning forward pass:
out = model(
    x_context=x_context,
    y_context=y_context,
    x_query=x_query,
    related_context_tables=related_context_tables,
    related_query_tables=related_query_tables,
)

# Fit+Predict forward pass:
model.fit(x_context, y_context, related_context_tables)
out = model.predict(x_query, related_query_tables)
```

The {py:attr}`~sdm.models.ICLModel.supports_related_tables` attribute denotes whether an {py:class}`~sdm.models.ICLModel` supports relational context.
For example, {py:class}`~sdm.models.KumoRelational` consumes the `x_context` and `x_query` together with related tables, propagates information through its induced relational subgraph, and then predicts the query rows from the labeled context rows.

To simplify the construction of {py:class}`~sdm.relational.RelatedTables`, we provide heterogeneous, temporally aware subgraph samplers with CPU and CUDA backends, based on [`pyg-lib`](https://github.com/pyg-team/pyg-lib) and [`cugraph`](https://docs.rapids.ai/api/cugraph), respectively.
Given rows from `x_context` or `x_query`, a sampler returns the reachable subset of related table rows up to a user-specified number of hops and neighbors.

```{note}
The full relational sampling and prediction flow, including temporal sampling, is shown in [`examples/relational/relbench`](https://github.com/NVIDIA/structured-data-models/tree/main/examples/relational/relbench).
```
