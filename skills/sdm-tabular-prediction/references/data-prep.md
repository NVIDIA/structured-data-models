# Data preparation

These rules apply to both `KumoTabular` and `KumoRelational`. The [relational reference](relational.md) adds rules for keys, relationships and time columns.

## Semantic types

`sdm.infer_stypes` decides each column's semantic type from its dtype and values. Infer types on context rows and reuse the same mapping for the query; in relational data, infer once per table.

| Column                                   | Default inference                                                    | What to do                                                                                                                               |
| ---------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Numeric with more than 3 distinct values | `numerical`                                                          | Override to `categorical` if the values are codes, such as a store or plan ID used as a category                                         |
| Numeric with 3 or fewer distinct values  | `categorical`                                                        | Override to `numerical` if it is a measurement                                                                                           |
| String, boolean                          | `categorical`                                                        | Fine for low-cardinality labels; see IDs and free text below                                                                             |
| Date stored as a string                  | `categorical`                                                        | Parse with `pd.to_datetime` first                                                                                                        |
| Datetime                                 | `datetime`                                                           | `KumoTabular` drops it with a warning; derive numeric features or drop it. `KumoRelational` uses it, and time columns must be `datetime` |
| Row identifiers and keys                 | `categorical` (strings) or `numerical` (integers), used as features  | Tabular: exclude from features and keep separately to join predictions back. Relational: override every primary and foreign key to `id`  |
| Free text                                | `categorical` unless `text="infer"`; `text` columns are not consumed | Drop it, or derive numeric features if the user asks                                                                                     |
| Lists and other unsupported dtypes       | Raises `TypeError`                                                   | Pass `unsupported="drop"` or drop the column                                                                                             |

Override with `sdm.infer_stypes(df, overrides={"col": "categorical"})`. `id="drop"` and `text="drop"` remove columns detected as IDs or text; ID detection only matches column names containing `id` as a whole word (`user_id`, `userId`), so check other key columns by hand.

## Targets

- Classification: `categorical` target, including integer class labels. The labeled context must contain every class the model is expected to predict.
- Regression: `numerical` target.
- One target column per call. Run one call per target when the user wants several.

## Leakage

Exclude these from every feature table, and in relational data from every table, not only the task table:

- The target itself.
- Columns whose value is only known after the prediction time: outcome dates, closure or cancellation timestamps, final status, refunds or returns recorded after the event.
- Columns derived from the target: margins, ratios, rates, flags or ranks computed from it.

Decide by what a column means, not by its name alone, and list each exclusion with its reason before running. Fit any extra data-dependent preprocessing on context rows only.

## Splits

- Preserve a split the user supplied.
- For data with a time order, hold out later rows: context times come before query times, and no context label window extends past the earliest query prediction time. This applies to a supplied date cutoff too: rows just before the cutoff whose label covers a period after it, such as `spend_next_30d` or `units_next_week`, go in neither set. Report how many rows were left out.
- Keep query labels for scoring only; never pass them as features.
- Keep context and query schemas identical: same columns, order and semantic types. Build both from one DataFrame or one `TableTensor` split by a boolean mask so categorical columns share categories.
