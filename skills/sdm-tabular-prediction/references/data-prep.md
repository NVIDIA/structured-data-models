# Data preparation

These rules apply to both `KumoTabular` and `KumoRelational`. The [relational reference](relational.md) adds rules for keys, relationships and time columns.

## Semantic types

`sdm.infer_stypes` decides each column's semantic type from its dtype and values. Infer types on context rows and reuse the same mapping for the query; in relational data, infer once per table.

| Column                                                                            | Default inference                                                                | What to do                                                                                                                              |
| --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Numeric with 2 or 3 distinct values (nulls count) in a table of at least 151 rows | `categorical`                                                                    | Override to `numerical` if it is a measurement                                                                                          |
| Other numeric                                                                     | `numerical`                                                                      | Override to `categorical` for codes, such as a store or plan ID used as a category, and for 0/1 flags in tables under 151 rows          |
| String, boolean                                                                   | `categorical`                                                                    | Fine for low-cardinality labels; see IDs and free text below                                                                            |
| Date stored as a string                                                           | `categorical`                                                                    | Parse with `pd.to_datetime` first                                                                                                       |
| Datetime                                                                          | `datetime`                                                                       | `KumoTabular` does not use it; derive numeric features or drop it. `KumoRelational` uses it, and time columns must be `datetime`        |
| Row identifiers and keys                                                          | `categorical` (strings) or `numerical` (integers), used as features              | Tabular: exclude from features and keep separately to join predictions back. Relational: override every primary and foreign key to `id` |
| Free text                                                                         | `categorical` unless `text="infer"`; `text` columns are not used by these models | Drop it, or derive numeric features if the user asks                                                                                    |
| Lists and other unsupported dtypes                                                | Raises `TypeError`                                                               | Pass `unsupported="warn"` to drop them with a warning, and report which columns were dropped                                            |

Override with `sdm.infer_stypes(df, overrides={"col": "categorical"})`. `id="drop"` and `text="drop"` remove columns detected as IDs or text; ID detection only matches column names containing `id` as a whole word (`user_id`, `userId`), so check other key columns by hand.

Check the final mapping for `datetime` and `text` feature columns before running a model that does not use them. SDM warns about such columns only once per Python process, so a repeated run shows no warning.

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

- For data with a time order, hold out later rows: context times come before query times.
- When labels cover a window after each row's time, such as `spend_next_30d` or `units_next_week`, a context row is usable only if its window ends by the cutoff date, or by the earliest query time when there is no cutoff date. Rows just before the cutoff whose window overlaps the holdout go in neither set. Report how many rows were left out.
- Preserve a split the user supplied. A supplied cutoff date still gets the label-window rule above. For tables the user already split, keep the rows as given, but if context label windows overlap the earliest query time, report the overlap and the rows affected and ask before dropping them. If the label window or the row times are unknown, say the overlap could not be checked.
- Keep query labels for scoring only; never pass them as features.
- Keep context and query schemas identical: same columns, order and semantic types. Build both with one `feature_stypes` mapping inferred on the context; their category sets may differ.
