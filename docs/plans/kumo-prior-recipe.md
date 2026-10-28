# Kumo recipe overrides

Record only explicit settings and composition required in the final Kumo recipe to retain its task distribution and random draw sequence. Keep general API and implementation decisions in the journal and PR plans. Keep this document local and out of commits and pushes.

| Setting                         | Reusable default | Required Kumo setting | Reason                                                                                                                     |
| ------------------------------- | ---------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `max_correlated_cardinality`    | `None`           | `9`                   | Keep Kumo's extra cap on correlated category counts (D29).                                                                 |
| `independent_cardinality_ratio` | `0.0`            | `Uniform(-0.1, 1.1)`  | Keep Kumo's varying mixture of independent and correlated category-count draws, including the clipped endpoint mass (D32). |

The cap default changes from the source's `9` to `None`. The ratio default remains `0.0`, as in the source sampler; its explicit distribution is an existing Kumo recipe override that we must retain.

Both Kumo values are confirmed in the [original recipe](/Users/mjurkovic/work/kumo-scm/kumoscm/prior/kumo/prior.py:302) and [clean recipe](/Users/mjurkovic/work/sdm-train/sdm_train/prior/recipe.py:108).

## DAG sampler selection

Keep a single-option `Choice` around `CauchyDAGSampler(num_nodes=LogUniformInt(2, 32))`. Select the sampler before drawing the graph, using the same generator for both calls (D43):

```python
dag_samplers = Choice(
    CauchyDAGSampler(num_nodes=LogUniformInt(2, 32)),
)
dag_sampler = dag_samplers.sample_value(generator=generator)
dag = dag_sampler.sample(generator=generator)
```

Retain the selection even though there is only one option. The source `MixtureDAGSampler` advances the generator when selecting that option; calling the Cauchy sampler directly would skip this draw and change subsequent graph and prior values under the same seed. Keep this selection in the recipe, rather than adding an extra draw inside the reusable Cauchy sampler.

The singleton pool is present in the [original recipe](/Users/mjurkovic/work/kumo-scm/kumoscm/prior/kumo/prior.py:312) and [clean recipe](/Users/mjurkovic/work/sdm-train/sdm_train/prior/recipe.py:118); [original mixture selection](/Users/mjurkovic/work/kumo-scm/kumoscm/prior/kumo/mixture.py:52) performs the integer draw. The existing SDM `Choice` replacement matched source selection and subsequent generator state in the CPU reference probes recorded in the PR 4 plan. This is a recipe requirement for the later composition PR, not a new generic sampler default.
