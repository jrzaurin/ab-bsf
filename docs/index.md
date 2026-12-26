# ab-bsf

Bayesian and frequentist A/B testing in one package: plan an experiment, then
analyse it with whichever school you prefer. Bayesian and frequentist, and best
friends.

| | Bayesian | Frequentist |
| --- | --- | --- |
| **Design** | — | Sample size, power, minimum detectable effect and test duration for binary, continuous and zero-inflated lognormal metrics |
| **Analysis** | Conjugate models for conversions, normal, Poisson, exponential, delta-normal, delta-lognormal and categorical metrics: posterior means, credible intervals, probability of being best, expected loss, relative differences | Welch t-tests with CUPED and winsorization, a two-part test for zero-inflated metrics, difference-in-differences, fixed and mixed effects regressions, multiple-testing correction |

The Bayesian side is an adaptation of
[bayesian-testing](https://github.com/Matt52/bayesian-testing) by
[Matus Baniar](https://github.com/Matt52) (MIT licence). Credit for its
conjugate models goes to him; ab-bsf reorganises them into one model per
likelihood, with a prior shared by all variants and fitted from historical data.

## Installation

Not on PyPI yet. From a clone of the
[repository](https://github.com/jrzaurin/ab-bsf) (Python 3.11+):

```bash
pip install .
```

## Which model?

Pick the model that matches what you measure per user (or per session).

| Metric | Use it for | Bayesian | Frequentist design |
| --- | --- | --- | --- |
| Binary | Yes/no outcomes: conversion, sign-up, click-through, churn | `BinaryBayesianTest` | `BinaryFrequentistTest` |
| Normal | Continuous values without a heavy tail: satisfaction score, basket size, log of page load time | `NormalBayesianTest` | `ContinuousFrequentistTest` |
| Poisson | Counts: page views, items added to cart, support tickets | `PoissonBayesianTest` | `ContinuousFrequentistTest` |
| Exponential | Waiting times: time to first purchase, time between visits | `ExponentialBayesianTest` | `ContinuousFrequentistTest` |
| Delta-normal | Mostly zeros, otherwise any real value: profit per visitor after refunds and costs | `DeltaNormalBayesianTest` | `ContinuousFrequentistTest` |
| Delta-lognormal | Mostly zeros, otherwise positive and right-skewed: revenue per visitor, spend per user | `DeltaLognormalBayesianTest` | `DeltaLognormalFrequentistTest` |
| Categorical | One of a few outcomes, each with a value: 1–5 star rating, chosen pricing plan | `DiscreteBayesianTest` | `ContinuousFrequentistTest` |

For frequentist analysis, `t_test` handles any of these metrics, and
`t_test_delta_lognormal` the zero-inflated ones.

## A first test

```python
from ab_bsf.bayesian.experiments import BinaryBayesianTest

test = BinaryBayesianTest()
test.add_variant_data_agg("control", totals=1000, positives=110)
test.add_variant_data_agg("treatment", totals=1000, positives=150)
test.probabs_of_being_best(sim_count=20000, seed=1)
# {'control': 0.0038, 'treatment': 0.9962}
```

Continue with the [Bayesian](bayesian.md) or [Frequentist](frequentist.md)
guide, or browse the API reference.
