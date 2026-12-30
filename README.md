<p align="center">
  <img src="https://raw.githubusercontent.com/jrzaurin/ab-bsf/main/docs/images/logo.svg" alt="ab-bsf logo" width="200">
</p>

[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/)
[![ci](https://github.com/jrzaurin/ab-bsf/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jrzaurin/ab-bsf/actions/workflows/ci.yml)
[![docs](https://github.com/jrzaurin/ab-bsf/actions/workflows/docs.yml/badge.svg?branch=main)](https://jrzaurin.github.io/ab-bsf/)
[![codecov](https://codecov.io/gh/jrzaurin/ab-bsf/branch/main/graph/badge.svg)](https://codecov.io/gh/jrzaurin/ab-bsf)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Maintained? yes](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://github.com/jrzaurin/ab-bsf/graphs/commit-activity)
[![contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](https://github.com/jrzaurin/ab-bsf/issues)

# ab-bsf

Bayesian and frequentist A/B testing in one package: plan an experiment, then
analyse it with whichever school you prefer.

[Documentation](https://jrzaurin.github.io/ab-bsf/).

| | Bayesian | Frequentist |
| --- | --- | --- |
| **Design** | — | Sample size, power, minimum detectable effect and test duration for binary, continuous and zero-inflated lognormal metrics |
| **Analysis** | Conjugate models for conversions, normal, Poisson, exponential, delta-normal, delta-lognormal and categorical metrics: posterior means, credible intervals, probability of being best, expected loss, relative differences | Welch t-tests with CUPED and winsorization, a two-part test for zero-inflated metrics, difference-in-differences, fixed and mixed effects regressions, multiple-testing correction |

## Installation

Not on PyPI yet. From a clone of the repository (Python 3.11+):

```bash
pip install .            # or: uv sync --extra dev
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

## Quick tour

### Bayesian

```python
from ab_bsf.bayesian.experiments import BinaryBayesianTest

test = BinaryBayesianTest()
test.add_variant_data_agg("control", totals=1000, positives=110)
test.add_variant_data_agg("treatment", totals=1000, positives=150)

test.probabs_of_being_best(
    sim_count=20000, seed=1
)  # {'control': 0.0038, 'treatment': 0.9962}
test.evaluate(seed=1)  # one dict per variant: posterior_mean, credible_interval,
# relative_difference, prob_being_best, expected_loss, ...
```

Each experiment class pairs a likelihood with its conjugate model (in
`ab_bsf.bayesian.models`), shared by all variants. The prior is uninformative unless you pass a model with your own, e.g.
`BinaryBayesianTest(BetaBernoulli(a_prior=2, b_prior=8))`.

### Priors from historical data

To use historical data as the prior, fit it with `fit_priors`. At analysis time,
`prior_fraction` sets how much it weighs: `0.2` makes the prior worth 20% of the
observations of the average variant.

```python
from ab_bsf.bayesian.experiments import DeltaLognormalBayesianTest

test = DeltaLognormalBayesianTest().fit_priors(historical_revenue)
test.add_variant_data("control", control_revenue)
test.add_variant_data("treatment", treatment_revenue)
test.evaluate(seed=1, prior_fraction=0.2)
```

The fitted prior is in `test.model.prior`, and `evaluate` leaves it unchanged, so
you can re-evaluate with other fractions.

### Frequentist design

```python
from ab_bsf.frequentist.experiments import BinaryFrequentistTest

design = BinaryFrequentistTest(n1=1000, p1=0.05, p1_observed_var=0.0475)
design.sample_size_given_power(p2=0.10)  # (172, 172)
design.minimum_detectable_effect()  # (relative MDE, p2_min) at n1
design.test_duration(daily_observations=100, mde=0.3)  # dict, "duration_days": 10.0
design.mde_given_duration(daily_observations=100, days=14)  # dict, "mde_relative": 0.35
```

`ContinuousFrequentistTest` and `DeltaLognormalFrequentistTest` expose the same
methods. Pass `n_variants` for a Bonferroni-corrected multi-arm design.

### Frequentist analysis

```python
from ab_bsf.datasets import make_conversion_data, make_did_data
from ab_bsf.frequentist.metrics import t_test, t_test_did

df = make_conversion_data()  # synthetic data
t_test(df, "conversion")["treatment_vs_control"]
# {'mean_differences': 0.0085, 'relative_difference': 0.0697, 'p_values': 0.0012, ...}

t_test_did(make_did_data(), "post", "pre")  # per-user pre/post changes
```

By default, the frequentist tests are one-sided (`alternative="larger"`: is the
treatment better?) with alpha 0.1 and 90% confidence, so `ci_upper` is `inf`.

The t-tests return `{"<group>_vs_<reference>": {metric: value}}`. The regressions
return the fitted `statsmodels` model; use `summarise_treatment_effects` to get the
effects. The reference group defaults to `"control"`, or the first group
alphabetically.

## Examples

Two experiments from the plan to the decision, each analysed with both schools:

- [Conversion](https://github.com/jrzaurin/ab-bsf/blob/main/examples/conversion.ipynb):
  what a p-value and a probability of being best tell you about the same data.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jrzaurin/ab-bsf/blob/main/examples/conversion.ipynb)
- [Revenue per visitor](https://github.com/jrzaurin/ab-bsf/blob/main/examples/revenue.ipynb):
  do more visitors buy, or do the buyers spend more?
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jrzaurin/ab-bsf/blob/main/examples/revenue.ipynb)

And how to read the output of the regressions, with fixed and mixed effects:

- [Regressions](https://github.com/jrzaurin/ab-bsf/blob/main/examples/regressions.ipynb):
  what to use when the days are very different from each other.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jrzaurin/ab-bsf/blob/main/examples/regressions.ipynb)

## Development

```bash
uv sync --all-extras
uv run pytest            # unit tests and doctests
uv run ./code_style.sh   # ruff, mypy
uv run zensical serve    # docs at http://localhost:8000
```

## To do

Contributions are welcome, for example:

- **More examples:** difference-in-differences, CUPED, and experiments where the
  same user has several sessions or appears on several days.
- **Readable representations of the classes** (`__repr__`), e.g. with the prior and
  the variants of `BinaryBayesianTest`.
- **Sequential testing:** valid results when the experiment is checked every day,
  instead of only at the end.
- **Bayesian regressions**, e.g. with PyMC as an optional dependency: fixed and
  mixed effects, for revenue and conversion.

## Acknowledgements

The Bayesian side is inspired by
[bayesian-testing](https://github.com/Matt52/bayesian-testing) (MIT, © Matus
Baniar), however, ab-bsf has its own structure: one conjugate model per
likelihood, a prior shared by all variants, and priors fitted from historical
data.

## License

[MIT](https://github.com/jrzaurin/ab-bsf/blob/main/LICENSE)
