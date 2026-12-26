# Bayesian

Each experiment class pairs a likelihood with its conjugate model, and the model
(with its prior) is shared by all variants.

| Experiment | Model | Prior (default) | Compared metric |
| --- | --- | --- | --- |
| `BinaryBayesianTest` | `BetaBernoulli` | $p \sim \text{Beta}(0.5, 0.5)$ | $p$ |
| `NormalBayesianTest` | `NormalInverseGamma` | $\sigma^2 \sim \text{InvGamma}(a, b)$, $\mu \mid \sigma^2 \sim \mathcal{N}(m, \sigma^2 / w)$ | $\mu$ |
| `PoissonBayesianTest` | `GammaPoisson` | $\lambda \sim \text{Gamma}(0.1, 0.1)$ | $\lambda$ |
| `ExponentialBayesianTest` | `GammaExponential` | $\lambda \sim \text{Gamma}(0.1, 0.1)$ | $1 / \lambda$ |
| `DeltaNormalBayesianTest` | `DeltaNormal` | Beta for non-zeros, Normal-Inverse-Gamma for their values | $p \, \mu$ |
| `DeltaLognormalBayesianTest` | `DeltaLognormal` | Beta for positives, Normal-Inverse-Gamma for their logs | $p \, e^{\mu + \sigma^2 / 2}$ |
| `DiscreteBayesianTest` | `DirichletMultinomial` | $\pi \sim \text{Dir}(1, \dots, 1)$ | $\sum_k \pi_k c_k$ |

For example, with `BetaBernoulli` a variant with $n$ observations and $x$
conversions has posterior

$$
p \mid x \sim \text{Beta}(a + x, \; b + n - x).
$$

## Evaluating a test

```python
from ab_bsf.bayesian.experiments import BinaryBayesianTest

test = BinaryBayesianTest()
test.add_variant_data_agg("control", totals=1000, positives=110)
test.add_variant_data_agg("treatment", totals=1000, positives=150)

test.probabs_of_being_best(sim_count=20000, seed=1)
# {'control': 0.0038, 'treatment': 0.9962}
test.evaluate(seed=1)
# one dict per variant: posterior_mean, credible_interval,
# relative_difference, prob_being_best, expected_loss, ...
```

The prior is uninformative unless you pass a model with your own, e.g.
`BinaryBayesianTest(BetaBernoulli(a_prior=2, b_prior=8))`.

## Priors from historical data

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
