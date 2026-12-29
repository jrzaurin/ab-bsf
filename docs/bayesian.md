# Bayesian

## How it works

A Bayesian test starts from what we believe about the metric before the experiment
(the *prior*) and updates it with the data (the *likelihood*). The result is the
*posterior*: how likely each value of the metric is, given both.

$$
\underbrace{P(\theta \mid \text{data})}_{\text{posterior}} \propto
\underbrace{P(\text{data} \mid \theta)}_{\text{likelihood}} \cdot
\underbrace{P(\theta)}_{\text{prior}}
$$

In general, the posterior has no simple formula and has to be approximated with a long
simulation (MCMC). Here, the prior of each model is chosen to match its likelihood, so
that the posterior belongs to the same family as the prior. This is called
*conjugacy*, and it makes the posterior exact and immediate. For example, for a
conversion rate with a $\text{Beta}(0.5, 0.5)$ prior, 110 conversions out of 1,000 users
give

$$
\text{Beta}(0.5 + 110, \; 0.5 + 890) = \text{Beta}(110.5, \; 890.5).
$$

Simulation is only needed at the end, to compare the variants. We take random samples
from the posterior of each one (Monte Carlo) and count, for example, how often the
treatment beats the control. The samples come directly from the exact posterior, so
they take a moment and there is no convergence to check.

The two delta models, for metrics with many zeros, combine two conjugate models: one
for how many values are not zero and another for how big they are. Both posteriors are
exact, and their samples are multiplied at the end.

## Tests and models

Each test has its own model, whose prior is shared by all variants. The tests explain
when to use them, and the models have the maths.

| Test | Model | Prior (default) | Compared metric |
| --- | --- | --- | --- |
| `BinaryBayesianTest` | `BetaBernoulli` | $p \sim \text{Beta}(0.5, 0.5)$ | $p$ |
| `NormalBayesianTest` | `NormalInverseGamma` | $\sigma^2 \sim \text{InvGamma}(a, b)$, $\mu \mid \sigma^2 \sim \mathcal{N}(m, \sigma^2 / w)$ | $\mu$ |
| `PoissonBayesianTest` | `GammaPoisson` | $\lambda \sim \text{Gamma}(0.1, 0.1)$ | $\lambda$ |
| `ExponentialBayesianTest` | `GammaExponential` | $\lambda \sim \text{Gamma}(0.1, 0.1)$ | $1 / \lambda$ |
| `DeltaNormalBayesianTest` | `DeltaNormal` | Beta for non-zeros, Normal-Inverse-Gamma for their values | $p \, \mu$ |
| `DeltaLognormalBayesianTest` | `DeltaLognormal` | Beta for positives, Normal-Inverse-Gamma for their logs | $p \, e^{\mu + \sigma^2 / 2}$ |
| `DiscreteBayesianTest` | `DirichletMultinomial` | $\pi \sim \text{Dir}(1/K, \dots, 1/K)$ | $\sum_k \pi_k c_k$ |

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
