from typing import Any

import numpy as np

from ab_bsf.bayesian.models.base import ConjugateModel, Data, Statistics

WEAK = 0.1


class _GammaModel(ConjugateModel):
    """Shared part of the models with a Gamma prior on a rate."""

    def __init__(self, a_prior: float = WEAK, b_prior: float = WEAK) -> None:
        if a_prior <= 0 or b_prior <= 0:
            raise ValueError("Both [a_prior, b_prior] have to be positive numbers.")
        self.prior: dict[str, Any] = {"a_prior": a_prior, "b_prior": b_prior}

    def validate(self, statistics: Statistics) -> None:
        if statistics["totals"] <= 0:
            raise ValueError(
                "Input variable 'totals' is expected to be positive integer."
            )
        if statistics["sum_values"] < 0:
            raise ValueError(
                "Input variable 'sum_values' is expected to be non-negative number."
            )

    def n_observations(self, statistics: Statistics) -> float:
        return statistics["totals"]

    def observed(self, statistics: Statistics) -> dict[str, Any]:
        totals, total_value = statistics["totals"], statistics["sum_values"]
        return {
            "totals": totals,
            "sum_values": round(total_value, 5),
            "observed_average": round(total_value / totals, 5),
        }

    def _summarize_non_negative(self, data: Data) -> np.ndarray:
        x = np.asarray(data, dtype=float)
        if x.size == 0:
            raise ValueError("Data of added variant needs to have some observations.")
        if (x < 0).any():
            raise ValueError("Input data needs to be a list of non-negative numbers.")
        return x


class GammaPoisson(_GammaModel):
    r"""
    Model for counts, e.g. purchases per user, with a Gamma prior on the average count
    $\lambda$. See ``ConjugateModel`` for the methods.

    With $n$ observations (``totals``), $y = (y_1, \dots, y_n)$, that add up to $s$
    (``sum_values``):

    $$
    \begin{aligned}
    \text{Likelihood:} \quad & y_i \mid \lambda \sim \text{Poisson}(\lambda) \\
    \text{Prior:} \quad & \lambda \sim \text{Gamma}(a, b) \\
    \text{Posterior:} \quad & \lambda \mid y \sim \text{Gamma}(a + s, \; b + n)
    \end{aligned}
    $$

    The Gamma is the *conjugate* prior of the Poisson, which means that the posterior is
    another Gamma. This happens because the prior and the likelihood have the same shape
    as functions of $\lambda$, so multiplying them only adds up the exponents:

    $$
    \underbrace{\lambda^{s} e^{-n \lambda}}_{\text{likelihood}} \cdot
    \underbrace{\lambda^{a - 1} e^{-b \lambda}}_{\text{prior}}
    = \lambda^{a + s - 1} e^{-(b + n) \lambda}
    $$

    The posterior mean is an average of the prior mean and the observed one, each with
    the weight of its number of observations:

    $$
    E[\lambda \mid y] = \frac{a + s}{b + n}
    = \frac{b \, \frac{a}{b} + n \, \frac{s}{n}}{b + n}
    $$

    The Poisson assumes that the variance of the counts is equal to their mean. If it is
    larger, which is common, the posterior is too narrow. See ``PoissonBayesianTest``.

    Choosing the prior
    ------------------
    Read $a$ as the events counted in $b$ observations before the experiment. The prior
    is then worth $b$ observations, with a mean of $a / b$. For example,
    $\text{Gamma}(20, 10)$ is worth 10 users who made 20 purchases, i.e. 2 each.

    The default, $\text{Gamma}(0.1, 0.1)$, is worth 0.1 observations, so the data
    decides. It also adds 0.1 events to each variant, which only matters if there are
    very few: with 1 event in total, the estimate is 10% too high.

    ``prior_fraction`` (see ``BayesianTest``) reduces the weight of the prior without
    changing its mean. For example, to make $\text{Gamma}(10000, 5000)$ worth 200 users
    instead of 5,000, both parameters are multiplied by $200 / 5000$, which gives
    $\text{Gamma}(400, 200)$. The mean is still 2 purchases per user.

    Parameters
    ----------
    a_prior : float, default 0.1
        $a$, the events of the prior. It has to be positive.
    b_prior : float, default 0.1
        $b$, the observations of the prior. It has to be positive.

    Examples
    --------
    300 purchases by 100 users, with a prior of 2 purchases per user that is worth 10
    users. The estimate is a bit below the observed mean, which is 3:

    >>> model = GammaPoisson(a_prior=20, b_prior=10)
    >>> posterior_mean = model.posterior_mean({"totals": 100, "sum_values": 300})
    >>> round(posterior_mean, 2)
    2.91
    """

    def summarize(self, data: Data) -> Statistics:
        x = self._summarize_non_negative(data)
        if not np.all(np.mod(x, 1) == 0):
            raise ValueError("Input data needs to be non-negative integers.")
        return {"totals": int(x.size), "sum_values": float(x.sum())}

    def fit_priors(self, historical: Data) -> "GammaPoisson":
        """
        Set the prior to the posterior of the historical data, starting from
        Gamma(0.1, 0.1).

        Parameters
        ----------
        historical : Data
            One count per observation.

        Returns
        -------
        self : GammaPoisson
            The same model, with the new prior in ``self.prior``.
        """
        statistics = self.summarize(historical)
        self.prior = {
            "a_prior": statistics["sum_values"] + WEAK,
            "b_prior": statistics["totals"] + WEAK,
        }
        return self

    def weighted(self, weight: float) -> "GammaPoisson":
        # b_prior is the exposure, in observations
        scale = weight / self.prior["b_prior"]
        return GammaPoisson(
            self.prior["a_prior"] * scale, self.prior["b_prior"] * scale
        )

    def posterior_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        a, b = self.prior["a_prior"], self.prior["b_prior"]
        return rng.gamma(
            a + statistics["sum_values"], 1 / (b + statistics["totals"]), sim_count
        )

    def posterior_mean(self, statistics: Statistics) -> float:
        a, b = self.prior["a_prior"], self.prior["b_prior"]
        return (a + statistics["sum_values"]) / (b + statistics["totals"])


class GammaExponential(_GammaModel):
    r"""
    Model for durations, e.g. minutes until the first purchase, with a Gamma prior on
    the rate $\lambda$. The metric that is compared is the mean duration, $1 / \lambda$.
    See ``ConjugateModel`` for the methods.

    With $n$ observations (``totals``), $y = (y_1, \dots, y_n)$, that add up to $s$
    (``sum_values``):

    $$
    \begin{aligned}
    \text{Likelihood:} \quad & y_i \mid \lambda \sim \text{Exponential}(\lambda) \\
    \text{Prior:} \quad & \lambda \sim \text{Gamma}(a, b) \\
    \text{Posterior:} \quad & \lambda \mid y \sim \text{Gamma}(a + n, \; b + s)
    \end{aligned}
    $$

    $\lambda$ is the number of events per unit of time: if the mean duration is 20
    minutes, $\lambda$ is $1 / 20$ per minute.

    The Gamma is the *conjugate* prior of the Exponential, which means that the
    posterior is another Gamma. This happens because the prior and the likelihood have
    the same shape as functions of $\lambda$, so multiplying them only adds up the
    exponents:

    $$
    \underbrace{\lambda^{n} e^{-s \lambda}}_{\text{likelihood}} \cdot
    \underbrace{\lambda^{a - 1} e^{-b \lambda}}_{\text{prior}}
    = \lambda^{a + n - 1} e^{-(b + s) \lambda}
    $$

    The samples of the mean duration are $1 / \lambda$ for each sample of $\lambda$. Its
    posterior mean is exact:

    $$
    E\left[\frac{1}{\lambda} \mid y\right] = \frac{b + s}{a + n - 1}
    $$

    The Exponential assumes that the standard deviation of the durations is equal to
    their mean. If it is larger, the posterior is too narrow. See
    ``ExponentialBayesianTest``.

    Choosing the prior
    ------------------
    Read $a$ as the number of observations seen before the experiment, e.g. users, and
    $b$ as the sum of their durations. The prior is then worth $a$ observations, with a
    mean of $b / (a - 1)$, if $a > 1$. For example, $a = 11$ and $b = 300$ is a prior mean
    of 30 minutes.

    The default, $\text{Gamma}(0.1, 0.1)$, is worth only 0.1 observations, so the data
    decides. Be careful in two cases, where the estimate is too high:

    - **Few observations.** If 5 users take 20 minutes on average, the estimate is 24.4
      minutes. With 10 users it is 22.0, and with 50, 20.4.
    - **Very small durations.** The default adds 0.1 to the sum of the durations, in the
      units of the data. If 100 users take 0.001 hours on average, the sum is 0.1 hours,
      so the prior doubles it and the estimate is 0.002. To avoid it, use smaller units,
      e.g. seconds, or a smaller ``b_prior``.

    ``prior_fraction`` (see ``BayesianTest``) reduces the weight of the prior without
    changing its mean. For example, to make $\text{Gamma}(5000, 100000)$ worth 200
    users instead of 5,000, both parameters are multiplied by $200 / 5000$, which gives
    $\text{Gamma}(200, 4000)$. The mean is still about 20 minutes.

    Parameters
    ----------
    a_prior : float, default 0.1
        $a$, the number of observations of the prior. It has to be positive.
    b_prior : float, default 0.1
        $b$, the sum of their durations, in the units of the data. It has to be
        positive.

    Examples
    --------
    100 durations with a mean of 20 minutes, and a prior mean of 30. The estimate is a
    bit above the observed mean:

    >>> model = GammaExponential(a_prior=11, b_prior=300)
    >>> posterior_mean = model.posterior_mean({"totals": 100, "sum_values": 2000})
    >>> round(posterior_mean, 2)
    20.91
    """

    def summarize(self, data: Data) -> Statistics:
        x = self._summarize_non_negative(data)
        return {"totals": int(x.size), "sum_values": float(x.sum())}

    def fit_priors(self, historical: Data) -> "GammaExponential":
        """
        Set the prior to the posterior of the historical data, starting from
        Gamma(0.1, 0.1).

        Parameters
        ----------
        historical : Data
            One duration per observation.

        Returns
        -------
        self : GammaExponential
            The same model, with the new prior in ``self.prior``.
        """
        statistics = self.summarize(historical)
        self.prior = {
            "a_prior": statistics["totals"] + WEAK,
            "b_prior": statistics["sum_values"] + WEAK,
        }
        return self

    def weighted(self, weight: float) -> "GammaExponential":
        # a_prior is the number of events
        scale = weight / self.prior["a_prior"]
        return GammaExponential(
            self.prior["a_prior"] * scale, self.prior["b_prior"] * scale
        )

    def posterior_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        a, b = self.prior["a_prior"], self.prior["b_prior"]
        rate = rng.gamma(
            a + statistics["totals"], 1 / (b + statistics["sum_values"]), sim_count
        )
        return np.reciprocal(rate)

    def posterior_mean(self, statistics: Statistics) -> float:
        a, b = self.prior["a_prior"], self.prior["b_prior"]
        return (b + statistics["sum_values"]) / (a + statistics["totals"] - 1)
