import copy
from typing import Any

import numpy as np

from ab_bsf.bayesian.models.base import ConjugateModel, Data, Statistics
from ab_bsf.bayesian.models.beta_bernoulli import JEFFREYS, BetaBernoulli
from ab_bsf.bayesian.models.normal_inverse_gamma import NormalInverseGamma


class DeltaNormal(ConjugateModel):
    r"""
    Model for data with many zeros whose other values can be positive or negative, e.g.
    profit per visitor after refunds and costs. See ``ConjugateModel`` for the methods.

    It splits the data of a variant into two parts, each with its own conjugate model:

    1. **How many values are not zero**, with ``BetaBernoulli``. The parameter is $p$,
       the probability that a value is not zero.
    2. **How big those values are**, with ``NormalInverseGamma``. The parameters are
       their mean, $\mu$, and their variance, $\sigma^2$.

    For observation $i$:

    $$
    y_i =
    \begin{cases}
    0 & \text{with probability } 1 - p \\
    z_i, \quad z_i \sim \mathcal{N}(\mu, \sigma^2) & \text{with probability } p
    \end{cases}
    $$

    With $n$ observations (``totals``), $y = (y_1, \dots, y_n)$, of which $k$ are not zero
    (``non_zeros``):

    $$
    \begin{aligned}
    \text{Likelihood:} \quad & k \mid p \sim \text{Binomial}(n, p) \\
    & z_i \mid \mu, \sigma^2 \sim \mathcal{N}(\mu, \sigma^2) \\
    \text{Prior:} \quad & p \sim \text{Beta}(a_{beta}, b_{beta}) \\
    & \mu, \sigma^2 \sim \text{NIG}(m, w, a, b) \\
    \text{Posterior:} \quad & p \mid y \sim
    \text{Beta}(a_{beta} + k, \; b_{beta} + n - k) \\
    & \mu, \sigma^2 \mid y \sim \text{NIG}(m_{post}, w_{post}, a_{post}, b_{post})
    \end{aligned}
    $$

    NIG is the Normal-Inverse-Gamma. ``NormalInverseGamma`` has the formulas of its
    posterior, which here only uses the $k$ non-zero values.

    The metric that is compared is the mean per observation, including the zeros:

    $$
    \theta = p \, \mu
    $$

    The posteriors of $p$ and $\mu$ have a formula, and so does the posterior mean of
    $\theta$, because $p$ and $\mu$ are independent:

    $$
    E[\theta \mid y] = E[p \mid y] \cdot E[\mu \mid y]
    $$

    Everything else about $\theta$ (credible intervals, probability of being best,
    expected loss and relative difference) comes from its samples, which are obtained by
    multiplying those of $p$ and $\mu$.

    If a variant has no non-zero values, its metric is 0, whatever the prior.

    Weight of the prior
    -------------------
    With ``prior_fraction`` (see ``BayesianTest``), the prior of the first part is worth
    $w$ observations. The second part only has the non-zero values, so its prior is
    worth $w$ times the share of non-zero values in the prior,
    $a_{beta} / (a_{beta} + b_{beta})$. For example, if 30% of the historical values are
    not zero, a weight of 200 users is 200 for the first part and 60 for the second.

    Parameters
    ----------
    a_prior_beta : float, default 0.5
        $a_{beta}$, from the prior of $p$: non-zero values. See ``BetaBernoulli``.
    b_prior_beta : float, default 0.5
        $b_{beta}$, from the prior of $p$: zeros.
    m_prior : float, default 1
        Prior mean of the non-zero values. See ``NormalInverseGamma`` for this and the
        next three.
    a_prior_ig : float, default 0
        $a$ of the prior of the variance.
    b_prior_ig : float, default 0
        $b$ of the prior of the variance.
    w_prior : float, default 0.01
        Weight of ``m_prior``, in number of non-zero values. The default is very low, so
        ``m_prior`` hardly moves the mean.

    Examples
    --------
    Ten visitors, of which two bought something and one asked for a refund:

    >>> model = DeltaNormal()
    >>> statistics = model.summarize([0, 0, 0, 0, 0, 0, 20, -5, 30, 0])
    >>> statistics["totals"], statistics["non_zeros"], statistics["sum_values"]
    (10, 3, 45.0)
    >>> posterior_mean = model.posterior_mean(statistics)
    >>> round(posterior_mean, 2)
    4.76
    """

    count_key = "non_zeros"
    magnitude_keys = ("sum_values", "sum_values_2")

    def __init__(
        self,
        a_prior_beta: float = JEFFREYS,
        b_prior_beta: float = JEFFREYS,
        m_prior: float = 1,
        a_prior_ig: float = 0,
        b_prior_ig: float = 0,
        w_prior: float = 0.01,
    ) -> None:
        self.non_zero_rate = BetaBernoulli(a_prior_beta, b_prior_beta)
        self.magnitude = NormalInverseGamma(m_prior, a_prior_ig, b_prior_ig, w_prior)

    @property
    def prior(self) -> dict[str, Any]:
        return {
            "a_prior_beta": self.non_zero_rate.prior["a_prior"],
            "b_prior_beta": self.non_zero_rate.prior["b_prior"],
            **self.magnitude.prior,
        }

    def summarize(self, data: Data) -> Statistics:
        x = np.asarray(data, dtype=float)
        if x.size == 0:
            raise ValueError("Data of added variant needs to have some observations.")
        non_zero = x[x != 0]
        return {
            "totals": int(x.size),
            "non_zeros": int(non_zero.size),
            "sum_values": float(non_zero.sum()),
            "sum_values_2": float((non_zero**2).sum()),
        }

    def validate(self, statistics: Statistics) -> None:
        self.non_zero_rate.validate(self._parts(statistics)[0])

    def fit_priors(self, historical: Data) -> "DeltaNormal":
        """
        Set the prior of both parts from historical data: the first one from the share
        of non-zero values, and the second one from the values themselves (their logs in
        ``DeltaLognormal``).

        Parameters
        ----------
        historical : Data
            One value per observation, including the zeros. It needs at least two
            non-zero values.

        Returns
        -------
        self : DeltaNormal
            The same model, with the new prior in ``self.prior``.
        """
        x = np.asarray(historical, dtype=float)
        non_zero = self._non_zero(x)
        self.magnitude.fit_priors(self._magnitude_values(x[non_zero]))
        self.non_zero_rate.fit_priors(non_zero.astype(int))
        return self

    def weighted(self, weight: float) -> "DeltaNormal":
        a, b = self.non_zero_rate.prior["a_prior"], self.non_zero_rate.prior["b_prior"]
        weighted = copy.copy(self)
        weighted.non_zero_rate = self.non_zero_rate.weighted(weight)
        weighted.magnitude = self.magnitude.weighted(weight * a / (a + b))
        return weighted

    def n_observations(self, statistics: Statistics) -> float:
        return statistics["totals"]

    def observed(self, statistics: Statistics) -> dict[str, Any]:
        totals, non_zeros = statistics["totals"], statistics["non_zeros"]
        total_value = statistics["sum_values"]
        return {
            "totals": totals,
            "non_zeros": non_zeros,
            "sum_values": round(total_value, 5),
            "avg_values": round(total_value / totals, 5),
            "avg_non_zero_values": (
                round(total_value / non_zeros, 5) if non_zeros else 0.0
            ),
        }

    def posterior_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        counts, magnitudes = self._parts(statistics)
        rates = self.non_zero_rate.posterior_samples(counts, sim_count, rng)
        if magnitudes["totals"] == 0:
            return np.zeros(sim_count)
        return rates * self._magnitude_samples(magnitudes, sim_count, rng)

    def posterior_mean(self, statistics: Statistics) -> float:
        counts, magnitudes = self._parts(statistics)
        if magnitudes["totals"] == 0:
            return 0.0
        rate = self.non_zero_rate.posterior_mean(counts)
        return rate * self._magnitude_mean(magnitudes)

    def _non_zero(self, x: np.ndarray) -> np.ndarray:
        return x != 0

    def _magnitude_values(self, non_zero_values: np.ndarray) -> np.ndarray:
        return non_zero_values

    def _magnitude_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        return self.magnitude.posterior_samples(statistics, sim_count, rng)

    def _magnitude_mean(self, statistics: Statistics) -> float:
        return self.magnitude.posterior_mean(statistics)

    def _parts(self, statistics: Statistics) -> tuple[Statistics, Statistics]:
        """Statistics of the Beta part and of the Normal part."""
        non_zeros = statistics[self.count_key]
        sums, sums_2 = (statistics[key] for key in self.magnitude_keys)
        return (
            {"totals": statistics["totals"], "positives": non_zeros},
            {"totals": non_zeros, "sum_values": sums, "sum_values_2": sums_2},
        )


class DeltaLognormal(DeltaNormal):
    r"""
    Model for data with many zeros whose other values are positive, with a few very
    large ones, e.g. revenue per visitor. See ``ConjugateModel`` for the methods.

    It has the same two parts as ``DeltaNormal``, but the positive values follow a
    lognormal distribution:

    $$
    y_i =
    \begin{cases}
    0 & \text{with probability } 1 - p \\
    e^{z_i}, \quad z_i \sim \mathcal{N}(\mu, \sigma^2) & \text{with probability } p
    \end{cases}
    $$

    1. **How many values are positive**, $p$, with ``BetaBernoulli``.
    2. **How big they are**, with ``NormalInverseGamma`` on their logs. $\mu$ and
       $\sigma^2$ are then the mean and the variance of the logs, not of the values.

    With $n$ observations (``totals``), $y = (y_1, \dots, y_n)$, of which $k$ are positive
    (``positives``) and have logs $z_1, \dots, z_k$:

    $$
    \begin{aligned}
    \text{Likelihood:} \quad & k \mid p \sim \text{Binomial}(n, p) \\
    & z_i \mid \mu, \sigma^2 \sim \mathcal{N}(\mu, \sigma^2) \\
    \text{Prior:} \quad & p \sim \text{Beta}(a_{beta}, b_{beta}) \\
    & \mu, \sigma^2 \sim \text{NIG}(m, w, a, b) \\
    \text{Posterior:} \quad & p \mid y \sim
    \text{Beta}(a_{beta} + k, \; b_{beta} + n - k) \\
    & \mu, \sigma^2 \mid y \sim \text{NIG}(m_{post}, w_{post}, a_{post}, b_{post})
    \end{aligned}
    $$

    NIG is the Normal-Inverse-Gamma. ``NormalInverseGamma`` has the formulas of its
    posterior, which here only uses the $k$ logs.

    The metric that is compared is the mean per observation, including the zeros:

    $$
    \theta = p \, e^{\mu + \sigma^2 / 2}
    $$

    The first factor is the share of positive values and the second one is their mean.
    $\sigma^2$ is there because the mean of a lognormal depends on the large values: the
    more spread the logs are, the higher the mean.

    Posterior mean
    --------------
    Averaging the samples of $\theta$ does not work with few positive values. Some
    samples of $\sigma^2$ are then very large, and the exponential makes them dominate
    the average. In fact, the exact mean is infinite. ``posterior_mean`` uses a single
    value of each parameter instead, which is an approximation, but a stable one:

    $$
    \hat{\theta} = E[p \mid y] \cdot
    \exp\left(m_{post} + \frac{b_{post}}{2 \, a_{post}}\right)
    $$

    where $m_{post}$, $a_{post}$ and $b_{post}$ are the parameters of the posterior of
    ``NormalInverseGamma``, and $b_{post} / a_{post}$ is an estimate of $\sigma^2$.

    If a variant has no positive values, its metric is 0, whatever the prior.

    Parameters
    ----------
    a_prior_beta : float, default 0.5
        $a_{beta}$, from the prior of $p$: positive values. See ``BetaBernoulli``.
    b_prior_beta : float, default 0.5
        $b_{beta}$, from the prior of $p$: zeros.
    m_prior : float, default 1
        Prior mean of the logs, not of the values: use ``np.log(20)`` for typical values
        around 20. See ``NormalInverseGamma`` for this and the next three.
    a_prior_ig : float, default 0
        $a$ of the prior of the variance of the logs.
    b_prior_ig : float, default 0
        $b$ of the prior of the variance of the logs.
    w_prior : float, default 0.01
        Weight of ``m_prior``, in number of positive values. The default is very low, so
        ``m_prior`` hardly moves the mean.
    min_positive : float, default 0.0
        Values up to this one count as zeros. Use it if there are tiny values, e.g.
        payments of 0.01. Their logs are very far from the others, which makes
        $\sigma^2$, and with it the mean, much larger than it should be.

    Examples
    --------
    Ten visitors, of which three bought something:

    >>> model = DeltaLognormal()
    >>> statistics = model.summarize([0, 0, 0, 0, 0, 0, 20, 5, 30, 0])
    >>> statistics["totals"], statistics["positives"], statistics["sum_values"]
    (10, 3, 55.0)
    >>> posterior_mean = model.posterior_mean(statistics)
    >>> round(posterior_mean, 2)
    6.15
    """

    count_key = "positives"
    magnitude_keys = ("sum_logs", "sum_logs_2")

    def __init__(
        self,
        a_prior_beta: float = JEFFREYS,
        b_prior_beta: float = JEFFREYS,
        m_prior: float = 1,
        a_prior_ig: float = 0,
        b_prior_ig: float = 0,
        w_prior: float = 0.01,
        min_positive: float = 0.0,
    ) -> None:
        super().__init__(
            a_prior_beta, b_prior_beta, m_prior, a_prior_ig, b_prior_ig, w_prior
        )
        self.min_positive = min_positive

    def summarize(self, data: Data) -> Statistics:
        x = np.asarray(data, dtype=float)
        if x.size == 0:
            raise ValueError("Data of added variant needs to have some observations.")
        if (x < 0).any():
            raise ValueError("Input data needs to be a list of non-negative numbers.")
        positives = x[self._non_zero(x)]
        logs = np.log(positives)
        return {
            "totals": int(x.size),
            "positives": int(positives.size),
            "sum_values": float(positives.sum()),
            "sum_logs": float(logs.sum()),
            "sum_logs_2": float((logs**2).sum()),
        }

    def observed(self, statistics: Statistics) -> dict[str, Any]:
        totals, positives = statistics["totals"], statistics["positives"]
        total_value = statistics["sum_values"]
        return {
            "totals": totals,
            "positives": positives,
            "sum_values": round(total_value, 5),
            "avg_values": round(total_value / totals, 5),
            "avg_positive_values": (
                round(total_value / positives, 5) if positives else 0.0
            ),
        }

    def _non_zero(self, x: np.ndarray) -> np.ndarray:
        return x > self.min_positive

    def _magnitude_values(self, non_zero_values: np.ndarray) -> np.ndarray:
        return np.log(non_zero_values)

    def _magnitude_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        mu, sigma_2 = self.magnitude.parameter_samples(statistics, sim_count, rng)
        return np.exp(mu + sigma_2 / 2)

    def _magnitude_mean(self, statistics: Statistics) -> float:
        m_post, _, a_post, b_post = self.magnitude.posterior_parameters(statistics)
        return float(np.exp(m_post + b_post / (2 * a_post)))
