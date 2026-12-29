from typing import Any

import numpy as np

from ab_bsf.bayesian.models.base import ConjugateModel, Data, Statistics


class NormalInverseGamma(ConjugateModel):
    r"""
    Model for continuous data, e.g. minutes per session, with a Normal-Inverse-Gamma
    prior on the mean $\mu$ and the variance $\sigma^2$. The metric that is compared is
    $\mu$. See ``ConjugateModel`` for the methods.

    It has two methods that the other models do not have, ``posterior_parameters`` and
    ``parameter_samples``. The usual ones only return the metric, $\mu$, but
    ``DeltaLognormal`` is built on this model and also needs $\sigma^2$.

    With $n$ observations (``totals``), $y = (y_1, \dots, y_n)$, whose average is $\bar{y}$:

    $$
    \begin{aligned}
    \text{Likelihood:} \quad & y_i \mid \mu, \sigma^2 \sim \mathcal{N}(\mu, \sigma^2) \\
    \text{Prior:} \quad & \sigma^2 \sim \text{InvGamma}(a, b) \\
    & \mu \mid \sigma^2 \sim \mathcal{N}(m, \sigma^2 / w) \\
    \text{Posterior:} \quad & \sigma^2 \mid y \sim \text{InvGamma}(a_{post}, b_{post}) \\
    & \mu \mid \sigma^2, y \sim \mathcal{N}(m_{post}, \sigma^2 / w_{post})
    \end{aligned}
    $$

    In words:

    - **Likelihood:** each value is random, from a normal distribution with the real mean
      and variance, which we do not know.
    - **Prior:** before the experiment, we think that the variance is around $b / a$ and,
      given that variance, that the mean is around $m$, as if we had already seen $w$
      observations.
    - **Posterior:** the same, updated with the data. The variance is around
      $b_{post} / a_{post}$ and the mean is around $m_{post}$, as if we had seen $w_{post}$
      observations.

    The parameters of the posterior are:

    $$
    \begin{aligned}
    w_{post} &= w + n \\
    m_{post} &= \frac{w \, m + n \, \bar{y}}{w + n} \\
    a_{post} &= a + \frac{n}{2} \\
    b_{post} &= b + \frac{1}{2} \sum_{i=1}^{n} (y_i - \bar{y})^2
    + \frac{1}{2} \, \frac{w \, n}{w + n} \, (\bar{y} - m)^2
    \end{aligned}
    $$

    $m_{post}$ is the posterior mean of $\mu$: an average of the prior mean and the
    observed one, each with the weight of its number of observations. $b_{post}$ adds up
    the squared deviations: those of the prior, those of the data, and one more for the
    distance between the prior mean and the observed one.

    The Normal-Inverse-Gamma is the *conjugate* prior of the Normal, which means that the
    posterior is another Normal-Inverse-Gamma. This happens because the prior and the
    likelihood have the same shape as functions of $\mu$ and $\sigma^2$, so multiplying
    them only adds up the exponents:

    $$
    \begin{aligned}
    \text{Likelihood} &\propto (\sigma^2)^{-\frac{n}{2}} \,
    \exp\left(-\frac{\sum_i (y_i - \bar{y})^2 + n (\mu - \bar{y})^2}{2 \sigma^2}\right) \\
    \text{Prior} &\propto (\sigma^2)^{-a - \frac{3}{2}} \,
    \exp\left(-\frac{2b + w (\mu - m)^2}{2 \sigma^2}\right)
    \end{aligned}
    $$

    Choosing the prior
    ------------------
    Read $m$ as the mean of $w$ observations seen before the experiment, and $b / a$ as
    their variance, which is worth $2a$ observations. For example, 10 previous sessions
    with a mean of 50 minutes and a variance of 9 are $m = 50$, $w = 10$, $a = 5$ and
    $b = 45$.

    The default is worth almost nothing: $w = 0.01$ observations for the mean and none
    for the variance. There is one exception. The last term of $b_{post}$ increases the
    estimate of $\sigma^2$ by about $w (\bar{y} - m)^2 / n$, which matters if the mean is
    very large compared to the standard deviation and there is little data. With 100
    observations, a mean of 1,000 and a standard deviation of 1, the estimated standard
    deviation is 10. In such cases, set ``m_prior`` to a typical value of the data.

    The default also says nothing about the variance, so it needs data with some
    variation. If all the values of a variant are the same, the posterior is far too
    narrow, and if they are all equal to ``m_prior``, there is an error. A prior for the
    variance, e.g. with ``fit_priors``, solves both.

    ``prior_fraction`` (see ``BayesianTest``) reduces the weight of the prior without
    changing its mean or its variance. For example, take a prior worth 5,000 sessions
    with a mean of 40 minutes and a variance of 100: $m = 40$, $w = 5000$, $a = 2500$ and
    $b = 250000$. To make it worth 200, $w$, $a$ and $b$ are multiplied by $200 / 5000$,
    which gives $w = 200$, $a = 100$ and $b = 10000$. $m$ and $b / a$ do not change.

    Parameters
    ----------
    m_prior : float, default 1
        $m$, the prior mean.
    a_prior_ig : float, default 0
        $a$, half the number of observations that the prior variance is worth.
    b_prior_ig : float, default 0
        $b$, half the sum of the squared deviations of those observations.
    w_prior : float, default 0.01
        $w$, the number of observations that the prior mean is worth.

    Examples
    --------
    100 sessions with a mean of 40 minutes, and a prior worth 10 sessions with a mean of
    50. The estimate is a bit above the observed mean:

    >>> model = NormalInverseGamma(m_prior=50, w_prior=10)
    >>> statistics = model.summarize([36, 38, 40, 42, 44] * 20)
    >>> posterior_mean = model.posterior_mean(statistics)
    >>> round(posterior_mean, 2)
    40.91
    """

    def __init__(
        self,
        m_prior: float = 1,
        a_prior_ig: float = 0,
        b_prior_ig: float = 0,
        w_prior: float = 0.01,
    ) -> None:
        if a_prior_ig < 0 or b_prior_ig < 0 or w_prior < 0:
            raise ValueError(
                "All priors of [a_ig, b_ig, w] have to be non-negative numbers."
            )
        self.prior: dict[str, Any] = {
            "m_prior": m_prior,
            "a_prior_ig": a_prior_ig,
            "b_prior_ig": b_prior_ig,
            "w_prior": w_prior,
        }

    def summarize(self, data: Data) -> Statistics:
        x = np.asarray(data, dtype=float)
        if x.size == 0:
            raise ValueError("Data of added variant needs to have some observations.")
        return {
            "totals": int(x.size),
            "sum_values": float(x.sum()),
            "sum_values_2": float((x**2).sum()),
        }

    def validate(self, statistics: Statistics) -> None:
        if statistics["totals"] <= 0:
            raise ValueError(
                "Input variable 'totals' is expected to be positive integer."
            )

    def fit_priors(self, historical: Data) -> "NormalInverseGamma":
        r"""
        Set the prior to the mean and the variance of the historical data, with the
        weight of its $n$ observations: $w = n$, $a = n / 2$ and $b$ is half the sum of
        the squared deviations.

        Parameters
        ----------
        historical : Data
            One value per observation. It needs at least two.

        Returns
        -------
        self : NormalInverseGamma
            The same model, with the new prior in ``self.prior``.
        """
        x = np.asarray(historical, dtype=float)
        if x.size < 2:
            raise ValueError("Need at least two observations to fit a variance prior.")
        self.prior = {
            "m_prior": float(x.mean()),
            "a_prior_ig": x.size / 2,
            "b_prior_ig": float(((x - x.mean()) ** 2).sum() / 2),
            "w_prior": float(x.size),
        }
        return self

    def weighted(self, weight: float) -> "NormalInverseGamma":
        scale = weight / self.prior["w_prior"]
        return NormalInverseGamma(
            self.prior["m_prior"],
            self.prior["a_prior_ig"] * scale,
            self.prior["b_prior_ig"] * scale,
            weight,
        )

    def n_observations(self, statistics: Statistics) -> float:
        return statistics["totals"]

    def observed(self, statistics: Statistics) -> dict[str, Any]:
        totals, total_value = statistics["totals"], statistics["sum_values"]
        return {
            "totals": totals,
            "sum_values": round(total_value, 5),
            "avg_values": round(total_value / totals, 5),
        }

    def posterior_parameters(
        self, statistics: Statistics
    ) -> tuple[float, float, float, float]:
        """
        Parameters of the posterior, with the formulas above.

        Parameters
        ----------
        statistics : Statistics
            Output of ``summarize``.

        Returns
        -------
        m_post : float
            Posterior mean of the metric.
        w_post : float
            Number of observations that ``m_post`` is worth, including the prior.
        a_post : float
            First parameter of the Inverse-Gamma of the variance.
        b_post : float
            Second parameter of the Inverse-Gamma of the variance.
        """
        n, s, s2 = (
            statistics["totals"],
            statistics["sum_values"],
            statistics["sum_values_2"],
        )
        m, a, b, w = (
            self.prior["m_prior"],
            self.prior["a_prior_ig"],
            self.prior["b_prior_ig"],
            self.prior["w_prior"],
        )
        x_bar = s / n
        b_post = (
            b
            + 0.5 * (s2 - 2 * s * x_bar + n * x_bar**2)
            + (n * w) / (2 * (n + w)) * (x_bar - m) ** 2
        )
        m_post, w_post, a_post = (s + w * m) / (n + w), n + w, a + n / 2
        return m_post, w_post, a_post, b_post

    def parameter_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Samples of both parameters from the posterior: first $\sigma^2$, and then $\mu$
        given each $\sigma^2$. ``posterior_samples`` only returns those of $\mu$.

        Parameters
        ----------
        statistics : Statistics
            Output of ``summarize``.
        sim_count : int
            Number of samples.
        rng : np.random.Generator
            Random number generator.

        Returns
        -------
        mu : np.ndarray
            Samples of the mean.
        sigma_2 : np.ndarray
            Samples of the variance, in the same order.
        """
        m_post, w_post, a_post, b_post = self.posterior_parameters(statistics)
        if b_post <= 0:
            raise ValueError(
                "The variance has to be positive. If all the values are equal to "
                "'m_prior', set 'b_prior_ig' above 0. If the data is aggregated, check "
                "its sums of squares."
            )
        # numpy's gamma takes a scale, hence 1 / b_post
        sigma_2 = 1 / rng.gamma(a_post, 1 / b_post, sim_count)
        mu = rng.normal(m_post, np.sqrt(sigma_2 / w_post))
        return mu, sigma_2

    def posterior_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        return self.parameter_samples(statistics, sim_count, rng)[0]

    def posterior_mean(self, statistics: Statistics) -> float:
        return self.posterior_parameters(statistics)[0]
