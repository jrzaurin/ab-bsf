from collections.abc import Sequence
from typing import Any

import numpy as np

from ab_bsf.bayesian.models.base import ConjugateModel, Data, Statistics


class DirichletMultinomial(ConjugateModel):
    r"""
    Model for data with a few possible numeric values, e.g. ratings from 1 to 5 stars,
    with a Dirichlet prior on the probability of each value. The metric that is compared
    is the mean. See ``ConjugateModel`` for the methods.

    It is ``BetaBernoulli`` with more than two categories. There are $K$ categories, with
    values $c_1, \dots, c_K$ (``categories``) and unknown probabilities
    $\pi = (\pi_1, \dots, \pi_K)$. With $n$ observations, of which $x_k$ are in category
    $k$ (``concentration``):

    $$
    \begin{aligned}
    \text{Likelihood:} \quad & x \mid \pi \sim \text{Multinomial}(n, \pi) \\
    \text{Prior:} \quad & \pi \sim \text{Dirichlet}(\alpha_1, \dots, \alpha_K) \\
    \text{Posterior:} \quad & \pi \mid x \sim
    \text{Dirichlet}(\alpha_1 + x_1, \dots, \alpha_K + x_K)
    \end{aligned}
    $$

    The Dirichlet is the *conjugate* prior of the Multinomial, which means that the
    posterior is another Dirichlet. This happens because the prior and the likelihood
    have the same shape as functions of $\pi$, so multiplying them only adds up the
    exponents:

    $$
    \underbrace{\prod_{k=1}^{K} \pi_k^{x_k}}_{\text{likelihood}} \cdot
    \underbrace{\prod_{k=1}^{K} \pi_k^{\alpha_k - 1}}_{\text{prior}}
    = \prod_{k=1}^{K} \pi_k^{\alpha_k + x_k - 1}
    $$

    The metric is the mean of the values, each with its probability:

    $$
    \theta = \sum_{k=1}^{K} \pi_k \, c_k
    $$

    Its samples are obtained from those of $\pi$ with this formula. Its posterior mean is
    exact, where $A = \sum_k \alpha_k$:

    $$
    E[\theta \mid x] = \sum_{k=1}^{K} \frac{\alpha_k + x_k}{A + n} \, c_k
    $$

    Choosing the prior
    ------------------
    Read $\alpha_k$ as the observations of category $k$ seen before the experiment. The
    prior is then worth $A$ observations.

    The default is $1 / K$ per category, so the prior is worth one observation in total
    and the data decides. With two categories, it is the default of ``BetaBernoulli``.

    It still pulls the mean a bit towards the centre of the categories, which matters
    with very few observations or if the centre is far from the data. For example, if the
    categories go from 0 to 100, the centre is 50, and 20 observations with an average of
    10 give an estimate of 11.9. In that case, use only the categories that are possible
    in practice, or ``NormalInverseGamma``.

    ``prior_fraction`` (see ``BayesianTest``) reduces the weight of the prior without
    changing its mean. For example, take a prior worth 5,000 ratings from 1 to 5 stars:
    $\alpha = (500, 500, 1000, 2000, 1000)$. To make it worth 200, all the $\alpha_k$ are
    multiplied by $200 / 5000$, which gives $(20, 20, 40, 80, 40)$. The mean is still 3.5
    stars.

    Parameters
    ----------
    categories : Sequence[float]
        $c_k$, all the possible values, e.g. ``[1, 2, 3, 4, 5]``. At least two.
    prior : Sequence[float], optional
        $\alpha_k$, one number per category, in the same order. They have to be positive.
        Defaults to $1 / K$ for each category.

    Examples
    --------
    20 ratings: 2 with three stars, 4 with four and 14 with five.

    >>> ratings = [3] * 2 + [4] * 4 + [5] * 14
    >>> model = DirichletMultinomial([1, 2, 3, 4, 5])
    >>> statistics = model.summarize(ratings)
    >>> model.observed(statistics)["average_value"]
    4.6
    >>> round(model.posterior_mean(statistics), 2)
    4.52
    """

    def __init__(
        self, categories: Sequence[float], prior: Sequence[float] | None = None
    ) -> None:
        if len(categories) < 2:
            raise ValueError("Need at least two categories.")
        prior = [1 / len(categories)] * len(categories) if prior is None else prior
        if len(prior) != len(categories):
            raise ValueError("Prior needs one pseudo-count per category.")
        self.categories = list(categories)
        self.prior: dict[str, Any] = {"prior": list(prior)}

    def summarize(self, data: Data) -> Statistics:
        x = np.asarray(data)
        if x.size == 0:
            raise ValueError("Data of added variant needs to have some observations.")
        if not np.isin(x, self.categories).all():
            raise ValueError("All data values must be one of the categories.")
        return {"concentration": np.array([(x == c).sum() for c in self.categories])}

    def validate(self, statistics: Statistics) -> None:
        if len(statistics["concentration"]) != len(self.categories):
            raise ValueError("Concentration needs one count per category.")

    def fit_priors(self, historical: Data) -> "DirichletMultinomial":
        r"""
        Set the prior to the posterior of the historical data, starting from $1 / K$ per
        category.

        Parameters
        ----------
        historical : Data
            One value per observation. All of them have to be in ``categories``.

        Returns
        -------
        self : DirichletMultinomial
            The same model, with the new prior in ``self.prior``.
        """
        counts = self.summarize(historical)["concentration"]
        self.prior = {"prior": (counts + 1 / len(self.categories)).tolist()}
        return self

    def weighted(self, weight: float) -> "DirichletMultinomial":
        prior = np.asarray(self.prior["prior"], dtype=float)
        return DirichletMultinomial(self.categories, prior * weight / prior.sum())

    def n_observations(self, statistics: Statistics) -> float:
        return float(np.sum(statistics["concentration"]))

    def observed(self, statistics: Statistics) -> dict[str, Any]:
        counts = np.asarray(statistics["concentration"])
        return {
            "concentration": dict(zip(self.categories, counts.tolist())),
            "average_value": round(float(counts @ self.categories / counts.sum()), 5),
        }

    def posterior_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        alpha = np.add(self.prior["prior"], statistics["concentration"])
        return rng.dirichlet(alpha, sim_count) @ np.asarray(
            self.categories, dtype=float
        )

    def posterior_mean(self, statistics: Statistics) -> float:
        alpha = np.add(self.prior["prior"], statistics["concentration"])
        return float(alpha @ self.categories / alpha.sum())
