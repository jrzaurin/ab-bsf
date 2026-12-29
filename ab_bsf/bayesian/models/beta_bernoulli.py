from typing import Any

import numpy as np

from ab_bsf.bayesian.models.base import ConjugateModel, Data, Statistics

# uninformative prior
JEFFREYS = 0.5


class BetaBernoulli(ConjugateModel):
    r"""
    Model for yes/no data, e.g. conversion, with a Beta prior on the conversion rate
    $p$. See ``ConjugateModel`` for the methods.

    With $n$ observations (``totals``), of which $x$ are a yes (``positives``):

    $$
    \begin{aligned}
    \text{Likelihood:} \quad & x \mid p \sim \text{Binomial}(n, p) \\
    \text{Prior:} \quad & p \sim \text{Beta}(a, b) \\
    \text{Posterior:} \quad & p \mid x \sim \text{Beta}(a + x, \; b + n - x)
    \end{aligned}
    $$

    The Beta is the *conjugate* prior of the Binomial, which means that the posterior is
    another Beta. This happens because the prior and the likelihood have the same shape
    as functions of $p$, so multiplying them only adds up the exponents:

    $$
    \underbrace{p^{x} (1 - p)^{n - x}}_{\text{likelihood}} \cdot
    \underbrace{p^{a - 1} (1 - p)^{b - 1}}_{\text{prior}}
    = p^{a + x - 1} (1 - p)^{b + n - x - 1}
    $$

    The posterior mean is an average of the prior mean and the observed conversion
    rate, each with the weight of its number of observations:

    $$
    E[p \mid x] = \frac{a + x}{a + b + n}
    = \frac{(a + b) \, \frac{a}{a + b} + n \, \frac{x}{n}}{(a + b) + n}
    $$

    Choosing the prior
    ------------------
    Read $a$ as conversions and $b$ as non-conversions seen before the experiment. The
    prior is then worth $a + b$ users, with a conversion rate of $a / (a + b)$. For
    example, $\text{Beta}(2, 8)$ is worth 10 users, of which 20% converted.

    The default, $\text{Beta}(0.5, 0.5)$, is the Jeffreys prior. It is worth only one
    user, so the data decides.

    ``prior_fraction`` (see ``BayesianTest``) reduces the weight of the prior without
    changing its mean. For example, to make $\text{Beta}(600, 4400)$ worth 200 users
    instead of 5,000, both parameters are multiplied by $200 / 5000$, which gives
    $\text{Beta}(24, 176)$. The mean is still 12%.

    Parameters
    ----------
    a_prior : float, default 0.5
        $a$, the conversions of the prior. It has to be positive.
    b_prior : float, default 0.5
        $b$, the non-conversions of the prior. It has to be positive.

    Examples
    --------
    110 conversions out of 1,000 users, with a prior centred at 20%. The estimate is
    very close to the observed 11%, as the prior is only worth 10 users:

    >>> model = BetaBernoulli(a_prior=2, b_prior=8)
    >>> posterior_mean = model.posterior_mean({"totals": 1000, "positives": 110})
    >>> round(posterior_mean, 4)
    0.1109
    """

    def __init__(self, a_prior: float = JEFFREYS, b_prior: float = JEFFREYS) -> None:
        if a_prior <= 0 or b_prior <= 0:
            raise ValueError("Both [a_prior, b_prior] have to be positive numbers.")
        self.prior: dict[str, Any] = {"a_prior": a_prior, "b_prior": b_prior}

    def summarize(self, data: Data) -> Statistics:
        x = np.asarray(data)
        if x.size == 0:
            raise ValueError("Data of added variant needs to have some observations.")
        if not np.isin(x, (0, 1)).all():
            raise ValueError("Input data needs to be a list of zeros and ones.")
        return {"totals": int(x.size), "positives": int(x.sum())}

    def validate(self, statistics: Statistics) -> None:
        totals, positives = statistics["totals"], statistics["positives"]
        if totals <= 0:
            raise ValueError(
                "Input variable 'totals' is expected to be positive integer."
            )
        if positives < 0:
            raise ValueError(
                "Input variable 'positives' is expected to be non-negative integer."
            )
        if totals < positives:
            raise ValueError("Not possible to have more positives that totals!")

    def fit_priors(self, historical: Data) -> "BetaBernoulli":
        """
        Set the prior to the posterior of the historical data, starting from
        Beta(0.5, 0.5).

        Parameters
        ----------
        historical : Data
            One 0 or 1 per observation.

        Returns
        -------
        self : BetaBernoulli
            The same model, with the new prior in ``self.prior``.
        """
        statistics = self.summarize(historical)
        positives = statistics["positives"]
        self.prior = {
            "a_prior": positives + JEFFREYS,
            "b_prior": statistics["totals"] - positives + JEFFREYS,
        }
        return self

    def weighted(self, weight: float) -> "BetaBernoulli":
        a, b = self.prior["a_prior"], self.prior["b_prior"]
        scale = weight / (a + b)
        return BetaBernoulli(a * scale, b * scale)

    def n_observations(self, statistics: Statistics) -> float:
        return statistics["totals"]

    def observed(self, statistics: Statistics) -> dict[str, Any]:
        totals, positives = statistics["totals"], statistics["positives"]
        return {
            "totals": totals,
            "positives": positives,
            "positive_rate": round(positives / totals, 5),
        }

    def posterior_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        totals, positives = statistics["totals"], statistics["positives"]
        return rng.beta(
            self.prior["a_prior"] + positives,
            self.prior["b_prior"] + totals - positives,
            sim_count,
        )

    def posterior_mean(self, statistics: Statistics) -> float:
        totals, positives = statistics["totals"], statistics["positives"]
        a, b = self.prior["a_prior"], self.prior["b_prior"]
        return (a + positives) / (a + b + totals)
