from ab_bsf.bayesian.experiments.bayesian_test import BayesianTest
from ab_bsf.bayesian.models import GammaPoisson


class PoissonBayesianTest(BayesianTest):
    r"""
    Bayesian test for counts, e.g. purchases per user.

    Compares the average count $\lambda$ of each variant, with a
    $\text{Gamma}(0.1, 0.1)$ prior by default. See ``GammaPoisson`` for the maths and
    ``BayesianTest`` for the methods shared by all the tests.

    When to use it
    --------------
    - Each observation is a count (0, 1, 2...) over the same period: purchases per user
      in a week, errors per day. If some users have been observed for longer than others,
      their counts are not comparable.
    - **The variance of the counts is similar to their mean.** Check it before using
      this test, e.g. with ``np.var(counts) / np.mean(counts)``. Counts per user are
      often above 1, because some users are much more active than others, and the results
      then look more certain than they are. This is how often each
      thing happened in simulations with 1,000 users per variant and no real difference:

        | Variance / mean | The 90% interval contains the real mean | ``prob_being_best`` of the treatment is above 0.90 |
        | --- | --- | --- |
        | 1 | 90% | 10% |
        | 1.5 | 82% | 15% |
        | 2 | 75% | 19% |
        | 5 | 54% | 28% |
        | 10 | 39% | 34% |

        They should be 90% and 10%.

    - If the ratio is above 1.2 or so, use ``NormalBayesianTest`` on the counts. It
      estimates the variance from the data, and in the same simulations it was right in
      all cases (90%, and 9% to 11%).
    - The observations are independent, e.g. one per user instead of one per session.
      Otherwise, the results look more certain than they are.

    Parameters
    ----------
    model : GammaPoisson, optional
        Model with the prior shared by all variants. Defaults to ``GammaPoisson()``.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> control, treatment = rng.poisson(3, 1000), rng.poisson(3.2, 1000)

    The variance is similar to the mean, so the test can be used:

    >>> bool(np.var(control) / np.mean(control) < 1.2)
    True
    >>> test = PoissonBayesianTest()
    >>> test.add_variant_data("control", control)
    >>> test.add_variant_data("treatment", treatment)
    >>> probabilities = test.probabs_of_being_best(seed=1)
    >>> round(probabilities["treatment"], 3)
    0.998
    """

    def __init__(self, model: GammaPoisson | None = None) -> None:
        super().__init__(model or GammaPoisson())

    def add_variant_data_agg(
        self, name: str, totals: int, sum_values: float, replace: bool = True
    ) -> None:
        """
        Add the data of a variant that is already aggregated, e.g. from a SQL query.
        For raw data, use ``add_variant_data``.

        Parameters
        ----------
        name : str
            Name of the variant.
        totals : int
            Number of observations, e.g. users, including those with a count of 0.
        sum_values : float
            Sum of the counts, e.g. purchases.
        replace : bool, default True
            What to do if the variant already exists: replace its data (True) or add
            the new data to it (False).
        """
        self._store(name, {"totals": totals, "sum_values": sum_values}, replace)
