from ab_bsf.bayesian.experiments.bayesian_test import BayesianTest
from ab_bsf.bayesian.models import NormalInverseGamma


class NormalBayesianTest(BayesianTest):
    """
    Bayesian test for the mean of continuous metrics, e.g. minutes per session.

    The variance does not have to be known: it is estimated for each variant. The prior
    is very weak by default. See ``NormalInverseGamma`` for the maths and
    ``BayesianTest`` for the methods shared by all the tests.

    When to use it
    --------------
    - The metric is a number and you want to compare its mean: minutes per session,
      order value. It is also the safe choice for counts and durations, see
      ``PoissonBayesianTest`` and ``ExponentialBayesianTest``.
    - The values look more or less like a normal distribution, or there are many of them.
      With a few very large values, use at least 300 per variant or so. If they are
      extremely large, not even 1,000 are enough: the 90% intervals contained the real
      mean 80% of the time in our simulations, with a standard deviation of the logs of 2.
    - There are no outliers. A single value of 5,000 among 1,000 values around 20 moves
      the 90% interval from [19.7, 20.7] to [17.0, 33.4]. Cap them before the test, e.g.
      with ``winsorize``.
    - If most values are 0, use ``DeltaLognormalBayesianTest`` or
      ``DeltaNormalBayesianTest``, unless there is plenty of data.
    - The observations are independent. If users have several sessions, use the average of
      each user. Otherwise, the results look more certain than they are.

    Parameters
    ----------
    model : NormalInverseGamma, optional
        Model with the prior shared by all variants. Defaults to
        ``NormalInverseGamma()``.

    Examples
    --------
    Sessions of 40 minutes on average in the control and 42 in the treatment:

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> test = NormalBayesianTest()
    >>> test.add_variant_data("control", rng.normal(40, 15, 1000))
    >>> test.add_variant_data("treatment", rng.normal(42, 15, 1000))
    >>> control, treatment = test.evaluate(seed=1)
    >>> round(control["posterior_mean"], 1), round(treatment["posterior_mean"], 1)
    (39.3, 41.9)
    >>> [round(limit, 1) for limit in treatment["credible_interval"]]
    [41.1, 42.7]
    """

    def __init__(self, model: NormalInverseGamma | None = None) -> None:
        super().__init__(model or NormalInverseGamma())

    def add_variant_data_agg(
        self,
        name: str,
        totals: int,
        sum_values: float,
        sum_values_2: float,
        replace: bool = True,
    ) -> None:
        """
        Add the data of a variant that is already aggregated, e.g. from a SQL query.
        For raw data, use ``add_variant_data``.

        Parameters
        ----------
        name : str
            Name of the variant.
        totals : int
            Number of observations, e.g. sessions.
        sum_values : float
            Sum of the values.
        sum_values_2 : float
            Sum of the squares of the values. It is not the square of ``sum_values``.
        replace : bool, default True
            What to do if the variant already exists: replace its data (True) or add
            the new data to it (False).

        Examples
        --------
        >>> import numpy as np
        >>> minutes = np.array([35, 42, 38, 51, 44])
        >>> test = NormalBayesianTest()
        >>> test.add_variant_data_agg(
        ...     "control",
        ...     totals=len(minutes),
        ...     sum_values=minutes.sum(),
        ...     sum_values_2=(minutes**2).sum(),
        ... )
        """
        self._store(
            name,
            {"totals": totals, "sum_values": sum_values, "sum_values_2": sum_values_2},
            replace,
        )
