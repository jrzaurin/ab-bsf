from ab_bsf.bayesian.experiments.bayesian_test import BayesianTest
from ab_bsf.bayesian.models import GammaExponential


class ExponentialBayesianTest(BayesianTest):
    r"""
    Bayesian test for durations, e.g. minutes until the first purchase.

    Compares the mean duration of each variant, with a $\text{Gamma}(0.1, 0.1)$ prior on
    its inverse by default. See ``GammaExponential`` for the maths and ``BayesianTest``
    for the methods shared by all the tests.

    If shorter is better, e.g. waiting times, use ``min_is_best=True`` in ``evaluate``.

    When to use it
    --------------
    - The metric is the time until something happens, and it is as likely to happen now
      as later: time between visits, time until a failure. Short durations are then the
      most common ones, and a few are very long.
    - **The standard deviation of the durations is similar to their mean.** Check it
      before using this test, e.g. with ``np.std(durations) / np.mean(durations)``. This
      is how often each thing happened in simulations with 1,000 observations per variant
      and no real difference:

        | Standard deviation / mean | The 90% interval contains the real mean | ``prob_being_best`` of the treatment is above 0.90 |
        | --- | --- | --- |
        | 0.5 | 100% | 1% |
        | 1 | 90% | 10% |
        | 1.3 | 79% | 17% |
        | 2 | 59% | 26% |
        | 3 | 41% | 34% |

        They should be 90% and 10%. If the ratio is above 1, the results look more
        certain than they are. If it is below 1, it is the opposite, and real effects are
        harder to detect.

    - If the ratio is not between 0.9 and 1.1 or so, use ``NormalBayesianTest`` on the
      durations. It was right in all those cases (89% to 90%, and 10%).
    - All the durations have finished. If you leave out the users who have not bought
      yet, the mean is too low: with a real mean of 20 minutes and only 20 minutes of
      data per user, the average of those who bought is 8.3. This test cannot correct
      it, so give all users enough time, or compare the share who bought within a given
      time with ``BinaryBayesianTest``.
    - The observations are independent, e.g. one per user instead of one per session.
      Otherwise, the results look more certain than they are.

    Parameters
    ----------
    model : GammaExponential, optional
        Model with the prior shared by all variants. Defaults to
        ``GammaExponential()``.

    Examples
    --------
    Waiting times of 20 minutes on average in the control and 18 in the treatment:

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> test = ExponentialBayesianTest()
    >>> test.add_variant_data("control", rng.exponential(20, 1000))
    >>> test.add_variant_data("treatment", rng.exponential(18, 1000))
    >>> control, treatment = test.evaluate(seed=1, min_is_best=True)
    >>> round(control["posterior_mean"], 1), round(treatment["posterior_mean"], 1)
    (20.5, 18.1)
    >>> round(treatment["prob_being_best"], 3)
    0.998
    """

    def __init__(self, model: GammaExponential | None = None) -> None:
        super().__init__(model or GammaExponential())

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
            Number of observations, e.g. users.
        sum_values : float
            Sum of the durations.
        replace : bool, default True
            What to do if the variant already exists: replace its data (True) or add
            the new data to it (False).
        """
        self._store(name, {"totals": totals, "sum_values": sum_values}, replace)
