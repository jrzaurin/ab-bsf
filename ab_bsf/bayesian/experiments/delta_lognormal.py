from ab_bsf.bayesian.experiments.bayesian_test import BayesianTest
from ab_bsf.bayesian.models import DeltaLognormal


class DeltaLognormalBayesianTest(BayesianTest):
    r"""
    Bayesian test for metrics with many zeros and a few very large values, e.g. revenue
    per visitor.

    Compares the mean per observation, including the zeros: the share of positive values
    multiplied by their mean. The prior is very weak by default. See ``DeltaLognormal``
    for the maths and ``BayesianTest`` for the methods shared by all the tests.

    Unlike ``t_test_delta_lognormal``, which tests the two parts separately, it gives a
    single answer: which variant has the highest mean.

    When to use it
    --------------
    - Most values are 0 and the rest are positive, with a few very large ones: revenue
      per visitor, spend per user. If there are negative values, e.g. refunds, use
      ``DeltaNormalBayesianTest``.
    - The logs of the positive values look more or less like a normal distribution. To
      check it, compare ``posterior_mean`` with ``avg_values`` in the output of
      ``evaluate``: with plenty of data they should be close. If they are not, the
      results are not reliable. Tiny values, e.g. payments of 0.01, are a common cause:
      use ``min_positive`` in ``DeltaLognormal`` to count them as zeros.
    - Each variant has at least 20 positive values or so. With fewer,
      ``expected_loss`` and ``relative_difference`` can be huge and change with the
      seed, because they are averages of the samples (see "Posterior mean" in
      ``DeltaLognormal``). ``prob_being_best`` and the credible intervals do not have
      this problem.
    - The observations are independent, e.g. one per user instead of one per session.
      Otherwise, the results look more certain than they are.

    Parameters
    ----------
    model : DeltaLognormal, optional
        Model with the prior shared by all variants. Defaults to ``DeltaLognormal()``.

    Examples
    --------
    The buyers of the treatment spend 20% more, but there are not more of them:

    >>> from ab_bsf.datasets import make_revenue_data
    >>> df = make_revenue_data(magnitude_lift=0.2)
    >>> test = DeltaLognormalBayesianTest()
    >>> for group, revenue in df.groupby("group")["revenue"]:
    ...     test.add_variant_data(group, revenue)
    >>> control, treatment = test.evaluate(seed=1)
    >>> round(treatment["prob_being_best"], 2)
    0.97

    The estimates are close to the averages of the data, so the model fits well:

    >>> round(treatment["posterior_mean"], 1), round(treatment["avg_values"], 1)
    (11.7, 11.9)
    """

    def __init__(self, model: DeltaLognormal | None = None) -> None:
        super().__init__(model or DeltaLognormal())

    def add_variant_data_agg(
        self,
        name: str,
        totals: int,
        positives: int,
        sum_values: float,
        sum_logs: float,
        sum_logs_2: float,
        replace: bool = True,
    ) -> None:
        """
        Add the data of a variant that is already aggregated, e.g. from a SQL query.
        For raw data, use ``add_variant_data``.

        ``min_positive`` is not applied here: if you use it, leave those values out of
        everything except ``totals``.

        Parameters
        ----------
        name : str
            Name of the variant.
        totals : int
            Number of observations, including the zeros, e.g. visitors.
        positives : int
            How many of them are positive, e.g. visitors who bought something.
        sum_values : float
            Sum of the positive values. It is only used for the averages of the data in
            ``evaluate``, not for the posterior.
        sum_logs : float
            Sum of the natural logs of the positive values.
        sum_logs_2 : float
            Sum of the squares of those logs. It is not the square of ``sum_logs``.
        replace : bool, default True
            What to do if the variant already exists: replace its data (True) or add
            the new data to it (False).

        Examples
        --------
        >>> import numpy as np
        >>> revenue = np.array([0, 0, 0, 0, 0, 0, 20, 5, 30, 0])
        >>> logs = np.log(revenue[revenue > 0])
        >>> test = DeltaLognormalBayesianTest()
        >>> test.add_variant_data_agg(
        ...     "control",
        ...     totals=len(revenue),
        ...     positives=len(logs),
        ...     sum_values=revenue.sum(),
        ...     sum_logs=logs.sum(),
        ...     sum_logs_2=(logs**2).sum(),
        ... )
        """
        self._store(
            name,
            {
                "totals": totals,
                "positives": positives,
                "sum_values": sum_values,
                "sum_logs": sum_logs,
                "sum_logs_2": sum_logs_2,
            },
            replace,
        )


DeltaLogNormalBayesianTest = DeltaLognormalBayesianTest
