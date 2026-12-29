from ab_bsf.bayesian.experiments.bayesian_test import BayesianTest
from ab_bsf.bayesian.models import DeltaNormal


class DeltaNormalBayesianTest(BayesianTest):
    """
    Bayesian test for metrics with many zeros whose other values can be positive or
    negative, e.g. profit per visitor after refunds and costs.

    Compares the mean per observation, including the zeros: the share of non-zero values
    multiplied by their mean. The prior is very weak by default. See ``DeltaNormal`` for
    the maths and ``BayesianTest`` for the methods shared by all the tests.

    When to use it
    --------------
    - Most values are 0 and some of the others are negative: profit per visitor, revenue
      after refunds. If they are all positive with a few very large ones, use
      ``DeltaLognormalBayesianTest``.
    - The non-zero values look more or less like a normal distribution, or there are
      many of them. With a few very large values, 100 non-zero values per variant or so
      are enough. With fewer, the credible intervals are too narrow.
    - With plenty of data, ``NormalBayesianTest`` on all the values, zeros included,
      gives almost the same results. This test is better with few non-zero values, and
      its prior can say how many there are and how big they are separately.
    - The observations are independent, e.g. one per user instead of one per session.
      Otherwise, the results look more certain than they are.

    Parameters
    ----------
    model : DeltaNormal, optional
        Model with the prior shared by all variants. Defaults to ``DeltaNormal()``.

    Examples
    --------
    Each purchase has a cost of 10, so the small ones lose money. The buyers of the
    treatment spend 20% more:

    >>> from ab_bsf.datasets import make_revenue_data
    >>> df = make_revenue_data(magnitude_lift=0.2)
    >>> df["profit"] = df["revenue"] - 10 * (df["revenue"] > 0)
    >>> test = DeltaNormalBayesianTest()
    >>> for group, profit in df.groupby("group")["profit"]:
    ...     test.add_variant_data(group, profit)
    >>> control, treatment = test.evaluate(seed=1)
    >>> round(control["posterior_mean"], 1), round(treatment["posterior_mean"], 1)
    (7.5, 9.1)
    >>> round(treatment["prob_being_best"], 2)
    0.99
    """

    def __init__(self, model: DeltaNormal | None = None) -> None:
        super().__init__(model or DeltaNormal())

    def add_variant_data_agg(
        self,
        name: str,
        totals: int,
        non_zeros: int,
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
            Number of observations, including the zeros, e.g. visitors.
        non_zeros : int
            How many of them are not zero, e.g. visitors who bought something.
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
        >>> profit = np.array([0, 0, 0, 0, 0, 0, 20, -5, 30, 0])
        >>> test = DeltaNormalBayesianTest()
        >>> test.add_variant_data_agg(
        ...     "control",
        ...     totals=len(profit),
        ...     non_zeros=np.count_nonzero(profit),
        ...     sum_values=profit.sum(),
        ...     sum_values_2=(profit**2).sum(),
        ... )
        """
        self._store(
            name,
            {
                "totals": totals,
                "non_zeros": non_zeros,
                "sum_values": sum_values,
                "sum_values_2": sum_values_2,
            },
            replace,
        )
