from ab_bsf.bayesian.experiments.bayesian_test import BayesianTest
from ab_bsf.bayesian.models import BetaBernoulli


class BinaryBayesianTest(BayesianTest):
    r"""
    Bayesian test for yes/no metrics, e.g. conversion.

    Compares the conversion rate $p$ of each variant, with a
    $\text{Beta}(0.5, 0.5)$ prior by default. See ``BetaBernoulli`` for the maths and
    ``BayesianTest`` for the methods shared by all the tests.

    When to use it
    --------------
    - Each observation can only be yes or no: conversion, sign-up, click-through, churn.
    - The observations are independent. If the same users come back often, use one
      observation per user instead of one per session. Otherwise each session counts as
      a different user, and the results look more certain than they are.

    Parameters
    ----------
    model : BetaBernoulli, optional
        Model with the prior shared by all variants. Defaults to ``BetaBernoulli()``.

    Examples
    --------
    >>> test = BinaryBayesianTest()
    >>> test.add_variant_data_agg("control", totals=1000, positives=110)
    >>> test.add_variant_data_agg("treatment", totals=1000, positives=150)
    >>> test.probabs_of_being_best(seed=1)
    {'control': 0.0038, 'treatment': 0.9962}

    With a prior centred at 20% and worth 10 users:

    >>> from ab_bsf.bayesian.models import BetaBernoulli
    >>> test = BinaryBayesianTest(BetaBernoulli(a_prior=2, b_prior=8))
    """

    def __init__(self, model: BetaBernoulli | None = None) -> None:
        super().__init__(model or BetaBernoulli())

    def add_variant_data_agg(
        self, name: str, totals: int, positives: int, replace: bool = True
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
        positives : int
            How many of them are a yes, e.g. users who converted.
        replace : bool, default True
            What to do if the variant already exists: replace its data (True) or add
            the new data to it (False).
        """
        self._store(name, {"totals": totals, "positives": positives}, replace)
