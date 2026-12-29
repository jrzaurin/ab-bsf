import numpy as np

from ab_bsf.bayesian.experiments.bayesian_test import BayesianTest
from ab_bsf.bayesian.models import DirichletMultinomial


class DiscreteBayesianTest(BayesianTest):
    """
    Bayesian test for metrics with a few possible numeric values, e.g. ratings from 1 to
    5 stars.

    Compares the mean of each variant. See ``DirichletMultinomial`` for the maths and
    ``BayesianTest`` for the methods shared by all the tests.

    When to use it
    --------------
    - There are a few possible values and all of them are known: star ratings, answers
      from 0 to 10, number of items if there is a maximum.
    - The values are real quantities. The mean treats going from 1 to 2 stars the same as
      going from 4 to 5. If the categories have no order, e.g. the payment method, the
      mean has no meaning: compare one of them with ``BinaryBayesianTest``.
    - The mean is what you want to compare. Two variants can have the same mean with very
      different ratings, e.g. all 3 stars, or half 1 and half 5. ``evaluate`` returns the
      count of each value in ``concentration``.
    - The values are not all in a small part of the categories. For example, if the
      categories go from 0 to 100 but almost all the values are around 10, the prior pulls
      the mean towards 50, the centre. It matters with little data. See "Choosing the
      prior" in ``DirichletMultinomial``.
    - The observations are independent, e.g. one per user instead of one per session.
      Otherwise, the results look more certain than they are.

    Parameters
    ----------
    model : DirichletMultinomial
        Model with the categories and the prior shared by all variants. It has no
        default, because the categories depend on the data.

    Examples
    --------
    500 ratings per variant, from 1 to 5 stars:

    >>> from ab_bsf.bayesian.models import DirichletMultinomial
    >>> test = DiscreteBayesianTest(DirichletMultinomial([1, 2, 3, 4, 5]))
    >>> test.add_variant_data_agg("control", [20, 30, 100, 200, 150])
    >>> test.add_variant_data_agg("treatment", [15, 25, 90, 200, 170])
    >>> control, treatment = test.evaluate(seed=1)
    >>> round(control["posterior_mean"], 2), round(treatment["posterior_mean"], 2)
    (3.86, 3.97)
    >>> round(treatment["prob_being_best"], 2)
    0.96
    """

    def __init__(self, model: DirichletMultinomial) -> None:
        super().__init__(model)

    def add_variant_data_agg(
        self, name: str, concentration: list[int], replace: bool = True
    ) -> None:
        """
        Add the data of a variant that is already aggregated, e.g. from a SQL query.
        For raw data, use ``add_variant_data``.

        Parameters
        ----------
        name : str
            Name of the variant.
        concentration : list[int]
            Number of observations of each category, in the same order as the
            ``categories`` of the model. Use 0 for those without observations.
        replace : bool, default True
            What to do if the variant already exists: replace its data (True) or add
            the new data to it (False).
        """
        self._store(name, {"concentration": np.array(concentration)}, replace)
