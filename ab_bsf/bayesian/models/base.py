from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np

Statistics = dict[str, Any]
Data = Sequence[float] | np.ndarray


class ConjugateModel(ABC):
    """
    A likelihood and its conjugate prior. It is the base of all the models, e.g.
    ``BetaBernoulli``.

    A model does three things:

    1. It reduces the data of a variant to its *sufficient statistics*: a few
       sums that contain everything the model needs to know about the data, e.g.
       the number of users and of conversions.
    2. It keeps the prior, in ``prior``, and combines it with those statistics
       to get the posterior.
    3. It gives the mean of the posterior and random samples from it.

    It works with one variant at a time and does not compare them:
    ``BayesianTest`` does that.

    The methods are explained here because they do the same in all the models.
    The maths is in each model.

    Writing your own model
    ----------------------
    Inherit from this class, keep the prior in ``self.prior`` (a dict) and write
    the methods below. You can then use it with ``BayesianTest(YourModel())``.

    The statistics have to be sums, such as counts or sums of squares, and not
    averages: when new data is added to a variant, ``BayesianTest`` adds up the
    old and the new statistics.

    Examples
    --------
    >>> from ab_bsf.bayesian.models import BetaBernoulli
    >>> model = BetaBernoulli()
    >>> statistics = model.summarize([0, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    >>> statistics
    {'totals': 10, 'positives': 2}
    >>> posterior_mean = model.posterior_mean(statistics)
    >>> round(posterior_mean, 3)
    0.227
    """

    @abstractmethod
    def summarize(self, data: Data) -> Statistics:
        """
        Reduce the raw data of a variant to its sufficient statistics.

        Parameters
        ----------
        data : Data
            One value per observation, e.g. per user. Raises a ``ValueError`` if
            it is empty or has values that the model does not allow, e.g. a 2 in
            ``BetaBernoulli``.

        Returns
        -------
        statistics : Statistics
            Dict with the statistics. The keys depend on the model, e.g.
            ``totals`` and ``positives`` in ``BetaBernoulli``.
        """

    @abstractmethod
    def validate(self, statistics: Statistics) -> None:
        """
        Raise a ``ValueError`` if the statistics are not possible, e.g. more
        conversions than users. It is mainly for the data that the user gives
        already aggregated.

        Parameters
        ----------
        statistics : Statistics
            Same format as the output of ``summarize``.
        """

    @abstractmethod
    def fit_priors(self, historical: Data) -> "ConjugateModel":
        """
        Set the prior from historical data.

        The prior is worth as many observations as the historical data has. Use
        ``weighted`` to reduce its weight, or ``prior_fraction`` in
        ``BayesianTest``.

        Parameters
        ----------
        historical : Data
            Same format as the data of ``summarize``.

        Returns
        -------
        self : ConjugateModel
            The same model, with the new prior in ``self.prior``.
        """

    @abstractmethod
    def weighted(self, weight: float) -> "ConjugateModel":
        """
        Copy of the model with a stronger or weaker prior, centred at the same
        value. The original model does not change.

        ``BayesianTest`` uses it for ``prior_fraction``.

        Parameters
        ----------
        weight : float
            Number of observations that the new prior is worth.

        Returns
        -------
        weighted_model : ConjugateModel
            The copy, with the new prior.

        Examples
        --------
        A prior with a conversion rate of 20% goes from being worth 10 users to
        200:

        >>> from ab_bsf.bayesian.models import BetaBernoulli
        >>> weighted_model = BetaBernoulli(a_prior=2, b_prior=8).weighted(200)
        >>> weighted_model.prior
        {'a_prior': 40.0, 'b_prior': 160.0}
        """

    @abstractmethod
    def n_observations(self, statistics: Statistics) -> float:
        """
        Number of observations of a variant, e.g. users.

        ``BayesianTest`` uses it to turn ``prior_fraction`` into a number of
        observations.

        Parameters
        ----------
        statistics : Statistics
            Output of ``summarize``.

        Returns
        -------
        n_observations : float
            Number of observations, including the zeros in the delta models.
        """

    @abstractmethod
    def observed(self, statistics: Statistics) -> dict[str, Any]:
        """
        Summary of the data of a variant, without the prior. ``evaluate``
        includes it in its results, in the same order.

        Parameters
        ----------
        statistics : Statistics
            Output of ``summarize``.

        Returns
        -------
        observed_data : dict[str, Any]
            The keys depend on the model, but have to be the same for all
            variants.

        Examples
        --------
        >>> from ab_bsf.bayesian.models import BetaBernoulli
        >>> BetaBernoulli().observed({"totals": 10, "positives": 2})
        {'totals': 10, 'positives': 2, 'positive_rate': 0.2}
        """

    @abstractmethod
    def posterior_samples(
        self, statistics: Statistics, sim_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Random samples of the metric from the posterior of a variant.

        They are samples of the metric that is compared, which is not always a
        parameter of the model. For example, ``GammaExponential`` has a prior on
        the rate, but returns samples of the mean duration, 1 / rate.

        Parameters
        ----------
        statistics : Statistics
            Output of ``summarize``.
        sim_count : int
            Number of samples.
        rng : np.random.Generator
            Random number generator, e.g. ``np.random.default_rng(seed)``.

        Returns
        -------
        samples : np.ndarray
            One value per sample, with shape ``(sim_count,)``.
        """

    @abstractmethod
    def posterior_mean(self, statistics: Statistics) -> float:
        """
        Estimate of the metric of a variant: the mean of its posterior.

        It is calculated with a formula, not from the samples, so it does not
        depend on the seed. The formula is exact in all the models except
        ``DeltaLognormal``, where it is an approximation.

        Parameters
        ----------
        statistics : Statistics
            Output of ``summarize``.

        Returns
        -------
        posterior_mean : float
            In the units of the metric.
        """
