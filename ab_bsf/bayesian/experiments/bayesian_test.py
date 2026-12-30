import warnings
from typing import Any

import numpy as np

from ab_bsf.bayesian.metrics.evaluation import (
    estimate_credible_intervals,
    estimate_expected_loss,
    estimate_probabilities,
    estimate_relative_credible_intervals,
    estimate_relative_differences,
)
from ab_bsf.bayesian.models import ConjugateModel
from ab_bsf.bayesian.models.base import Data


def _check_missing_in_data(data: Data) -> None:
    if np.isnan(np.asarray(data, dtype=float)).any():
        raise ValueError("The data cannot have missing values")


class BayesianTest:
    r"""
    Bayesian test that compares two or more variants, e.g. a control and one or more
    treatments.

    It is the base of all the Bayesian tests, e.g. ``BinaryBayesianTest``, which only
    add a default model and a method for aggregated data. It can also be used directly
    with your own ``ConjugateModel``.

    It works in three steps:

    1. ``add_variant_data`` reduces the data of each variant to a few totals, e.g.
       users and conversions, which are all that the model needs.
    2. The model combines them with the prior to get the posterior of each variant.
    3. ``evaluate`` takes random samples from each posterior (Monte Carlo) and compares
       the variants sample by sample.

    The maths of step 2 is in each model, e.g. ``BetaBernoulli``, and that of step 3
    in ``ab_bsf.bayesian.metrics``.

    Weight of the prior
    -------------------
    All variants share the prior of the model. By default it is very weak, so the data
    decides. To use what you already know, set it in the model or fit it to historical
    data with ``fit_priors``.

    A fitted prior counts as much as all the historical data, which is often more than
    the experiment itself. As it is the same for all variants, it pulls them towards
    each other and can hide a real effect. ``prior_fraction`` reduces its weight to

    $$
    w = \text{prior\_fraction} \cdot \bar{n}
    $$

    observations, where $\bar{n}$ is the average number of observations per variant.
    For example, with 1,000 users per variant, ``prior_fraction=0.2`` makes the prior
    worth 200 users. Do not use it with the default priors: it would give them a weight
    that they should not have.

    Parameters
    ----------
    model : ConjugateModel
        The model of the data, with the prior shared by all variants.

    Examples
    --------
    >>> from ab_bsf.bayesian.models import BetaBernoulli
    >>> test = BayesianTest(BetaBernoulli())  # the same as BinaryBayesianTest()
    >>> test.add_variant_data("control", [0, 0, 0, 1, 0, 0, 0, 0, 1, 0])
    >>> test.add_variant_data("treatment", [0, 1, 0, 1, 0, 0, 1, 0, 1, 0])
    >>> test.variant_names
    ['control', 'treatment']
    """

    def __init__(self, model: ConjugateModel) -> None:
        self.model = model
        self.data: dict[str, dict[str, Any]] = {}

    def fit_priors(self, historical: Data) -> "BayesianTest":
        """
        Set the prior from historical data, e.g. from before the experiment.

        Parameters
        ----------
        historical : Data
            Raw data, one value per observation, of the same metric as the
            experiment. It cannot have missing values, see ``add_variant_data``.

        Returns
        -------
        self : BayesianTest
            The same test, with the prior in ``self.model.prior``.

        Examples
        --------
        A history of 5,000 users is much more than the 1,000 per variant of the
        experiment, and at its full weight it hides part of the effect:

        >>> from ab_bsf.bayesian.experiments import BinaryBayesianTest
        >>> history = [1] * 600 + [0] * 4400  # 12% of 5,000 users converted
        >>> test = BinaryBayesianTest().fit_priors(history)
        >>> test.add_variant_data_agg("control", totals=1000, positives=110)
        >>> test.add_variant_data_agg("treatment", totals=1000, positives=150)
        >>> probabilities = test.probabs_of_being_best(seed=1)
        >>> round(probabilities["treatment"], 2)
        0.87

        With the weight of 200 users:

        >>> probabilities = test.probabs_of_being_best(seed=1, prior_fraction=0.2)
        >>> round(probabilities["treatment"], 2)
        0.99
        """
        _check_missing_in_data(historical)
        self.model.fit_priors(historical)
        return self

    def add_variant_data(self, name: str, data: Data, replace: bool = True) -> None:
        """
        Add the raw data of a variant.

        Parameters
        ----------
        name : str
            Name of the variant. The first one added is the reference of the relative
            differences, unless ``evaluate`` is given another.
        data : Data
            One value per observation, e.g. per user. It cannot have missing values.
            If they mean 0, e.g. the user did not buy, replace them first, e.g. with
            ``fillna(0)``.
        replace : bool, default True
            What to do if the variant already exists: replace its data (True) or add
            the new data to it (False), e.g. when data arrives every day.
        """
        _check_missing_in_data(data)
        self._store(name, self.model.summarize(data), replace)

    def delete_variant(self, name: str) -> None:
        """Delete a variant and all its data. Warns if it does not exist."""
        if not isinstance(name, str):
            raise TypeError("Variant name has to be a string.")
        if name not in self.data:
            warnings.warn(
                f"Nothing to be deleted. Variant {name} is not in experiment."
            )
        else:
            del self.data[name]

    def evaluate(
        self,
        sim_count: int = 20000,
        seed: int | None = None,
        min_is_best: bool = False,
        interval_alpha: float = 0.90,
        reference: str | None = None,
        return_samples: bool = True,
        prior_fraction: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        All the results of the test, for every variant.

        Parameters
        ----------
        sim_count : int, default 20000
            Number of samples from each posterior. More samples give more stable
            results.
        seed : int, optional
            Seed of the samples. Use it to always get the same results.
        min_is_best : bool, default False
            Whether the lowest metric is the best one, e.g. for waiting times.
        interval_alpha : float, default 0.90
            Probability inside the credible intervals. It is not a significance level:
            0.90 gives 90% intervals, with 5% left out on each side.
        reference : str, optional
            Variant that the others are compared with in the relative differences.
            Defaults to the first one added.
        return_samples : bool, default True
            Whether to include the posterior samples, e.g. to plot them.
        prior_fraction : float, optional
            Weight of the prior, as a fraction of the average number of observations
            per variant. Defaults to the prior as it is. See "Weight of the prior" in
            ``BayesianTest``.

        Returns
        -------
        evaluation : list[dict[str, Any]]
            One dict per variant, in the order in which they were added, with:

            - ``variant``: its name.
            - The observed data, which depends on the model, e.g. ``totals``,
              ``positives`` and ``positive_rate`` for ``BetaBernoulli``.
            - ``posterior_mean``: estimate of the metric. It comes from a formula, not
              from the samples.
            - ``credible_interval``: see ``credible_intervals``.
            - ``relative_difference``: average of the relative difference with the
              reference, e.g. 0.05 is 5% more. It is 0 for the reference.
            - ``relative_credible_interval``: credible interval of that difference.
            - ``prob_being_best``: see ``probabs_of_being_best``.
            - ``expected_loss``: see ``expected_loss``.
            - ``posterior_samples``: the samples, if ``return_samples`` is True.

        Examples
        --------
        >>> from ab_bsf.bayesian.experiments import BinaryBayesianTest
        >>> test = BinaryBayesianTest()
        >>> test.add_variant_data_agg("control", totals=1000, positives=110)
        >>> test.add_variant_data_agg("treatment", totals=1000, positives=150)
        >>> control, treatment = test.evaluate(seed=1)

        The treatment converts about 37% more, and that figure is between 13% and 66%
        with a probability of 90%:

        >>> round(treatment["relative_difference"], 2)
        0.37
        >>> [round(limit, 2) for limit in treatment["relative_credible_interval"]]
        [0.13, 0.66]

        Choosing the control would lose about 4 percentage points:

        >>> round(control["expected_loss"], 2)
        0.04
        """
        if not self.data:
            return []
        ref = self._reference_idx(reference)
        model = self._weighted_model(prior_fraction)
        samples = self._posterior_samples(model, sim_count, seed)
        statistics = list(self.data.values())

        observed = [self.model.observed(s) for s in statistics]
        columns: dict[str, list[Any]] = {"variant": self.variant_names}
        columns.update({key: [row[key] for row in observed] for key in observed[0]})
        columns["posterior_mean"] = [
            round(model.posterior_mean(s), 5) for s in statistics
        ]
        columns["credible_interval"] = estimate_credible_intervals(
            samples, interval_alpha
        )
        columns["relative_difference"] = estimate_relative_differences(samples, ref)
        columns["relative_credible_interval"] = estimate_relative_credible_intervals(
            samples, ref, interval_alpha
        )
        columns["prob_being_best"] = estimate_probabilities(samples, min_is_best)
        columns["expected_loss"] = estimate_expected_loss(samples, min_is_best)
        if return_samples:
            columns["posterior_samples"] = list(samples)

        keys = list(columns)
        evaluation = [dict(zip(keys, row)) for row in zip(*columns.values())]
        return evaluation

    def probabs_of_being_best(
        self,
        sim_count: int = 20000,
        seed: int | None = None,
        min_is_best: bool = False,
        prior_fraction: float | None = None,
    ) -> dict[str, float]:
        """
        Probability that each variant is the best one, given the data and the prior.

        The parameters are those of ``evaluate``.

        Returns
        -------
        probabilities : dict[str, float]
            One probability per variant. They add up to 1.
        """
        probabilities = self._by_variant(
            estimate_probabilities, sim_count, seed, prior_fraction, min_is_best
        )
        return probabilities

    def expected_loss(
        self,
        sim_count: int = 20000,
        seed: int | None = None,
        min_is_best: bool = False,
        prior_fraction: float | None = None,
    ) -> dict[str, float]:
        """
        How much you would lose on average by choosing each variant, given that another
        one may be better.

        The probability of being best says how likely a mistake is; the expected loss
        also takes into account how big it would be. A common rule is to choose a
        variant when its expected loss is too small to matter.

        The parameters are those of ``evaluate``.

        Returns
        -------
        losses : dict[str, float]
            One loss per variant, in the units of the metric. For example, 0.001 for a
            conversion rate is 0.1 percentage points.
        """
        losses = self._by_variant(
            estimate_expected_loss, sim_count, seed, prior_fraction, min_is_best
        )
        return losses

    def credible_intervals(
        self,
        sim_count: int = 20000,
        seed: int | None = None,
        interval_alpha: float = 0.90,
        prior_fraction: float | None = None,
    ) -> dict[str, list[float]]:
        """
        Interval that contains the metric of each variant with probability
        ``interval_alpha``, given the data and the prior.

        The parameters are those of ``evaluate``.

        Returns
        -------
        intervals : dict[str, list[float]]
            ``[lower, upper]`` for each variant.
        """
        intervals = self._by_variant(
            estimate_credible_intervals, sim_count, seed, prior_fraction, interval_alpha
        )
        return intervals

    @property
    def variant_names(self) -> list[str]:
        return list(self.data)

    def _store(self, name: str, statistics: dict[str, Any], replace: bool) -> None:
        if not isinstance(name, str):
            raise TypeError("Variant name has to be a string.")
        for total in statistics.values():
            _check_missing_in_data(total)
        self.model.validate(statistics)
        if name not in self.data:
            self.data[name] = statistics
        elif replace:
            warnings.warn(
                f"Variant {name} already exists - new data is replacing it. "
                "If you wish to append instead, use replace=False."
            )
            self.data[name] = statistics
        else:
            warnings.warn(
                f"Variant {name} already exists - new data is appended to variant. "
                "If you wish to replace data instead, use replace=True."
            )
            for key, value in statistics.items():
                self.data[name][key] = self.data[name][key] + value

    def _weighted_model(self, prior_fraction: float | None) -> ConjugateModel:
        if prior_fraction is None:
            return self.model
        if prior_fraction <= 0:
            raise ValueError("prior_fraction must be positive")
        mean_n = float(
            np.mean([self.model.n_observations(s) for s in self.data.values()])
        )
        return self.model.weighted(prior_fraction * mean_n)

    def _posterior_samples(
        self, model: ConjugateModel, sim_count: int, seed: int | None
    ) -> np.ndarray:
        """Posterior samples of each variant's metric, shape (n_variants, sim_count)."""
        rng = np.random.default_rng(seed)
        return np.array(
            [model.posterior_samples(s, sim_count, rng) for s in self.data.values()]
        )

    def _by_variant(
        self,
        estimate,
        sim_count: int,
        seed: int | None,
        prior_fraction: float | None,
        *args,
    ) -> dict:
        if not self.data:
            return {}
        model = self._weighted_model(prior_fraction)
        samples = self._posterior_samples(model, sim_count, seed)
        return dict(zip(self.variant_names, estimate(samples, *args)))

    def _reference_idx(self, reference: str | None) -> int:
        if reference is None:
            return 0
        if reference not in self.data:
            raise ValueError(
                f"Reference variant '{reference}' is not in the experiment."
            )
        return self.variant_names.index(reference)
