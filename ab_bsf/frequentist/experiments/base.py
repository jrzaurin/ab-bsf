from abc import ABC, abstractmethod
from typing import Any, Literal

import numpy as np
from scipy.stats import norm, t

TestType = Literal["one_tail", "two_tail"]
Distribution = Literal["normal", "t"]


class BaseFrequentistTest(ABC):
    """
    Base class for frequentist design classes.

    Parameters
    ----------
    n1 : int
        Control sample size already available (or planned). MDE and power use it
        by default; ``test_duration`` counts the days needed *beyond* it. For
        example, if n1 = 1000, we need 2700 control observations and
        daily_observations = 100, then test_duration will return 17 days.
    p1 : float
        Baseline metric: conversion rate (binary) or mean (continuous).
    alpha : float
        Significance level.
    power: float
        Target power.
    n2 : int, optional
        Treatment sample size. Defaults to ``n1 * ratio``. If given, ``ratio`` is
        ignored and calculated as ``n2 / n1``.
    ratio : float
        Treatment / control size.
    distribution : "normal" | "t"
        Critical values from the normal or t distribution (power always uses the
        normal approximation for the non-centrality).
    test_type : "one_tail" | "two_tail"
    n_variants : int, optional
        Total arms, including control. Turns on Bonferroni correction,
        ``alpha_ = alpha / (n_variants - 1)``; equal groups only.
    """

    def __init__(
        self,
        n1: int,
        p1: float,
        alpha: float = 0.1,
        power: float = 0.8,
        n2: int | None = None,
        ratio: float = 1.0,
        distribution: Distribution = "normal",
        test_type: TestType = "one_tail",
        n_variants: int | None = None,
    ) -> None:
        if n1 <= 0:
            raise ValueError("n1 must be positive")
        if n2 is not None and n2 <= 0:
            raise ValueError("n2 must be positive")
        if not 0 < alpha < 1 or not 0 < power < 1:
            raise ValueError("alpha and power must be between 0 and 1")
        if ratio <= 0:
            raise ValueError("ratio must be positive")
        if test_type not in ("one_tail", "two_tail"):
            raise ValueError("test_type must be 'one_tail' or 'two_tail'")
        if distribution not in ("normal", "t"):
            raise ValueError("distribution must be 'normal' or 't'")

        self.n1 = int(n1)
        self.p1 = p1
        self.alpha = alpha
        self.power = power
        self.ratio = ratio if n2 is None else n2 / n1
        self.n2 = int(n2) if n2 is not None else round(n1 * ratio)
        self.distribution = distribution
        self.test_type = test_type
        self.n_variants = n_variants

        if n_variants is not None:
            if n_variants < 2:
                raise ValueError("n_variants must be at least 2")
            if self.n2 != self.n1 or ratio != 1.0:
                raise ValueError("n_variants is not supported for non-equal groups")
            self.alpha_ = alpha / (n_variants - 1)
        else:
            self.alpha_ = alpha

    @abstractmethod
    def minimum_detectable_effect(
        self, control_sample_size: int | None = None
    ) -> tuple[float, float]:
        """
        referred elsewhere as MDE.
        Is the (relative MDE, target metric) detectable with ``power`` at the given size."""

    def mde_given_duration(self, daily_observations: int, days: int) -> dict[str, Any]:
        """
        What can be detected in a fixed number of days: the MDE at
        ``self.power`` with ``daily_observations * days`` control observations.
        """
        n = int(daily_observations * days)
        mde, target = self.minimum_detectable_effect(control_sample_size=n)
        return {
            "duration_days": days,
            "control_sample_size": n,
            "mde_relative": mde,
            "target_mean": target,
            "power": self.power,
        }

    @abstractmethod
    def power_given_sample_size(
        self, p2: float, control_sample_size: int | None = None
    ) -> float:
        """Power to detect a move from ``p1`` to ``p2``."""

    def power_given_sample_size_multivariant(
        self, p2: float, control_sample_size: int | None = None
    ) -> tuple[float, float]:
        """
        (per-comparison power, $P$(at least one arm significant)) when every treatment
        arm has the effect, assuming independent comparisons.
        """
        self._require_variants()
        per = self.power_given_sample_size(p2, control_sample_size)
        return per, 1 - (1 - per) ** (self.n_variants - 1)

    def power_over_time(
        self, daily_observations: int, p2: float, max_days: int = 60
    ) -> tuple[list[int], list[float]]:
        """Power after each day when control grows by ``daily_observations`` per
        day (from zero)."""
        days = list(range(1, max_days + 1))
        return days, [
            self.power_given_sample_size(p2, daily_observations * d) for d in days
        ]

    def days_for_target_power(
        self,
        daily_observations: int,
        p2: float,
        target_power: float | None = None,
        max_days: int = 365,
    ) -> int | None:
        """First day on which power reaches ``target_power`` (default:
        ``self.power``), or None if not reached within ``max_days``."""
        target_power = self.power if target_power is None else target_power
        days, powers = self.power_over_time(daily_observations, p2, max_days)
        return next((d for d, pw in zip(days, powers) if pw >= target_power), None)

    @abstractmethod
    def sample_size_given_power(self, p2: float) -> tuple[int, int]:
        """(control, treatment) sizes needed to detect ``p1`` -> ``p2`` with ``power``."""

    def sample_size_given_power_multivariant(self, p2: float) -> tuple[int, list[int]]:
        """Control size and the list of treatment sizes (Bonferroni-corrected alpha)."""
        self._require_variants()
        n_control, n_treatment = self.sample_size_given_power(p2)
        return n_control, [n_treatment] * (self.n_variants - 1)

    def test_duration(
        self,
        daily_observations: int,
        mde: float | None = None,
        already_collected: bool = True,
    ) -> dict[str, Any]:
        """
        Days needed to detect a relative lift ``mde``.

        Parameters
        ----------
        daily_observations : int
            New observations per day for the *control* group. (treatment groups
            get ``daily_observations * ratio``).
        mde : float, optional
            Relative lift to detect (e.g. 0.05 = +5%). Defaults to the current MDE.
        already_collected : bool, default True
            If True, the ``n1`` control observations given at construction count
            towards the requirement; days never go negative.

        Returns
        -------
        test_info : dict
            dict with ``duration_days``, ``required sizes``, ``target_mean``
            ``mde_relative`` and ``mde_absolute``.
        """
        if daily_observations <= 0:
            raise ValueError("daily_observations must be positive")
        mde, target = self._target(mde)
        if self.n_variants is not None:
            n_control, n_treatments = self.sample_size_given_power_multivariant(target)
            n_treatment = n_treatments[0]
        else:
            n_control, n_treatment = self.sample_size_given_power(target)
        have = self.n1 if already_collected else 0
        days = max(0.0, float(np.ceil((n_control - have) / daily_observations)))

        test_info = {
            "duration_days": days,
            "required_control_sample_size": n_control,
            "required_treatment_sample_size": n_treatment,
            "target_mean": target,
            "mde_relative": mde,
            "mde_absolute": target - self.p1,
        }
        return test_info

    def _overwrite_sample_size(self, sample_size: int | None = None) -> tuple[int, int]:
        """(control, treatment) sizes: the stored ones, or ``sample_size`` and
        ``sample_size * ratio``."""
        if sample_size is None:
            return self.n1, self.n2
        return int(sample_size), max(1, int(np.ceil(sample_size * self.ratio - 1e-9)))

    def _z_alpha(
        self,
        n_control: int | None = None,
        n_treatment: int | None = None,
        alpha: float | None = None,
    ) -> float:
        """
        Compute the critical value from the alpha level and the distribution.
        """
        a = self.alpha_ if alpha is None else alpha
        q = 1 - a / 2 if self.test_type == "two_tail" else 1 - a
        if (
            self.distribution == "t"
            and n_control is not None
            and n_treatment is not None
        ):
            return float(t.ppf(q, n_control + n_treatment - 2))
        return float(norm.ppf(q))

    def _power_from_z(self, z_stat: float, z_alpha: float) -> float:
        """Power for a test statistic with mean ``z_stat`` (absolute value) under H1."""
        z_stat = abs(z_stat)
        power = 1 - norm.cdf(z_alpha - z_stat)
        if self.test_type == "two_tail":
            power += norm.cdf(-z_alpha - z_stat)
        return float(power)

    def _target(self, mde: float | None) -> tuple[float, float]:
        """mde and target metric given an optional relative MDE."""
        if mde is None:
            mde = self.minimum_detectable_effect()[0]
        return mde, self.p1 * (1 + mde)

    def _require_variants(self) -> None:
        if self.n_variants is None:
            raise ValueError(
                "Pass n_variants=... when creating the test to use multivariant methods"
            )
