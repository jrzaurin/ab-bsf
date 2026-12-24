import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from ab_bsf.frequentist.experiments.base import (
    BaseFrequentistTest,
    Distribution,
    TestType,
)
from ab_bsf.utils.utils import alias_params


class DeltaLognormalFrequentistTest(BaseFrequentistTest):
    r"""
    Frequentist design for zero-inflated, lognormal-ish metrics (revenue or volume
    per session), using a two-part test that mirrors the Bayesian delta-lognormal.

    Model
    -----
    Each observation is non-zero with probability $c$ (the conversion rate) and,
    in that case, lognormal with log-scale mean $\mu$ and SD $\sigma$. The overall
    mean is therefore

    $$
    \theta = c \, m, \qquad m = e^{\mu + \sigma^2 / 2}
    $$

    where $m$ is the mean among converters. A lift on $\theta$ comes from two
    places: more converters ($c$) or larger values among converters ($m$).
    Subscripts 1 and 2 are control and treatment. Note that the ``p2`` argument of
    the methods is the overall mean $\theta_2$, not the conversion rate $c_2$.

    Two tests
    ---------
    With $n_c$ control and $n_t = r \, n_c$ treatment observations ($r$ is
    ``ratio``):

    1. Conversion (zero vs non-zero): two-proportion z-test, using the baseline
        variance $c_1 (1 - c_1)$ for both arms,

        $$
        SE_{conv} = \sqrt{c_1 (1 - c_1) \left(\frac{1}{n_c} + \frac{1}{n_t}\right)},
        \qquad
        z_{stat} = \frac{c_2 - c_1}{SE_{conv}}
        $$

    2. Magnitude (among converters): t-test on the log of the values. If $\sigma$
        is unchanged, a change from $m_1$ to $m_2$ shifts the mean of the logs by
        $\log(m_2 / m_1)$, so

        $$
        SE_{mag} = \sigma \sqrt{\frac{1}{k_c} + \frac{1}{k_t}},
        \qquad
        z_{stat} = \frac{\log(m_2 / m_1)}{SE_{mag}}
        $$

        where $k_c = n_c \, c_1$ and $k_t = n_t \, c_1$ are the expected numbers of
        converters (the baseline $c_1$ is used for both arms: conservative when the
        treatment raises conversion).

    Both tests use the normal-approximation relation of the other design classes,

    $$
    \text{power} = 1 - \Phi(z_\alpha - z_{stat})
    $$

    plus the opposite tail if two-tailed. Here $z_\alpha$ is taken at the per-part
    significance level ``alpha_ / 2`` (Bonferroni, because the experiment "detects"
    an effect if *either* part is significant; set ``bonferroni_correction=False``
    to use ``alpha_`` for each).

    The methods answer slightly different questions, so they are not all exact
    inverses of each other:

    - ``mde_single_part``: the lift detectable if it came *entirely*
      from either one part (the larger of the two is returned). A lift split
      between both parts is not guaranteed to reach ``power``.
    - ``mde_split_lift``: the lift detectable, by *at least one* part, when it is
      split according to ``conversion_share``. The inverse of
      ``power_given_sample_size``.
    - ``sample_size_given_power``: sizes so that *both* parts reach ``power`` for
      their share of the lift.
    - ``power_given_sample_size``: probability that *at least one* part is
      significant. At the sizes from ``sample_size_given_power`` this is
      therefore above ``power``.

    The other parameters are those of ``BaseFrequentistTest``, except ``p1``: the
    baseline overall mean is computed internally as $\theta_1 = c_1 \, m_1$.

    Parameters
    ----------
    n1 : int
        Control sample size. Alias: ``n_control``.
    conversion_rate : float
        Baseline share of non-zero observations, $c_1$.
    mean_positive : float
        Baseline mean among converters, $m_1$.
    std_log : float, optional
        SD of the log of the values among converters, $\sigma$. Pass this or
        ``std_positive``.
    std_positive : float, optional
        Raw-scale SD of the positives, $s$, converted assuming lognormality:
        $\sigma^2 = \log(1 + (s / m_1)^2)$.
    conversion_share : float, default 0.5
        How a target lift on the overall mean is split between the two parts, on
        the log scale. With growth $g = \theta_2 / \theta_1$ and share $w$,
        conversion grows by $g^w$ and the converters' mean by $g^{1 - w}$, so the
        two multiply back to $g$. ``1`` puts the whole lift on conversion, ``0``
        on magnitude.
    bonferroni_correction : bool, default True
        Correct for testing two parts (conversion and magnitude), using
        ``alpha_ / 2`` for each. Independent of ``n_variants``, which corrects
        for having several treatments.

    Examples
    --------
    >>> test = DeltaLognormalFrequentistTest(
    ...     n1=5000, conversion_rate=0.3, mean_positive=35, std_log=0.5)
    >>> mde, target = test.minimum_detectable_effect()
    >>> round(mde, 3)
    0.086
    """

    @alias_params(n1="n_control")
    def __init__(
        self,
        n1: int,
        conversion_rate: float,
        mean_positive: float,
        std_log: float | None = None,
        std_positive: float | None = None,
        conversion_share: float = 0.5,
        bonferroni_correction: bool = True,
        alpha: float = 0.05,
        power: float = 0.8,
        n2: int | None = None,
        ratio: float = 1.0,
        distribution: Distribution = "normal",
        test_type: TestType = "one_tail",
        n_variants: int | None = None,
    ):
        overall_mean = float(conversion_rate * mean_positive)
        super().__init__(
            n1,
            overall_mean,
            alpha,
            power,
            n2,
            ratio,
            distribution,
            test_type,
            n_variants,
        )
        self.conversion_rate = float(conversion_rate)
        self.mean_positive = float(mean_positive)
        if not 0 < self.conversion_rate < 1:
            raise ValueError("conversion_rate must be strictly between 0 and 1")
        self.conversion_var = self.conversion_rate * (1 - self.conversion_rate)
        if std_log is not None:
            self.std_log = float(std_log)
        elif std_positive is not None:
            self.std_log = float(
                np.sqrt(np.log(1 + (std_positive / self.mean_positive) ** 2))
            )
        else:
            raise ValueError("Either std_log or std_positive must be provided")
        self.conversion_share = float(conversion_share)
        if not 0 <= self.conversion_share <= 1:
            raise ValueError("conversion_share must be in [0, 1]")
        self.bonferroni_correction = bonferroni_correction

    @alias_params(p2="target_overall_mean")
    def sample_size_given_power(self, p2: float) -> tuple[int, int]:
        r"""
        Sizes so that *both* parts reach ``power`` for their share of the lift
        (see ``conversion_share``). Each part is sized as in the other design
        classes, solving $|z_{stat}| = z_\alpha + z_\beta$ for $n_c$, with
        $n_t = r \, n_c$, and the larger of the two is returned.

        Conversion:

        $$
        n_c = \frac{(z_\alpha + z_\beta)^2 \, c_1 (1 - c_1) \, (1 + 1/r)}
        {(c_2 - c_1)^2}
        $$

        Magnitude, where the required number of control converters $k_c$ is turned
        into observations with $n_c = k_c / c_1$:

        $$
        k_c = \frac{(z_\alpha + z_\beta)^2 \, \sigma^2 \, (1 + 1/r)}
        {\log(m_2 / m_1)^2}
        $$

        If the whole lift goes to one part (conversion_share of 0 or 1), the
        other has no effect to detect and is ignored.

        Parameters
        ----------
        p2 : float
            Overall mean to detect. Alias: ``target_overall_mean``.
        """
        if p2 == self.p1:
            raise ValueError("p2 equals the baseline overall mean (zero effect)")
        z = self._z_alpha(alpha=self._alpha_part) + norm.ppf(self.power)
        conv2, mag2 = self._split(p2)
        r = self.ratio

        n_conv = 0.0
        if self.conversion_share > 0:
            n_conv = (
                z**2
                * self.conversion_var
                * (1 + 1 / r)
                / (conv2 - self.conversion_rate) ** 2
            )

        n_mag = 0.0
        if self.conversion_share < 1:
            effect_log = np.log(mag2 / self.mean_positive)
            n_mag = (
                z**2
                * self.std_log**2
                * (1 + 1 / r)
                / effect_log**2
                / self.conversion_rate
            )

        n_control = int(np.ceil(max(n_conv, n_mag)))
        return n_control, int(np.ceil(n_control * r))

    @alias_params(p2="target_overall_mean")
    def power_given_sample_size(
        self, p2: float, control_sample_size: int | None = None
    ) -> float:
        r"""
        Probability that at least one part is significant, with the lift split
        between the parts according to ``conversion_share``.

        Each part has power $1 - \Phi(z_\alpha - z_{stat})$ (plus the opposite tail
        if two-tailed), with $z_{stat}$ as in the class docstring. Treating the two
        tests as independent,

        $$
        P(\text{at least one}) =
        1 - (1 - \text{power}_{conv})(1 - \text{power}_{mag})
        $$

        Parameters
        ----------
        p2 : float
            Overall mean to detect. Alias: ``target_overall_mean``.
        control_sample_size : int, optional
            Control size to use instead of ``n1``.
        """
        n_c, n_t = self._overwrite_sample_size(control_sample_size)
        z_a = self._z_alpha(n_c, n_t, alpha=self._alpha_part)
        conv2, mag2 = self._split(p2)

        p1c = self.conversion_rate
        pw_conv = self._power_from_z(
            (conv2 - p1c) / np.sqrt(self.conversion_var * (1 / n_c + 1 / n_t)), z_a
        )

        k_c, k_t = max(n_c * p1c, 1.0), max(n_t * p1c, 1.0)
        z_mag = np.log(mag2 / self.mean_positive) / (
            self.std_log * np.sqrt(1 / k_c + 1 / k_t)
        )
        pw_mag = self._power_from_z(z_mag, z_a)

        return float(np.clip(pw_conv + pw_mag - pw_conv * pw_mag, 0, 1))

    def minimum_detectable_effect(
        self, control_sample_size: int | None = None
    ) -> tuple[float, float]:
        r"""
        Smallest relative lift on the overall mean detectable with ``power``,
        returned as (relative MDE, target overall mean).

        Each part is solved on its own, as in the other design classes,
        $z_{stat} = z_\alpha + z_\beta$, assuming the whole lift comes from that
        part:

        $$
        MDE_{conv} = \frac{c_2 - c_1}{c_1}
        = \frac{(z_\alpha + z_\beta) \, SE_{conv}}{c_1}
        $$

        $$
        MDE_{mag} = \frac{m_2}{m_1} - 1 = e^{(z_\alpha + z_\beta) \, SE_{mag}} - 1
        $$

        The larger of the two is returned: a lift of that size reaches ``power``
        if it comes entirely from either part. It is *not* guaranteed when the
        lift is split between both parts, since each then gets only a fraction
        of the effect (e.g. with ``conversion_share=0.75`` the power at the
        returned MDE can fall below ``power``).

        Parameters
        ----------
        control_sample_size : int, optional
            Control size to use instead of ``n1``.
        """
        n_c, n_t = self._overwrite_sample_size(control_sample_size)
        z = self._z_alpha(n_c, n_t, alpha=self._alpha_part) + norm.ppf(self.power)

        p = self.conversion_rate
        conv_abs = z * np.sqrt(self.conversion_var * (1 / n_c + 1 / n_t))
        mde_conv = conv_abs / p

        k_c, k_t = max(n_c * p, 1.0), max(n_t * p, 1.0)
        mde_mag = float(np.exp(z * self.std_log * np.sqrt(1 / k_c + 1 / k_t)) - 1)

        mde = max(mde_conv, mde_mag)
        return float(mde), float(self.p1 * (1 + mde))

    def mde_single_part(
        self, control_sample_size: int | None = None
    ) -> tuple[float, float]:
        """The default MDE: ``minimum_detectable_effect``.

        We introduce this name for consistency with the mde methods in this class.
        """
        return self.minimum_detectable_effect(control_sample_size)

    def mde_split_lift(
        self, control_sample_size: int | None = None
    ) -> tuple[float, float]:
        r"""
        Smallest relative lift on the overall mean detectable with ``power`` when it
        is split between the parts according to ``conversion_share``, returned as
        (relative MDE, target overall mean).

        Assuming a $w$ = ``conversion_share``, a lift $MDE$ on the overall mean moves both
        parts at once:

        $$
        c_2 = c_1 (1 + MDE)^w, \qquad m_2 = m_1 (1 + MDE)^{1 - w}
        $$

        so each part has its own $z_{stat}$:

        $$
        z_{conv} = \frac{c_2 - c_1}{SE_{conv}}, \qquad
        z_{mag} = \frac{\log(m_2 / m_1)}{SE_{mag}}
        $$

        The MDE is the lift at which *at least one* part is significant with
        probability ``power``, i.e. one minus the probability that both miss:

        $$
        1 - \Phi(z_\alpha - z_{conv}) \, \Phi(z_\alpha - z_{mag}) = \text{power}
        $$

        (one-tailed case). $MDE$ is inside both $\Phi$, so it cannot be isolated as
        in ``minimum_detectable_effect`` and the equation is solved numerically. This
        is the inverse of ``power_given_sample_size``.

        Parameters
        ----------
        control_sample_size : int, optional
            Control size to use instead of ``n1``.
        """
        max_lift = 1000.0
        if self._power_gap(max_lift, control_sample_size) < 0:
            # e.g. conversion_share=1 and few users: conversion cannot exceed 100%
            raise ValueError("No lift reaches the target power at this sample size")

        mde = float(brentq(self._power_gap, 0, max_lift, args=(control_sample_size,)))

        return mde, self.p1 * (1 + mde)

    def _power_gap(self, lift: float, control_sample_size: int | None) -> float:
        """Power at a relative ``lift`` minus the target power."""
        p2 = self.p1 * (1 + lift)
        return self.power_given_sample_size(p2, control_sample_size) - self.power

    @property
    def _alpha_part(self) -> float:
        """Significance level of each of the two tests."""
        return self.alpha_ / 2 if self.bonferroni_correction else self.alpha_

    def _split(self, p2: float) -> tuple[float, float]:
        """
        New conversion rate and new mean among converters for an overall target
        p2.

        The overall growth ``p2 / p1`` is split multiplicatively:
        ``c2 = c1 * growth^share`` and ``m2 = m1 * growth^(1 - share)``.
        """
        growth = p2 / self.p1
        if growth <= 0:
            raise ValueError("p2 must be positive")
        conv = self.conversion_rate * growth**self.conversion_share
        mag = self.mean_positive * growth ** (1 - self.conversion_share)
        return min(conv, 1 - 1e-9), mag
