import numpy as np
from scipy.stats import norm

from ab_bsf.frequentist.experiments.base import (
    BaseFrequentistTest,
    Distribution,
    TestType,
)
from ab_bsf.utils.utils import alias_params


class ContinuousFrequentistTest(BaseFrequentistTest):
    r"""
    Frequentist design for continuous metrics (revenue, time spent), comparing
    the means of control and treatment.

    The design rests on the normal approximation of the difference in means.
    With $n_c$ control and $n_t = r \, n_c$ treatment observations ($r$ is
    ``ratio``), and standard deviations $\sigma_1$ (``std1``) and $\sigma_2$
    (``std2``) (Welch-style, so they may differ):

    $$
    SE = \sqrt{\frac{\sigma_1^2}{n_c} + \frac{\sigma_2^2}{n_t}},
    \qquad
    Z = \frac{\hat{\mu}_2 - \hat{\mu}_1}{SE}
    $$

    where $\hat{\mu}_1$ and $\hat{\mu}_2$ are the observed means. Under $H_0$ (no
    effect) $Z \sim \mathcal{N}(0, 1)$, and $H_0$ is rejected when $Z$ exceeds the
    critical value $z_\alpha$ ($z_{\alpha/2}$ if two-tailed). If the true means are
    $\mu_1$ (``p1``) and $\mu_2$ (``p2``), $Z \sim \mathcal{N}(z_{stat}, 1)$ with
    $z_{stat} = (\mu_2 - \mu_1) / SE$, so

    $$
    \text{power} = P(Z > z_\alpha) = 1 - \Phi(z_\alpha - z_{stat})
    $$

    Two-tailed tests add the opposite tail, $\Phi(-z_{\alpha/2} - z_{stat})$. The
    three methods solve this one relation for different unknowns:

    - ``power_given_sample_size``: compute $z_{stat}$ and evaluate the power.
    - ``sample_size_given_power``: require $z_{stat} = z_\alpha + z_\beta$, with
      $z_\beta = \Phi^{-1}(\text{power})$, and solve for $n_c$.
    - ``minimum_detectable_effect``: require $z_{stat} = z_\alpha + z_\beta$, and
      solve for $\mu_2 - \mu_1$.

    The other parameters are those of ``BaseFrequentistTest``.

    Parameters
    ----------
    n1 : int
        Control sample size. Alias: ``n_control``.
    p1 : float
        Control mean. Alias: ``mean1``.
    std1 : float
        Standard deviation of the metric in control.
    std2 : float, optional
        Standard deviation in treatment (defaults to std1).

    Examples
    --------
    >>> test = ContinuousFrequentistTest(n1=1000, mean1=100, std1=20)
    >>> test.test_duration(daily_observations=500, mde=0.1)["duration_days"]
    0.0
    >>> # A smaller lift needs 1603 control observations, 603 beyond the 1000 already
    >>> # collected, i.e. 7 days at 100 per day:
    >>> test.test_duration(daily_observations=100, mde=0.015)["duration_days"]
    7.0
    """

    @alias_params(p1="mean1", n1="n_control")
    def __init__(
        self,
        n1: int,
        p1: float,
        std1: float,
        std2: float | None = None,
        alpha: float = 0.1,
        power: float = 0.8,
        n2: int | None = None,
        ratio: float = 1.0,
        distribution: Distribution = "normal",
        test_type: TestType = "one_tail",
        n_variants: int | None = None,
    ):
        super().__init__(
            n1, p1, alpha, power, n2, ratio, distribution, test_type, n_variants
        )
        self.std1 = float(std1)
        self.std2 = float(std1 if std2 is None else std2)
        if self.std1 <= 0 or self.std2 <= 0:
            raise ValueError("std1 and std2 must be positive")

    def _se(self, n_c: int, n_t: int) -> float:
        """Standard error of the difference in means."""
        return float(np.sqrt(self.std1**2 / n_c + self.std2**2 / n_t))

    @alias_params(p2="mean2")
    def sample_size_given_power(self, p2: float) -> tuple[int, int]:
        r"""
        Sample sizes to detect a move from $\mu_1$ to $\mu_2$.

        Substituting $n_t = r \, n_c$ in $|\mu_2 - \mu_1| / SE = z_\alpha + z_\beta$
        gives $SE^2 = (\sigma_1^2 + \sigma_2^2 / r) / n_c$, hence

        $$
        n_c = \frac{(z_\alpha + z_\beta)^2 \, (\sigma_1^2 + \sigma_2^2 / r)}
        {(\mu_2 - \mu_1)^2}
        $$

        $n_c$ is unknown here, so $z_\alpha$ always comes from the normal
        distribution, and the opposite tail of a two-tailed test is ignored.

        Parameters
        ----------
        p2 : float
            Treatment mean to detect. Alias: ``mean2``.
        """
        delta = abs(p2 - self.p1)
        if delta == 0:
            raise ValueError("p2 equals p1 (zero effect)")
        z = self._z_alpha() + norm.ppf(self.power)
        n_control = int(
            np.ceil(z**2 * (self.std1**2 + self.std2**2 / self.ratio) / delta**2)
        )
        return n_control, int(np.ceil(n_control * self.ratio))

    @alias_params(p2="mean2")
    def power_given_sample_size(
        self, p2: float, control_sample_size: int | None = None
    ) -> float:
        r"""
        Power to detect a move from $\mu_1$ to $\mu_2$ with the stored or given
        control size.

        $z_{stat} = (\mu_2 - \mu_1) / SE$ is the effect measured in standard errors.

        Parameters
        ----------
        p2 : float
            Treatment mean to detect. Alias: ``mean2``.
        control_sample_size : int, optional
            Control size to use instead of ``n1``.
        """
        n_c, n_t = self._overwrite_sample_size(control_sample_size)
        return self._power_from_z(
            (p2 - self.p1) / self._se(n_c, n_t), self._z_alpha(n_c, n_t)
        )

    def minimum_detectable_effect(
        self, control_sample_size: int | None = None
    ) -> tuple[float, float]:
        r"""
        Smallest upward lift detectable with ``power``: (relative MDE, mean2_min).

        Solving $(\mu_2 - \mu_1) / SE = z_\alpha + z_\beta$ for the difference gives

        $$
        \mu_2 - \mu_1 = (z_\alpha + z_\beta) \, SE
        $$

        The relative MDE is $(\mu_2 - \mu_1) / \mu_1$.

        Parameters
        ----------
        control_sample_size : int, optional
            Control size to use instead of ``n1``.
        """
        n_c, n_t = self._overwrite_sample_size(control_sample_size)
        min_diff = (self._z_alpha(n_c, n_t) + norm.ppf(self.power)) * self._se(n_c, n_t)
        mde = min_diff / self.p1 if self.p1 != 0 else float("inf")
        return float(mde), float(self.p1 + min_diff)
