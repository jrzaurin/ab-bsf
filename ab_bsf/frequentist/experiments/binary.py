import numpy as np
from scipy.stats import norm

from ab_bsf.frequentist.experiments.base import (
    BaseFrequentistTest,
    Distribution,
    TestType,
)
from ab_bsf.utils.utils import alias_params


class BinaryFrequentistTest(BaseFrequentistTest):
    r"""
    Frequentist design for conversion-rate experiments.

    The design rests on the normal approximation of the difference in
    conversion rates. With $n_c$ control and $n_t = r \, n_c$ treatment
    observations ($r$ is ``ratio``), and the same per-observation variance
    $\sigma^2$ (``p1_observed_var``) in both arms:

    $$
    SE = \sqrt{\sigma^2 \left(\frac{1}{n_c} + \frac{1}{n_t}\right)},
    \qquad
    Z = \frac{\hat{p}_2 - \hat{p}_1}{SE}
    $$

    where $\hat{p}_1$ and $\hat{p}_2$ are the observed conversion rates. Under
    $H_0$ (no effect) $Z \sim \mathcal{N}(0, 1)$, and $H_0$ is rejected when $Z$
    exceeds the critical value $z_\alpha$ ($z_{\alpha/2}$ if two-tailed). If the
    true rates are $p_1$ and $p_2$, $Z \sim \mathcal{N}(z_{stat}, 1)$ with
    $z_{stat} = (p_2 - p_1) / SE$, so

    $$
    \text{power} = P(Z > z_\alpha) = 1 - \Phi(z_\alpha - z_{stat})
    $$

    Two-tailed tests add the opposite tail, $\Phi(-z_{\alpha/2} - z_{stat})$. The
    three methods solve this one relation for different unknowns:

    - ``power_given_sample_size``: compute $z_{stat}$ and evaluate the power.
    - ``sample_size_given_power``: require $z_{stat} = z_\alpha + z_\beta$, with
      $z_\beta = \Phi^{-1}(\text{power})$, and solve for $n_c$.
    - ``minimum_detectable_effect``: require $z_{stat} = z_\alpha + z_\beta$, and
      solve for $p_2$.

    The other parameters are those of ``BaseFrequentistTest``.

    Parameters
    ----------
    n1 : int
        Control sample size. Alias: ``n_control``.
    p1 : float
        Baseline conversion rate. Alias: ``baseline_conversion``.
    p1_observed_var : float
        Empirical per-observation variance of the metric, required. It is used
        for both arms.

    Examples
    --------
    >>> test = BinaryFrequentistTest(n1=1000, p1=0.05, p1_observed_var=0.0475)
    >>> test.sample_size_given_power(p2=0.10)
    (235, 235)
    """

    @alias_params(p1="baseline_conversion", n1="n_control")
    def __init__(
        self,
        n1: int,
        p1: float,
        p1_observed_var: float,
        alpha: float = 0.05,
        power: float = 0.8,
        n2: int | None = None,
        ratio: float = 1.0,
        distribution: Distribution = "normal",
        test_type: TestType = "one_tail",
        n_variants: int | None = None,
    ):
        if not 0 < p1 < 1:
            raise ValueError("p1 must be a conversion rate strictly between 0 and 1")
        if p1_observed_var <= 0:
            raise ValueError("p1_observed_var must be positive")
        super().__init__(
            n1, p1, alpha, power, n2, ratio, distribution, test_type, n_variants
        )
        self.p1_observed_var = p1_observed_var

    @alias_params(p2="target_conversion")
    def sample_size_given_power(self, p2: float) -> tuple[int, int]:
        r"""
        Sample sizes to detect a move from $p_1$ to $p_2$.

        Substituting $n_t = r \, n_c$ in $(p_2 - p_1) / SE = z_\alpha + z_\beta$
        gives $1/n_c + 1/n_t = (1 + 1/r) / n_c$, hence

        $$
        n_c = \frac{(z_\alpha + z_\beta)^2 \, \sigma^2 \, (1 + 1/r)}{(p_2 - p_1)^2}
        $$

        $n_c$ is unknown here, so $z_\alpha$ always comes from the normal
        distribution, and the opposite tail of a two-tailed test is ignored.

        Parameters
        ----------
        p2 : float
            Conversion rate to detect. Alias: ``target_conversion``.
        """
        if not 0 < p2 < 1:
            raise ValueError("p2 must be strictly between 0 and 1")
        if abs(p2 - self.p1) < 1e-12:
            raise ValueError("p1 and p2 are too similar (zero effect)")
        z = self._z_alpha() + norm.ppf(self.power)
        n_control = (
            z**2 * self.p1_observed_var * (1 + 1 / self.ratio) / (p2 - self.p1) ** 2
        )
        n_control = int(np.ceil(n_control))
        return n_control, int(np.ceil(n_control * self.ratio))

    @alias_params(p2="target_conversion")
    def power_given_sample_size(
        self, p2: float, control_sample_size: int | None = None
    ) -> float:
        """
        Power to detect a move from $p_1$ to $p_2$ with the stored or given control
        size.

        $z_{stat}$ is the expected value of $Z$ when the true rates are $p_1$ and
        $p_2$: the effect $p_2 - p_1$ measured in standard errors.

        Parameters
        ----------
        p2 : float
            Conversion rate to detect. Alias: ``target_conversion``.
        control_sample_size : int, optional
            Control size to use instead of ``n1``.
        """
        n_c, n_t = self._overwrite_sample_size(control_sample_size)
        z_a = self._z_alpha(n_c, n_t)
        z_stat = (p2 - self.p1) / np.sqrt(self.p1_observed_var * (1 / n_c + 1 / n_t))
        return self._power_from_z(z_stat, z_a)

    def minimum_detectable_effect(
        self, control_sample_size: int | None = None
    ) -> tuple[float, float]:
        r"""
        Smallest upward lift detectable with ``power``: (relative MDE, p2_min).

        Solving $(p_2 - p_1) / SE = z_\alpha + z_\beta$ for $p_2$ gives

        $$
        p_2 = p_1 + (z_\alpha + z_\beta) \, SE
        $$

        capped at 1. The relative MDE is $(p_2 - p_1) / p_1$.

        Parameters
        ----------
        control_sample_size : int, optional
            Control size to use instead of ``n1``.
        """
        n_c, n_t = self._overwrite_sample_size(control_sample_size)
        z = self._z_alpha(n_c, n_t) + norm.ppf(self.power)
        p2 = min(self.p1 + z * np.sqrt(self.p1_observed_var * (1 / n_c + 1 / n_t)), 1.0)
        return (p2 - self.p1) / self.p1, float(p2)
