"""Helpers shared by the t-tests and the regressions."""

from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

__all__ = [
    "adjust_p_values",
    "confidence_interval",
    "p_value",
    "resolve_groups",
    "welch",
]

Alternative = Literal["two-sided", "larger", "smaller"]


def adjust_p_values(
    results: dict[str, dict[str, float]],
    p_value_key: str = "p_values",
    method: Literal["bonferroni", "holm", "fdr_bh"] = "holm",
    alpha: float = 0.1,
) -> dict[str, dict[str, float]]:
    r"""
    Correct the p-values of several comparisons made at once: the more we test,
    the more likely it is that one is significant by chance.

    With $k$ comparisons and their p-values sorted, $p_1 \le \dots \le p_k$, the
    adjusted p-values are:

    - ``"bonferroni"``: $k \, p_i$. Limits to ``alpha`` the probability of having
      *any* false positive. The simplest and the strictest.
    - ``"holm"``: $(k - i + 1) \, p_i$, so the smallest is multiplied by $k$, the
      next by $k - 1$, etc. Same guarantee as Bonferroni and never less
      sensitive, which is why it is the default. Use it to compare several
      treatments with the control.
    - ``"fdr_bh"`` (False Discovery Rate - Benjamini-Hochberg): $k \, p_i / i$.
      Limits to ``alpha`` the expected *share* of false positives among the
      significant results. Less strict, use it to explore many KPIs.

    They are capped at 1 and, for the last two, adjusted so that they keep the
    order of the original p-values.

    Parameters
    ----------
    results : dict
        Output of one of the tests, e.g. ``t_test``, with one entry per comparison.
    p_value_key : str, default "p_values"
        Name of the p-value to correct, e.g. "p_values_conversion".
    method : {"holm", "bonferroni", "fdr_bh"}, default "holm"
        Correction method.
    alpha : float, default 0.1
        A comparison is significant if its adjusted p-value is at most ``alpha``.

    Returns
    -------
    dict
        ``results`` with ``<p_value_key>_adjusted`` and ``reject`` (whether it is
        significant) added to every comparison.
    """
    keys = list(results)
    reject, adj, _, _ = multipletests(
        [results[k][p_value_key] for k in keys], alpha=alpha, method=method
    )
    return {
        k: {**results[k], f"{p_value_key}_adjusted": float(a), "reject": bool(r)}
        for k, a, r in zip(keys, adj, reject)
    }


def welch(
    xt: np.ndarray, xc: np.ndarray, confidence_level: float, alternative: Alternative
) -> dict[str, float]:
    r"""
    Welch t-test: is the difference between two means larger than what we would
    expect by chance? Unlike the classic Student's t-test, it does not assume that
    both groups have the same variance.

    With means $\bar{x}_t$, $\bar{x}_c$, variances $s_t^2$, $s_c^2$ and sizes $n_t$,
    $n_c$ (treatment and control), the statistic is the difference measured in
    standard errors:

    $$
    t_{stat} = \frac{\bar{x}_t - \bar{x}_c}{SE}, \qquad
    SE = \sqrt{\frac{s_t^2}{n_t} + \frac{s_c^2}{n_c}}
    $$

    It is compared with a t distribution whose degrees of freedom are
    (Welch-Satterthwaite):

    $$
    \nu = \frac{\left(s_t^2 / n_t + s_c^2 / n_c\right)^2}
    {\frac{(s_t^2 / n_t)^2}{n_t - 1} + \frac{(s_c^2 / n_c)^2}{n_c - 1}}
    $$

    The fewer the degrees of freedom, the wider the tails and the larger the
    p-value. With many observations it is practically a normal distribution.

    The effect size is Cohen's $d$, the difference measured in standard deviations.
    Unlike $t_{stat}$, it does not grow with the sample size:

    $$
    d = \frac{\bar{x}_t - \bar{x}_c}{s_p}, \qquad
    s_p^2 = \frac{(n_t - 1) \, s_t^2 + (n_c - 1) \, s_c^2}{n_t + n_c - 2}
    $$

    Note that $s_p$ is the `pooled_sd` in the code.

    Parameters
    ----------
    xt, xc : np.ndarray
        Treatment and control values, without missing values.
    confidence_level : float
        Level of the confidence interval, e.g. 0.90.
    alternative : str
        Direction of the test: "larger", "smaller" or "two-sided", see ``p_value``.

    Returns
    -------
    dict
        Mean, variance and size of each group (``mean_t``, ``mean_c``, ``var_t``,
        ``var_c``, ``n_t``, ``n_c``), the difference ``diff`` with its ``ci_lower``
        and ``ci_upper``, ``se`` ($SE$), ``dof`` ($\nu$), ``t`` ($t_{stat}$), the
        p-value ``p`` and ``d``.
    """
    nt, nc = len(xt), len(xc)
    if nt < 2 or nc < 2:
        raise ValueError("Each group needs at least two observations")
    if np.isnan(xt).any() or np.isnan(xc).any():
        raise ValueError("The metric cannot have missing values")
    mt, mc = xt.mean(), xc.mean()
    vt, vc = xt.var(ddof=1), xc.var(ddof=1)
    se = np.sqrt(vt / nt + vc / nc)
    dof = (
        (vt / nt + vc / nc) ** 2
        / ((vt / nt) ** 2 / (nt - 1) + (vc / nc) ** 2 / (nc - 1))
        if se > 0
        else nt + nc - 2
    )
    diff = mt - mc
    t_stat = diff / se if se > 0 else 0.0
    ci_lower, ci_upper = confidence_interval(
        diff, se, dof, confidence_level, alternative
    )
    pooled_sd = np.sqrt(((nt - 1) * vt + (nc - 1) * vc) / (nt + nc - 2))
    return {
        "mean_t": float(mt),
        "mean_c": float(mc),
        "var_t": float(vt),
        "var_c": float(vc),
        "n_t": nt,
        "n_c": nc,
        "diff": float(diff),
        "se": float(se),
        "dof": float(dof),
        "t": float(t_stat),
        "p": p_value(t_stat, dof, alternative),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "d": float(diff / pooled_sd) if pooled_sd > 0 else 0.0,
    }


def format_welch_result(
    welch_output: dict[str, float], confidence_level: float, alternative: Alternative
) -> dict[str, float]:
    """
    Turn the output of ``welch`` into the result shown to the user: public key
    names plus the relative difference and its confidence interval.

    This function exists because welch is also used where these names would be
    wrong:

    - Magnitude part of `t_test_delta_lognormal`: it receives logs, so its
      mean_c is a mean of logs, not a control mean the user would recognise.
      There, the result is converted with exp afterwards.
    - DiD tests: they receive changes (post - pre), and report did_estimates
      instead of mean_differences.

    `welch` does the statistics on whatever it's given, and `format_welch_result`
    presents them when the values are the metric itself. That happens in two
    places, `t_test` and the overall result of `t_test_delta_lognormal`.
    """
    return {
        "control_mean": welch_output["mean_c"],
        "feature_mean": welch_output["mean_t"],
        "mean_differences": welch_output["diff"],
        "ci_lower": welch_output["ci_lower"],
        "ci_upper": welch_output["ci_upper"],
        **_relative(welch_output, confidence_level, alternative),
        "t_statistics": welch_output["t"],
        "p_values": welch_output["p"],
        "effect_sizes": welch_output["d"],
        "n_control": welch_output["n_c"],
        "n_feature": welch_output["n_t"],
    }


def p_value(t_stat: float, dof: float, alternative: Alternative) -> float:
    r"""
    Probability of a statistic at least as extreme as $t_{stat}$ if the treatment
    had no effect.

    With $T$ following a t distribution with $\nu$ degrees of freedom,
    ``alternative`` decides what "extreme" means:

    - ``"larger"``: $P(T \ge t_{stat})$. Is the treatment above the control? For
      metrics we want to increase, e.g. click-through rate.
    - ``"smaller"``: $P(T \le t_{stat})$. Is the treatment below the control? For
      metrics we want to reduce, e.g. churn.
    - ``"two-sided"``: $2 \, P(T \ge |t_{stat}|)$. Is it different, in either
      direction? The distribution is symmetric, so one tail is doubled.

    Parameters
    ----------
    t_stat : float
        The statistic, $t_{stat}$.
    dof : float
        Degrees of freedom, $\nu$. Use ``np.inf`` for a z-test (normal distribution).
    alternative : str
        Direction of the test: "larger", "smaller" or "two-sided".

    Returns
    -------
    float
        The p-value.
    """
    if alternative == "two-sided":
        return float(2 * stats.t.sf(abs(t_stat), dof))
    if alternative == "larger":
        return float(stats.t.sf(t_stat, dof))
    if alternative == "smaller":
        return float(stats.t.cdf(t_stat, dof))
    raise ValueError("alternative must be 'two-sided', 'larger' or 'smaller'")


def confidence_interval(
    estimate: float,
    se: float,
    dof: float,
    confidence_level: float,
    alternative: Alternative,
) -> tuple[float, float]:
    r"""
    Range of true effects that the test cannot rule out, given the estimated one.

    With $\hat{\delta}$ the estimate, $\gamma$ the confidence level and $t_{q}$ the
    value that leaves a fraction $q$ of the t distribution to its left:

    - ``"two-sided"``: $\hat{\delta} \pm t_{(1 + \gamma) / 2} \, SE$. The error
      $1 - \gamma$ is split between both sides.
    - ``"larger"``: from $\hat{\delta} - t_{\gamma} \, SE$ to $\infty$.
    - ``"smaller"``: from $-\infty$ to $\hat{\delta} + t_{\gamma} \, SE$.

    The infinity does not mean that the effect could be enormous. A one-sided test
    puts all the error on one side, so it only answers "at least how much?"
    (``"larger"``) or "at most how much?" (``"smaller"``), never both.

    For the same ``se``, the interval excludes 0 exactly when the p-value is below
    $1 - \gamma$.

    Parameters
    ----------
    estimate : float
        Estimated effect, $\hat{\delta}$.
    se : float
        Its standard error, $SE$.
    dof : float
        Degrees of freedom. Use ``np.inf`` for a normal distribution.
    confidence_level : float
        $\gamma$, e.g. 0.90.
    alternative : str
        Direction of the test: "larger", "smaller" or "two-sided".

    Returns
    -------
    tuple[float, float]
        Lower and upper limits.
    """
    if alternative == "two-sided":
        margin = stats.t.ppf((1 + confidence_level) / 2, dof) * se
        return float(estimate - margin), float(estimate + margin)
    margin = stats.t.ppf(confidence_level, dof) * se
    if alternative == "larger":
        return float(estimate - margin), float("inf")
    return float("-inf"), float(estimate + margin)


def resolve_groups(
    df: pd.DataFrame, group_col: str, reference_group: str | None
) -> tuple:
    """
    Resolve the groups from a DataFrame and a reference group.
    """
    groups = sorted(df[group_col].unique())
    if reference_group is None:
        reference_group = "control" if "control" in groups else groups[0]
    if reference_group not in groups:
        raise ValueError(
            f"reference_group '{reference_group}' not found in groups: {groups}"
        )
    return reference_group, [g for g in groups if g != reference_group]


def _relative(
    welch_output: dict[str, float], confidence_level: float, alternative: Alternative
) -> dict[str, float]:
    r"""
    Relative difference between the two means, with its confidence interval.

    *Private function*: it is called by ``format_welch_result`` and is not meant to
    be used directly. It is documented because it is behind every
    ``relative_difference`` returned by the t-tests.

    $$
    \text{relative difference} = \frac{\bar{x}_t - \bar{x}_c}{|\bar{x}_c|}
    $$

    With a positive control mean this is $R - 1$, where $R = \bar{x}_t / \bar{x}_c$.
    The absolute value keeps the sign of the difference when the control mean is
    negative, e.g. losses: going from -10 to -9 is +10%.

    Dividing the interval of $\bar{x}_t - \bar{x}_c$ by $|\bar{x}_c|$ would treat the
    control mean as if it were known exactly, when it is also an estimate. The
    delta method accounts for both: it approximates the ratio by a straight line
    around the estimated means, and then the variances of the two means add up,
    with that of the control multiplied by $R^2$:

    $$
    SE_R = \frac{1}{|\bar{x}_c|}
    \sqrt{\frac{s_t^2}{n_t} + R^2 \, \frac{s_c^2}{n_c}}
    $$

    The interval is that of ``confidence_interval`` for the relative difference with
    $SE_R$ and the degrees of freedom of ``welch``. The approximation is good when
    the control mean is many standard errors away from 0. Otherwise it could be
    almost 0, and dividing by it makes the ratio unstable.

    Parameters
    ----------
    welch_output : dict
        Output of ``welch``.
    confidence_level : float
        Level of the confidence interval, e.g. 0.90.
    alternative : str
        Direction of the test: "larger", "smaller" or "two-sided".

    Returns
    -------
    dict
        ``relative_difference``, ``relative_ci_lower`` and ``relative_ci_upper``. If
        the control mean is 0 the ratio does not exist, and they are ``inf``,
        ``nan`` and ``nan``.
    """
    mt, mc = welch_output["mean_t"], welch_output["mean_c"]
    if mc == 0:
        return {
            "relative_difference": float("inf"),
            "relative_ci_lower": float("nan"),
            "relative_ci_upper": float("nan"),
        }
    relative_difference = welch_output["diff"] / abs(mc)
    ratio = mt / mc
    var_mean_t = welch_output["var_t"] / welch_output["n_t"]
    var_mean_c = welch_output["var_c"] / welch_output["n_c"]
    se = np.sqrt(var_mean_t + ratio**2 * var_mean_c) / abs(mc)
    ci_lower, ci_upper = confidence_interval(
        relative_difference, se, welch_output["dof"], confidence_level, alternative
    )
    return {
        "relative_difference": float(relative_difference),
        "relative_ci_lower": ci_lower,
        "relative_ci_upper": ci_upper,
    }
