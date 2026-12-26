from typing import Any, Literal

import numpy as np
import pandas as pd

from ab_bsf.frequentist.metrics.helpers import (
    Alternative,
    confidence_interval,
    format_welch_result,
    p_value,
    resolve_groups,
    welch,
)
from ab_bsf.frequentist.metrics.preprocessing import cuped_adjustment, winsorize

__all__ = [
    "t_test",
    "t_test_delta_lognormal",
    "t_test_did",
    "t_test_did_log",
]

Results = dict[str, dict[str, Any]]  # mostly floats; t_test_delta_lognormal adds str


def _winsorize_cols(dfc, cols, method, group_col, lower, upper):
    if lower > 0.0 or upper < 1.0:
        for col in cols:
            dfc[col] = winsorize(dfc, col, method, group_col, lower, upper)
    return dfc


def t_test(
    df: pd.DataFrame,
    target_col: str = "conversion",
    group_col: str = "group",
    reference_group: str | None = None,
    agg_col: str | None = None,
    covariate_col: str | None = None,
    confidence_level: float = 0.90,
    alternative: Alternative = "larger",
    winsorization_method: Literal["pooled", "group"] = "pooled",
    winsorize_lower: float = 0.0,
    winsorize_upper: float = 1.0,
) -> Results:
    """
    Welch t-test on a binary or continuous metric.

    For details on CUPED or winsorization, see the documentation of the
    preprocessing module.

    For details on the Welch t-test, see the documentation of the helpers
    module.

    Parameters
    ----------
    df: pd.DataFrame
        The DataFrame to test.
    target_col: str
        The column to test.
    group_col: str
        The column to group by.
    reference_group: str, optional
        The reference group to compare against.
    agg_col : str, optional
        Column to average over before testing (e.g. "user_id" so
        each user counts once, or a day column to test daily means).
    covariate_col : str, optional
        Pre-experiment covariate; if given, CUPED is applied first.
    confidence_level: float, default 0.90
        The confidence level for the test.
    alternative : str, default "larger"
        "larger", "smaller" or "two-sided". "larger" tests whether the treatment is
        above the control, so a drop is never significant. Use it for metrics we want
        to increase, e.g. click-through rate, and "smaller" for those we want to
        reduce, e.g. churn. The confidence intervals follow it: "larger" has no upper
        limit (``inf``) and "smaller" no lower limit (``-inf``).
    winsorization_method : {"pooled", "group"}, default "pooled"
        "pooled" computes one pair of caps on all groups together, so every
        group gets the same rule; "group" computes caps within each group.
    winsorize_lower : float, default 0.0
        Quantile in [0, 1] below which ``target_col`` is capped.
    winsorize_upper : float, default 1.0
        Quantile in [0, 1] above which ``target_col`` is capped. The defaults
        (0, 1) leave the data unchanged. Capping runs before CUPED and
        aggregation.

    Returns
    -------
    t_test_results: Results
        The output of the Welch t-test (`format_welch_result`) for each comparison.

    Examples
    --------
    >>> from ab_bsf.datasets import make_conversion_data
    >>> df = make_conversion_data()  # one row per user: day, group and conversion
    >>> result = t_test(df, "conversion")["treatment_vs_control"]
    >>> round(result["relative_difference"], 3)
    0.07
    >>> round(result["p_values"], 3)
    0.001
    """
    dfc = df.copy()
    dfc = _winsorize_cols(
        dfc,
        [target_col],
        winsorization_method,
        group_col,
        winsorize_lower,
        winsorize_upper,
    )
    if covariate_col is not None:
        dfc[target_col] = cuped_adjustment(dfc, target_col, covariate_col)
    if agg_col is not None:
        dfc = (
            dfc.groupby([agg_col, group_col], observed=True)[target_col]
            .mean()
            .reset_index()
        )

    ref, other_groups = resolve_groups(dfc, group_col, reference_group)
    xc = dfc.loc[dfc[group_col] == ref, target_col].to_numpy(float)
    t_test_results: Results = {}
    for group in other_groups:
        welch_result = welch(
            dfc.loc[dfc[group_col] == group, target_col].to_numpy(float),
            xc,
            confidence_level,
            alternative,
        )
        t_test_results[f"{group}_vs_{ref}"] = format_welch_result(
            welch_result, confidence_level, alternative
        )
    return t_test_results


def t_test_delta_lognormal(
    df: pd.DataFrame,
    target_col: str = "revenue",
    group_col: str = "group",
    reference_group: str | None = None,
    confidence_level: float = 0.90,
    alternative: Alternative = "larger",
    bonferroni_correction: bool = True,
    min_positive: float = 0.0,
    winsorization_method: Literal["pooled", "group"] = "pooled",
    winsorize_lower: float = 0.0,
    winsorize_upper: float = 1.0,
) -> Results:
    r"""
    Two-part test for zero-inflated, lognormal-ish metrics, such as revenue per
    user. It is the analysis side of ``DeltaLognormalFrequentistTest``, which
    explains the model, and mirrors the Bayesian delta-lognormal.

    Two tests
    ---------
    The overall mean is $\theta = c \, m$, the conversion rate times the mean among
    converters, and each part is tested on its own. Subscripts 1 and 2 are control
    and treatment, with $n_c$ and $n_t$ observations:

    1. Conversion (share of values above ``min_positive``): two-proportion z-test,
        with $\bar{c}$ the conversion rate of both groups together,

        $$
        z_{stat} = \frac{c_2 - c_1}{SE_{conv}}, \qquad
        SE_{conv} = \sqrt{\bar{c} (1 - \bar{c})
        \left(\frac{1}{n_c} + \frac{1}{n_t}\right)}
        $$

        The confidence interval uses the variance of each group instead,
        $c_1 (1 - c_1) / n_c + c_2 (1 - c_2) / n_t$, because it does not assume
        that both rates are equal.

    2. Magnitude (among converters): ``welch`` on the log of the values. A
        difference of logs is a ratio of geometric means $G$, so it is reported as

        $$
        \frac{G_2}{G_1} - 1 = e^{\overline{\log x}_2 - \overline{\log x}_1} - 1
        $$

        This equals the lift on the mean, $m_2 / m_1 - 1$, if $\sigma$ is the same
        in both groups, as the design class assumes.

    Decision
    --------

    This section describes the rule behind the `significant_*` and
    `which_significant` outputs

    There is an effect if *either* part is significant, so each one is tested at
    $\alpha / 2$ (Bonferroni), with $\alpha$ = ``1 - confidence_level``. The p-values
    are returned uncorrected: compare them with ``alpha_per_part``.

    The Welch test on the overall mean, the same as ``t_test``, is also returned to
    show the change in $\theta$ (e.g. revenue per user), but it is not used to decide
    whether there is an effect.

    The confidence intervals of the two parts are at ``1 - alpha_per_part`` (95% by
    default), so that they agree with the decision: they exclude 0 when the part is
    significant. For conversion there can be rare borderline exceptions, because its
    interval and its test use different variances. The interval of the overall mean
    is at ``confidence_level``.

    With several treatments, use ``adjust_p_values`` on ``p_values_conversion`` and
    ``p_values_magnitude`` with ``alpha=alpha_per_part``. With
    ``method="bonferroni"`` this matches ``n_variants`` in the design class.

    Parameters
    ----------
    df : pd.DataFrame
        One row per observation, including the zeros.
    target_col : str, default "revenue"
        Column to test. Its values cannot be negative.
    group_col : str, default "group"
        Column with the group of each observation.
    reference_group : str, optional
        Group to compare against. Defaults to "control", or the first group
        alphabetically.
    confidence_level : float, default 0.90
        $1 - \alpha$, for the two parts together. Also the level of the confidence
        interval of the overall mean.
    alternative : str, default "larger"
        Direction of the tests: "larger", "smaller" or "two-sided", see ``p_value``.
        "larger" is for metrics we want to increase, e.g. revenue, and "smaller" for
        those we want to reduce, e.g. refunds. In the design class, use
        ``test_type="one_tail"`` for these two and "two_tail" for "two-sided".
    bonferroni_correction : bool, default True
        Correct for testing two parts, using $\alpha / 2$ for each. Use the same
        value as in the design class.
    min_positive : float, default 0.0
        Values up to this one count as zeros (non-converters), to ignore tiny
        amounts. ``conversion_rate`` in the design class should be measured with the
        same threshold.
    winsorization_method : {"pooled", "group"}, default "pooled"
        "pooled" computes one pair of caps on all groups together, so every
        group gets the same rule; "group" computes caps within each group.
    winsorize_lower : float, default 0.0
        Quantile in [0, 1] below which ``target_col`` is capped.
    winsorize_upper : float, default 1.0
        Quantile in [0, 1] above which ``target_col`` is capped. The defaults
        (0, 1) leave the data unchanged.

    Returns
    -------
    t_test_results: Results
        One entry per comparison, ``"<group>_vs_<reference>"``, with the same keys as
        ``t_test`` for the overall mean, plus:

        - Conversion: ``conversion_control``, ``conversion_feature``,
          ``conversion_difference``, ``conversion_ci_lower``,
          ``conversion_ci_upper``, ``relative_diff_conversion``,
          ``z_statistics_conversion``, ``p_values_conversion``,
          ``n_converters_control`` and ``n_converters_feature``.
        - Magnitude: ``geometric_mean_control``, ``geometric_mean_feature``,
          ``log_mean_difference``, ``relative_diff_magnitude``,
          ``magnitude_ci_lower``, ``magnitude_ci_upper``,
          ``t_statistics_magnitude`` and ``p_values_magnitude``. With fewer than two
          converters in a group there is no test: the p-value is 1 and the
          difference, its interval and the statistic are ``nan``.
        - Decision: ``alpha_per_part``, ``significant_conversion``,
          ``significant_magnitude`` and ``which_significant`` ("both",
          "conversion", "magnitude" or "neither").

    Examples
    --------
    >>> from ab_bsf.datasets import make_revenue_data
    >>> # Converters spend 20% more, but there are not more of them
    >>> df = make_revenue_data(magnitude_lift=0.2)
    >>> result = t_test_delta_lognormal(df, "revenue")["treatment_vs_control"]
    >>> result["which_significant"]
    'magnitude'
    >>> round(result["relative_diff_magnitude"], 3)
    0.215
    """
    dfc = df.copy()
    dfc = _winsorize_cols(
        dfc,
        [target_col],
        winsorization_method,
        group_col,
        winsorize_lower,
        winsorize_upper,
    )
    if (dfc[target_col] < 0).any():
        raise ValueError("t_test_delta_lognormal needs non-negative values")
    alpha = 1 - confidence_level
    alpha_part = alpha / 2 if bonferroni_correction else alpha
    ref, others = resolve_groups(dfc, group_col, reference_group)

    control_values = dfc.loc[dfc[group_col] == ref, target_col].to_numpy(float)
    control_converted = control_values > min_positive

    t_test_results: Results = {}

    for group in others:
        treatment_values = dfc.loc[dfc[group_col] == group, target_col].to_numpy(float)
        treatment_converted = treatment_values > min_positive

        n_treatment, n_control = len(treatment_values), len(control_values)
        treatment_conversion = treatment_converted.mean()
        control_conversion = control_converted.mean()

        # Part 1: conversion
        pool = (treatment_converted.sum() + control_converted.sum()) / (
            n_treatment + n_control
        )
        se_pool = np.sqrt(pool * (1 - pool) * (1 / n_treatment + 1 / n_control))
        z = (
            (treatment_conversion - control_conversion) / se_pool
            if se_pool > 0
            else 0.0
        )
        p_conv = p_value(z, np.inf, alternative)
        se_unp = np.sqrt(
            treatment_conversion * (1 - treatment_conversion) / n_treatment
            + control_conversion * (1 - control_conversion) / n_control
        )
        conv_ci_lower, conv_ci_upper = confidence_interval(
            treatment_conversion - control_conversion,
            se_unp,
            np.inf,
            1 - alpha_part,
            alternative,
        )

        # Part 2: magnitude in log scale
        treatment_log_positives = np.log(treatment_values[treatment_converted])
        control_log_positives = np.log(control_values[control_converted])
        if len(treatment_log_positives) >= 2 and len(control_log_positives) >= 2:
            welch_output = welch(
                treatment_log_positives,
                control_log_positives,
                1 - alpha_part,
                alternative,
            )
            mag = {
                "log_mean_difference": welch_output["diff"],
                "relative_diff_magnitude": float(np.exp(welch_output["diff"]) - 1),
                "magnitude_ci_lower": float(np.exp(welch_output["ci_lower"]) - 1),
                "magnitude_ci_upper": float(np.exp(welch_output["ci_upper"]) - 1),
                "t_statistics_magnitude": welch_output["t"],
                "p_values_magnitude": welch_output["p"],
            }
        else:
            mag = {
                k: float("nan")
                for k in (
                    "log_mean_difference",
                    "relative_diff_magnitude",
                    "magnitude_ci_lower",
                    "magnitude_ci_upper",
                    "t_statistics_magnitude",
                )
            }
            mag["p_values_magnitude"] = 1.0

        overall = welch(treatment_values, control_values, confidence_level, alternative)
        sig_conv = p_conv < alpha_part
        sig_mag = mag["p_values_magnitude"] < alpha_part
        t_test_results[f"{group}_vs_{ref}"] = {
            **format_welch_result(overall, confidence_level, alternative),
            "conversion_control": float(control_conversion),
            "conversion_feature": float(treatment_conversion),
            "conversion_difference": float(treatment_conversion - control_conversion),
            "conversion_ci_lower": conv_ci_lower,
            "conversion_ci_upper": conv_ci_upper,
            "relative_diff_conversion": (
                float(treatment_conversion / control_conversion - 1)
                if control_conversion > 0
                else float("inf")
            ),
            "z_statistics_conversion": float(z),
            "p_values_conversion": p_conv,
            "n_converters_control": int(control_converted.sum()),
            "n_converters_feature": int(treatment_converted.sum()),
            "geometric_mean_control": (
                float(np.exp(control_log_positives.mean()))
                if len(control_log_positives)
                else float("nan")
            ),
            "geometric_mean_feature": (
                float(np.exp(treatment_log_positives.mean()))
                if len(treatment_log_positives)
                else float("nan")
            ),
            **mag,
            "alpha_per_part": alpha_part,
            "significant_conversion": bool(sig_conv),
            "significant_magnitude": bool(sig_mag),
            "which_significant": (
                "both"
                if sig_conv and sig_mag
                else "conversion"
                if sig_conv
                else "magnitude"
                if sig_mag
                else "neither"
            ),
        }
    return t_test_results


# difference-in-differences (same units observed pre and post, which was a real
# problem at PUMP :) )
def _did_core(
    dfc: pd.DataFrame,
    post_col: str,
    pre_col: str,
    group_col: str,
    ref: str,
    others: list[str],
    confidence_level: float,
    alternative: Alternative,
    log_space: bool,
) -> Results:
    """
    Shared by ``t_test_did`` and ``t_test_did_log``, which explain the maths. If
    ``log_space``, the columns are already in logs: it only changes how the results
    are reported.
    """
    cols = [post_col, pre_col]
    c_post, c_pre = dfc.loc[dfc[group_col] == ref, cols].to_numpy(float).T
    t_test_results: Results = {}
    for group in others:
        t_post, t_pre = dfc.loc[dfc[group_col] == group, cols].to_numpy(float).T
        welch_result = welch(
            t_post - t_pre, c_post - c_pre, confidence_level, alternative
        )
        res = {
            "did_estimates": welch_result["diff"],
            "ci_lower": welch_result["ci_lower"],
            "ci_upper": welch_result["ci_upper"],
            "t_statistics": welch_result["t"],
            "p_values": welch_result["p"],
            "effect_sizes": welch_result["d"],
            "post_differences": float(t_post.mean() - c_post.mean()),
            "pre_differences": float(t_pre.mean() - c_pre.mean()),
            "n_control": len(c_post),
            "n_feature": len(t_post),
        }
        means = {
            "control_pre_mean": c_pre.mean(),
            "control_post_mean": c_post.mean(),
            "feature_pre_mean": t_pre.mean(),
            "feature_post_mean": t_post.mean(),
        }
        if log_space:
            res.update(
                {k: float(np.exp(v)) for k, v in means.items()}
            )  # geometric means
            res.update(
                {
                    "relative_did": float(np.exp(welch_result["diff"]) - 1),
                    "relative_ci_lower": float(np.exp(welch_result["ci_lower"]) - 1),
                    "relative_ci_upper": float(np.exp(welch_result["ci_upper"]) - 1),
                }
            )
        else:
            res.update({k: float(v) for k, v in means.items()})
            # abs: a negative one would flip the sign and the limits of the interval
            counterfactual = abs(
                means["feature_pre_mean"]
                + (means["control_post_mean"] - means["control_pre_mean"])
            )
            if counterfactual != 0:
                res.update(
                    {
                        "relative_did": float(welch_result["diff"] / counterfactual),
                        "relative_ci_lower": float(
                            welch_result["ci_lower"] / counterfactual
                        ),
                        "relative_ci_upper": float(
                            welch_result["ci_upper"] / counterfactual
                        ),
                    }
                )
            else:
                res.update(
                    {
                        "relative_did": float("nan"),
                        "relative_ci_lower": float("nan"),
                        "relative_ci_upper": float("nan"),
                    }
                )
        t_test_results[f"{group}_vs_{ref}"] = res
    return t_test_results


def t_test_did(
    df: pd.DataFrame,
    target_col: str,
    target_pre_col: str,
    group_col: str = "group",
    reference_group: str | None = None,
    confidence_level: float = 0.90,
    alternative: Alternative = "larger",
    winsorization_method: Literal["pooled", "group"] = "pooled",
    winsorize_lower: float = 0.0,
    winsorize_upper: float = 1.0,
) -> Results:
    r"""
    Difference-in-differences (DiD): did the treatment change more than the control
    between the two periods? For units, e.g. users, observed before and after.

    With $y_{i,pre}$ and $y_{i,post}$ the values of unit $i$, the test is ``welch``
    on its change, $\Delta_i = y_{i,post} - y_{i,pre}$:

    $$
    DiD = \bar{\Delta}_t - \bar{\Delta}_c
    = (\bar{y}_{t,post} - \bar{y}_{t,pre}) - (\bar{y}_{c,post} - \bar{y}_{c,pre})
    $$

    Differences between the groups that were already there before cancel out. What
    remains is the effect of the treatment if, without it, both groups would have
    changed by the same amount (parallel trends).

    Relative effect
    ---------------
    The DiD divided by the counterfactual $y_{cf}$, the mean that the treatment
    group would have had after, without the treatment:

    $$
    \frac{DiD}{|y_{cf}|}, \qquad
    y_{cf} = \bar{y}_{t,pre} + (\bar{y}_{c,post} - \bar{y}_{c,pre})
    $$

    The absolute value keeps the sign of the DiD when the metric is negative, e.g.
    losses. The interval is that of the DiD divided by the same value, as if
    $y_{cf}$ were known exactly.

    Parameters
    ----------
    df : pd.DataFrame
        One row per unit (e.g. user), with its values in both periods.
    target_col : str
        Column with the metric after the treatment started.
    target_pre_col : str
        Column with the same metric before.
    group_col : str, default "group"
        Column with the group of each unit.
    reference_group : str, optional
        Group to compare against. Defaults to "control", or the first group
        alphabetically.
    confidence_level : float, default 0.90
        Level of the confidence intervals.
    alternative : str, default "larger"
        Direction of the test: "larger", "smaller" or "two-sided", see ``p_value``.
        "larger" is for metrics we want to increase, e.g. revenue, and "smaller" for
        those we want to reduce, e.g. support tickets.
    winsorization_method : {"pooled", "group"}, default "pooled"
        "pooled" computes one pair of caps on all groups together, so every
        group gets the same rule; "group" computes caps within each group.
    winsorize_lower : float, default 0.0
        Quantile in [0, 1] below which each column is capped, before computing the
        changes.
    winsorize_upper : float, default 1.0
        Quantile in [0, 1] above which each column is capped. The defaults (0, 1)
        leave the data unchanged.

    Returns
    -------
    t_test_results: Results
        One entry per comparison, ``"<group>_vs_<reference>"``, with:

        - Test: ``did_estimates``, ``ci_lower``, ``ci_upper``, ``t_statistics``,
          ``p_values`` and ``effect_sizes`` (Cohen's $d$ of the changes).
        - Relative effect: ``relative_did``, ``relative_ci_lower`` and
          ``relative_ci_upper``, ``nan`` if $y_{cf}$ is 0.
        - Treatment minus control in each period: ``post_differences`` and
          ``pre_differences``. The DiD is the first minus the second.
        - Means: ``control_pre_mean``, ``control_post_mean``, ``feature_pre_mean``
          and ``feature_post_mean``.
        - Sizes: ``n_control`` and ``n_feature``.

    Examples
    --------
    >>> from ab_bsf.datasets import make_did_data
    >>> # Both groups grow by 5, and the treatment adds 3
    >>> df = make_did_data(common_trend=5, effect=3)
    >>> result = t_test_did(df, "post", "pre")["treatment_vs_control"]
    >>> round(result["did_estimates"], 2)
    2.71
    >>> round(result["relative_did"], 3)
    0.047
    """
    dfc = _winsorize_cols(
        df.copy(),
        [target_col, target_pre_col],
        winsorization_method,
        group_col,
        winsorize_lower,
        winsorize_upper,
    )
    ref, others = resolve_groups(dfc, group_col, reference_group)
    t_test_results = _did_core(
        dfc,
        target_col,
        target_pre_col,
        group_col,
        ref,
        others,
        confidence_level,
        alternative,
        False,
    )
    return t_test_results


def t_test_did_log(
    df: pd.DataFrame,
    target_col: str,
    target_pre_col: str,
    group_col: str = "group",
    reference_group: str | None = None,
    confidence_level: float = 0.90,
    alternative: Alternative = "larger",
    winsorization_method: Literal["pooled", "group"] = "pooled",
    winsorize_lower: float = 0.0,
    winsorize_upper: float = 1.0,
) -> Results:
    r"""
    ``t_test_did`` on the log of the values, for positive and skewed metrics, e.g.
    revenue among buyers, or when the groups are expected to change by the same
    *percentage* rather than by the same amount.

    The change of each unit is now a ratio, $\Delta_i = \log(y_{i,post} / y_{i,pre})$,
    and the test is ``welch`` on it:

    $$
    DiD = \bar{\Delta}_t - \bar{\Delta}_c
    $$

    Relative effect
    ---------------
    A mean of logs is the log of a geometric mean $G$, so the DiD is converted into a
    relative effect with the exponential:

    $$
    e^{DiD} - 1 = \frac{G_{t,post} / G_{t,pre}}{G_{c,post} / G_{c,pre}} - 1
    $$

    For example, 0.10 means that the treatment grew 10% more than the control. It is
    an effect on the geometric mean, which is less affected by a few very large
    values than the mean. If the metric is lognormal, it is the median. The limits
    of the interval are converted in the same way.

    Parameters
    ----------
    df : pd.DataFrame
        One row per unit (e.g. user), with its values in both periods.
    target_col : str
        Column with the metric after the treatment started. Its values must be positive.
    target_pre_col : str
        Column with the same metric before. Its values must be positive.
    group_col : str, default "group"
        Column with the group of each unit.
    reference_group : str, optional
        Group to compare against. Defaults to "control", or the first group
        alphabetically.
    confidence_level : float, default 0.90
        Level of the confidence intervals.
    alternative : str, default "larger"
        Direction of the test: "larger", "smaller" or "two-sided", see ``p_value``.
        "larger" is for metrics we want to increase, e.g. revenue, and "smaller" for
        those we want to reduce, e.g. support tickets.
    winsorization_method : {"pooled", "group"}, default "pooled"
        "pooled" computes one pair of caps on all groups together, so every
        group gets the same rule; "group" computes caps within each group.
    winsorize_lower : float, default 0.0
        Quantile in [0, 1] below which each column is capped, before computing the
        logs.
    winsorize_upper : float, default 1.0
        Quantile in [0, 1] above which each column is capped. The defaults (0, 1)
        leave the data unchanged.

    Returns
    -------
    dict
        One entry per comparison, with the same keys as ``t_test_did``.
        ``relative_did`` and its interval are the relative effect above, and the
        means are geometric means in the original units. ``did_estimates``, its
        interval, ``post_differences`` and ``pre_differences`` stay in logs.

    Examples
    --------
    >>> from ab_bsf.datasets import make_did_data
    >>> df = make_did_data(common_trend=5, effect=3)
    >>> result = t_test_did_log(df, "post", "pre")["treatment_vs_control"]
    >>> round(result["relative_did"], 3)
    0.044
    """
    dfc = _winsorize_cols(
        df.copy(),
        [target_col, target_pre_col],
        winsorization_method,
        group_col,
        winsorize_lower,
        winsorize_upper,
    )
    if (dfc[target_col] <= 0).any() or (dfc[target_pre_col] <= 0).any():
        raise ValueError(
            "t_test_did_log requires strictly positive values in both columns; "
            "filter them or use t_test_did on the raw scale."
        )
    cols = [target_col, target_pre_col]
    dfc[cols] = np.log(dfc[cols])
    ref, others = resolve_groups(dfc, group_col, reference_group)
    return _did_core(
        dfc,
        target_col,
        target_pre_col,
        group_col,
        ref,
        others,
        confidence_level,
        alternative,
        True,
    )
