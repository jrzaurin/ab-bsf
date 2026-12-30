import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from ab_bsf.frequentist.metrics.helpers import (
    Alternative,
    confidence_interval,
    p_value,
    resolve_groups,
)

__all__ = [
    "fixed_effects_linear_regression",
    "fixed_effects_logistic_regression",
    "mixed_effects_linear_regression",
    "summarise_treatment_effects",
]


def _group_term(group_col: str, reference: str) -> str:
    return f"C({group_col}, Treatment({reference!r}))"


def _check_missing_in_columns(df: pd.DataFrame, *columns: str | None) -> None:
    """Without this, the formula drops the rows with missing values silently."""
    for column in columns:
        if column is not None and df[column].isna().any():
            raise ValueError(f"'{column}' cannot have missing values")


def _groups_as_text(
    df: pd.DataFrame, group_col: str, reference_group: str | None
) -> tuple[pd.DataFrame, str]:
    """The formula needs text: it does not find a reference such as 0 or False."""
    # Before converting: as text, "10" goes before "9" and the reference could change
    reference, _ = resolve_groups(df, group_col, reference_group)
    return df.assign(**{group_col: df[group_col].astype(str)}), str(reference)


def fixed_effects_linear_regression(
    df: pd.DataFrame,
    temporal_col: str = "time_int",
    metric_col: str = "revenue",
    group_col: str = "group",
    reference_group: str | None = None,
    cluster_col: str | None = None,
):
    r"""
    Effect of the treatment on the mean of the metric, comparing the groups within
    each time unit, e.g. each day.

    For observation $i$, in group $g_i$ and time unit $t_i$, the model is:

    $$
    y_i = \alpha + \tau_{g_i} + \gamma_{t_i} + \varepsilon_i
    $$

    - $\alpha$: mean of the control in the first time unit.
    - $\tau_g$: effect of treatment $g$, the one we want. It is 0 for the control.
    - $\gamma_t$: difference between time unit $t$ and the first one, e.g. more sales
      at weekends. These are the *fixed effects*: one parameter per time unit,
      estimated only with its own data.
    - $\varepsilon_i$: what is left, the noise.

    With one treatment, the estimate is the average of the differences between
    groups in each time unit, with more weight for those with more data:

    $$
    \hat{\tau} = \frac{\sum_t w_t \, (\bar{y}_{t, treatment} - \bar{y}_{t, control})}
    {\sum_t w_t}, \qquad
    w_t = \frac{n_{t, treatment} \; n_{t, control}}{n_{t, treatment} + n_{t, control}}
    $$

    When to use it
    --------------
    - The metric changes a lot between time units, e.g. people spend more at weekends:
      those changes are no longer noise, so the effect is estimated with more
      precision than in ``t_test``.
    - The share of users in each group changes during the experiment, e.g. the
      treatment starts with 10% of the traffic and ends with 50%. ``t_test`` would
      mix the effect of the treatment with that of the days.

    It works best with few time units and plenty of data in each. With many of uneven
    size, see ``mixed_effects_linear_regression``.

    Parameters
    ----------
    df : pd.DataFrame
        One row per observation, e.g. the output of ``prepare_data_for_analysis``.
        The columns used cannot have missing values.
    temporal_col : str, default "time_int"
        Column with the time unit.
    metric_col : str, default "revenue"
        Column with the metric. It can be 0/1, e.g. conversion: the effect is then
        the difference between the conversion rates.
    group_col : str, default "group"
        Column with the group of each observation.
    reference_group : str, optional
        Group to compare against. Defaults to "control", or the first group
        alphabetically.
    cluster_col : str, optional
        Column that identifies the rows that are not independent. Use the user
        column if users appear in several rows, e.g. on several days.

    Returns
    -------
    regression_result : RegressionResultsWrapper
        The fitted ``statsmodels`` model. Use ``summarise_treatment_effects`` to get
        the effect of each treatment.

    Examples
    --------
    Conversion of users who appear only once, so ``cluster_col`` is not needed. The
    treatment converts 0.8 percentage points more:

    >>> from ab_bsf.datasets import make_conversion_data
    >>> df = make_conversion_data(n_days=14, users_per_day=2000, seed=6)
    >>> result = fixed_effects_linear_regression(
    ...     df, temporal_col="day", metric_col="conversion"
    ... )
    >>> effect = summarise_treatment_effects(result)["treatment"]
    >>> round(effect["estimate"], 3), round(effect["p_value"], 3)
    (0.008, 0.003)
    """
    _check_missing_in_columns(df, metric_col, temporal_col, group_col, cluster_col)
    df, ref = _groups_as_text(df, group_col, reference_group)
    formula = f"{metric_col} ~ {_group_term(group_col, ref)} + C({temporal_col})"
    model = smf.ols(formula, data=df)
    if cluster_col is not None:
        regression_result = model.fit(
            cov_type="cluster", cov_kwds={"groups": df[cluster_col]}
        )
    else:
        # each group has its own variance
        regression_result = model.fit(cov_type="HC1")
    return regression_result


def fixed_effects_logistic_regression(
    df: pd.DataFrame,
    temporal_col: str = "time_int",
    metric_col: str = "conversion",
    group_col: str = "group",
    reference_group: str | None = None,
    cluster_col: str | None = None,
):
    r"""
    Effect of the treatment on a 0/1 metric, e.g. conversion, comparing the groups
    within each time unit. It is ``fixed_effects_linear_regression`` for the odds of
    converting instead of the conversion rate.

    For observation $i$, in group $g_i$ and time unit $t_i$, with probability of
    converting $p_i$, the model is:

    $$
    \log \frac{p_i}{1 - p_i} = \alpha + \tau_{g_i} + \gamma_{t_i}
    $$

    - $p_i / (1 - p_i)$: the odds, e.g. $0.12 / 0.88 = 0.136$ for a conversion of 12%.
    - $\alpha$: log odds of the control in the first time unit.
    - $\tau_g$: effect of treatment $g$, the one we want. It is 0 for the control.
    - $\gamma_t$: difference between time unit $t$ and the first one (*fixed effects*).

    Odds ratio
    ----------
    The effect $\tau$ is a difference of log odds, so its exponential is the ratio
    between the odds of the treatment and those of the control:

    $$
    e^{\tau} = \frac{p_{treatment} / (1 - p_{treatment})}
    {p_{control} / (1 - p_{control})}
    $$

    1 means no effect. It is *not* the ratio between the conversion rates: with a
    control at 12%, an odds ratio of 1.10 is a conversion of 13%, i.e. +8.7%, not
    +10%. They are similar only when the conversion is low. If you want the effect in
    percentage points, use ``fixed_effects_linear_regression``.

    When to use it
    --------------
    - The metric is 0/1. After ``prepare_data_for_analysis`` with "sum" it can be
      larger than 1, e.g. a user who converts twice on the same day. Turn everything
      above 0 into 1 first: ``df[metric_col] = (df[metric_col] > 0).astype(int)``.
    - If users appear in several rows, use ``cluster_col``. Otherwise there are many
      more false positives.
    - There is plenty of data in each time unit. With little data the effect tends to
      be exaggerated: use ``mixed_effects_linear_regression`` instead, which explains
      why there is no mixed logistic regression.

    Parameters
    ----------
    df : pd.DataFrame
        One row per observation, e.g. the output of ``prepare_data_for_analysis``.
        The columns used cannot have missing values.
    temporal_col : str, default "time_int"
        Column with the time unit.
    metric_col : str, default "conversion"
        Column with the metric. Values other than 0 and 1 raise an error.
    group_col : str, default "group"
        Column with the group of each observation.
    reference_group : str, optional
        Group to compare against. Defaults to "control", or the first group
        alphabetically.
    cluster_col : str, optional
        Column that identifies the rows that are not independent, usually the user.
        See ``fixed_effects_linear_regression``.

    Returns
    -------
    regression_result : GLMResultsWrapper
        The fitted ``statsmodels`` model. Use ``summarise_treatment_effects`` to get
        the effect of each treatment, with its odds ratio.

    Examples
    --------
    The odds of converting are 7.2% higher with the treatment:

    >>> from ab_bsf.datasets import make_conversion_data
    >>> df = make_conversion_data(n_days=14, users_per_day=2000, seed=6)
    >>> result = fixed_effects_logistic_regression(df, temporal_col="day")
    >>> effect = summarise_treatment_effects(result)["treatment"]
    >>> round(effect["estimate"], 3), round(effect["odds_ratio"], 3)
    (0.07, 1.072)
    """
    _check_missing_in_columns(df, metric_col, temporal_col, group_col, cluster_col)
    if not df[metric_col].isin([0, 1]).all():
        raise ValueError(f"'{metric_col}' must be 0 or 1, without missing values")
    # The formula would read True/False as two categories and flip the effect
    df = df.assign(**{metric_col: df[metric_col].astype(int)})
    df, ref = _groups_as_text(df, group_col, reference_group)
    formula = f"{metric_col} ~ {_group_term(group_col, ref)} + C({temporal_col})"
    model = smf.glm(formula, data=df, family=sm.families.Binomial())
    if cluster_col is not None:
        regression_result = model.fit(
            cov_type="cluster", cov_kwds={"groups": df[cluster_col]}
        )
    else:
        regression_result = model.fit()
    return regression_result


def mixed_effects_linear_regression(
    df: pd.DataFrame,
    temporal_col: str = "time_int",
    metric_col: str = "revenue",
    group_col: str = "group",
    reference_group: str | None = None,
):
    r"""
    Effect of the treatment on the mean of the metric, like
    ``fixed_effects_linear_regression``, for experiments with many time units and
    little data in some of them.

    For observation $i$, in group $g_i$ and time unit $t_i$, the model is:

    $$
    y_i = \alpha + \tau_{g_i} + u_{t_i} + \varepsilon_i, \qquad
    u_t \sim N(0, \sigma_u^2), \qquad \varepsilon_i \sim N(0, \sigma^2)
    $$

    - $\alpha$: mean of the control in an average time unit.
    - $\tau_g$: effect of treatment $g$, the one we want. It is 0 for the control.
    - $u_t$: difference between time unit $t$ and the average one. These are the
      *random effects*: instead of one free parameter per time unit, they all come
      from the same normal distribution, and only its variance $\sigma_u^2$ is
      estimated.
    - $\varepsilon_i$: what is left, the noise.

    It is called *mixed* because it has both fixed ($\alpha$, $\tau_g$) and random
    ($u_t$) effects. It is fitted by restricted maximum likelihood (REML).

    Shrinkage
    ---------
    The estimate of each $u_t$ is pulled towards 0, the average time unit. With
    $n_t$ observations and $\bar{r}_t$ the mean of $y_i - \hat{\alpha} -
    \hat{\tau}_{g_i}$ in time unit $t$:

    $$
    \hat{u}_t = \frac{\sigma_u^2}{\sigma_u^2 + \sigma^2 / n_t} \; \bar{r}_t
    $$

    With plenty of data the fraction is close to 1 and the result is practically that
    of the fixed effects. With little data it is close to 0: a day with 3 users is
    not trusted much.

    When to use it
    --------------
    - Many time units, some with little data: the effect is estimated with more
      precision than with fixed effects.
    - The traffic split is the same in every time unit, e.g. always 50/50. If the
      treatment gets 10% of the users on quiet days and 50% on busy ones, its mean is
      higher just because of the days. With little data per day, this function only
      corrects part of that. Use ``fixed_effects_linear_regression`` in that case.
    - Each user appears in one row. This function has no ``cluster_col``, so with
      repeated users there are many more false positives. Use
      ``fixed_effects_linear_regression`` with ``cluster_col`` in that case.

    With 0/1 metrics, ``statsmodels`` usually warns that "The MLE may be on the
    boundary of the parameter space". It does so when $\sigma_u^2$ is below 0.01,
    which is normal for a conversion rate, so it can be ignored in that case.

    Why there is no logistic version
    --------------------------------
    For 0/1 metrics, this function is enough: the effect is the difference between
    the conversion rates, which is also easier to explain than an odds ratio. In our
    simulations of conversion with 1 to 9 users per day, it kept the false positives
    at the expected level.

    A mixed logistic regression would give the odds ratio. It is not included because
    this function also works for conversion, and with plenty of data per time unit
    ``fixed_effects_logistic_regression`` gives the odds ratio.

    Parameters
    ----------
    df : pd.DataFrame
        One row per user. The columns used cannot have missing values.
    temporal_col : str, default "time_int"
        Column with the time unit.
    metric_col : str, default "revenue"
        Column with the metric. It can be 0/1, e.g. conversion: the effect is then
        the difference between the conversion rates.
    group_col : str, default "group"
        Column with the group of each observation.
    reference_group : str, optional
        Group to compare against. Defaults to "control", or the first group
        alphabetically.

    Returns
    -------
    regression_result : MixedLMResultsWrapper
        The fitted ``statsmodels`` model. Use ``summarise_treatment_effects`` to get
        the effect of each treatment.

    Examples
    --------
    The same data as in ``fixed_effects_linear_regression``. There are 4000 users per
    day, so the result is the same:

    >>> from ab_bsf.datasets import make_conversion_data
    >>> df = make_conversion_data(n_days=14, users_per_day=2000, seed=6)
    >>> result = mixed_effects_linear_regression(
    ...     df, temporal_col="day", metric_col="conversion"
    ... )
    >>> effect = summarise_treatment_effects(result)["treatment"]
    >>> round(effect["estimate"], 3), round(effect["p_value"], 3)
    (0.008, 0.003)
    """
    _check_missing_in_columns(df, metric_col, temporal_col, group_col)
    df, ref = _groups_as_text(df, group_col, reference_group)
    model = smf.mixedlm(
        f"{metric_col} ~ {_group_term(group_col, ref)}", df, groups=df[temporal_col]
    )
    # The default optimizer chain (bfgs, then lbfgs restarted from bfgs's failed
    # endpoint) can stall at a wrong, inflated bucket variance and still report
    # convergence. lbfgs from the default start finds the right optimum.
    regression_result = model.fit(reml=True, method="lbfgs")
    return regression_result


def summarise_treatment_effects(
    result,
    group_col: str = "group",
    confidence_level: float = 0.90,
    alternative: Alternative = "larger",
) -> dict[str, dict[str, float]]:
    r"""
    Get the effect of each treatment from the output of any of the regressions.

    Why it is here
    --------------
    The regressions return the ``statsmodels`` object as it is, so nothing is lost:
    you can still call ``result.summary()`` or check the residuals. But for an A/B
    test that object is not practical:

    - It mixes the effect of the treatment with the parameters of the model that we
      do not need, e.g. one per day.
    - The effect has a name such as ``C(group, Treatment('control'))[T.treatment]``.
    - Its p-values and intervals are always two-sided, while the tests in this library
      are one-sided by default.

    This function keeps only the effects, with the name of each group, and computes
    their p-values and intervals in the same way as the t-tests.

    How it is computed
    ------------------
    With $\hat{\tau}$ the estimated effect and $SE$ its standard error, both taken from
    the regression, the statistic is:

    $$
    z_{stat} = \frac{\hat{\tau}}{SE}
    $$

    It is compared with a normal distribution, because regressions are used with many
    observations. ``p_value`` and ``confidence_interval`` do the rest, following
    ``alternative``. For example, with ``"larger"`` and confidence level $\gamma$:

    $$
    p = P(Z \ge z_{stat}), \qquad
    \text{interval} = \left[\hat{\tau} - z_{\gamma} \, SE, \; \infty\right)
    $$

    where $Z \sim N(0, 1)$ and $z_{\gamma}$ leaves a fraction $\gamma$ of it to its left.

    Parameters
    ----------
    result : statsmodels results object
        Output of one of the regressions.
    group_col : str, default "group"
        Column with the group, the same as in the regression.
    confidence_level : float, default 0.90
        Level of the intervals.
    alternative : str, default "larger"
        Direction of the test: "larger", "smaller" or "two-sided", see ``p_value``.
        "larger" is for metrics we want to increase, e.g. revenue, and "smaller" for
        those we want to reduce, e.g. churn.

    Returns
    -------
    treatment_effects : dict
        One entry per treatment, with the name of the group, e.g. "treatment". The
        reference group is not included, as its effect is 0. Each one has:

        - ``estimate``, ``ci_lower`` and ``ci_upper``: the effect and its interval. For
          the linear regressions, in the units of the metric. For the logistic one, in
          log odds: use the exponential to turn the limits into odds ratios.
        - ``p_value``.
        - ``odds_ratio``: only for the logistic regression, $e^{\hat{\tau}}$.

        With several treatments, correct the p-values with
        ``adjust_p_values(treatment_effects, p_value_key="p_value")``.

    Examples
    --------
    >>> from ab_bsf.datasets import make_conversion_data
    >>> df = make_conversion_data(n_days=14, users_per_day=2000, seed=6)

    A linear regression, with the effect in conversion rate:

    >>> result = fixed_effects_linear_regression(
    ...     df, temporal_col="day", metric_col="conversion"
    ... )
    >>> effects = summarise_treatment_effects(result)
    >>> {name: round(value, 3) for name, value in effects["treatment"].items()}
    {'estimate': 0.008, 'ci_lower': 0.004, 'ci_upper': inf, 'p_value': 0.003}

    A logistic one, with the effect in log odds and the odds ratio:

    >>> result = fixed_effects_logistic_regression(df, temporal_col="day")
    >>> effects = summarise_treatment_effects(result)
    >>> {name: round(value, 3) for name, value in effects["treatment"].items()}
    {'estimate': 0.07, 'ci_lower': 0.037, 'ci_upper': inf, 'p_value': 0.003, 'odds_ratio': 1.072}
    """
    is_logistic = isinstance(
        getattr(result.model, "family", None), sm.families.Binomial
    )
    treatment_effects: dict[str, dict[str, float]] = {}
    for name in result.params.index:
        if name.startswith(f"C({group_col}"):
            group = name.split("[T.")[-1].rstrip("]")
            estimate, se = float(result.params[name]), float(result.bse[name])
            ci_lower, ci_upper = confidence_interval(
                estimate, se, np.inf, confidence_level, alternative
            )
            treatment_effects[group] = {
                "estimate": estimate,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "p_value": p_value(estimate / se, np.inf, alternative),
            }
            if is_logistic:
                treatment_effects[group]["odds_ratio"] = float(np.exp(estimate))
    return treatment_effects
