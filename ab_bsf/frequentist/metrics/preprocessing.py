"""Data preparation used before the frequentist evaluations."""

from typing import Literal

import numpy as np
import pandas as pd

__all__ = ["cuped_adjustment", "prepare_data_for_analysis", "winsorize"]


def winsorize(
    df: pd.DataFrame,
    target_col: str,
    winsorization_method: Literal["pooled", "group"] = "pooled",
    group_col: str = "group",
    lower_quantile: float = 0.0,
    upper_quantile: float = 1.0,
) -> pd.Series:
    """
    Cap ``target_col`` at the given quantiles.

    Parameters
    ----------
    df: pd.DataFrame
        The DataFrame to winsorize.
    target_col: str
        The column to winsorize.
    winsorization_method: str
        "pooled" (default) computes one pair of caps on all groups together. It
        keeps the false positives close to the expected ones, but the measured
        effect is a bit smaller, because the group with the largest values is
        capped more. "group" computes caps within each group: it hardly changes
        the effect, but with skewed metrics it gives more false positives.
    group_col: str
        The column to group by.
    lower_quantile: float
        The lower quantile to cap at, in [0, 1].
    upper_quantile: float
        The upper quantile to cap at, in [0, 1].

    Returns
    -------
    winsorized_values: pd.Series
        The winsorized values.

    Examples
    --------
    One user in the treatment spends 1000. With "pooled" there is a single cap for
    everyone (145), and with "group" one for each group (46 and 620):

    >>> df = pd.DataFrame({
    ...     "group": ["control"] * 5 + ["treatment"] * 5,
    ...     "revenue": [10, 20, 30, 40, 50, 20, 30, 40, 50, 1000],
    ... })
    >>> winsorize(df, "revenue", "pooled", upper_quantile=0.9).round().tolist()
    [10.0, 20.0, 30.0, 40.0, 50.0, 20.0, 30.0, 40.0, 50.0, 145.0]
    >>> winsorize(df, "revenue", "group", upper_quantile=0.9).round().tolist()
    [10.0, 20.0, 30.0, 40.0, 46.0, 20.0, 30.0, 40.0, 50.0, 620.0]
    """
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("Need 0 <= lower_quantile < upper_quantile <= 1")
    target_values = df[target_col].astype(float)
    if winsorization_method == "pooled":
        lo, hi = target_values.quantile([lower_quantile, upper_quantile])
    elif winsorization_method == "group":
        grouped = target_values.groupby(df[group_col])
        lo = grouped.transform("quantile", lower_quantile)
        hi = grouped.transform("quantile", upper_quantile)
    else:
        raise ValueError("winsorization_method must be 'pooled' or 'group'")
    winsorized_values = target_values.clip(lo, hi)
    return winsorized_values


def cuped_adjustment(
    df: pd.DataFrame, target_col: str, covariate_col: str
) -> pd.Series:
    r"""
    CUPED (Controlled-experiment Using Pre-Experiment Data): remove from the metric
    the part that we could already predict before the experiment. There is less noise
    left, so the same effect is easier to detect.

    With $Y$ the metric and $X$ a covariate measured before the experiment, usually
    the same metric in a previous period, the adjusted value of unit $i$ is:

    $$
    Y_i^{adj} = Y_i - \theta \, (X_i - \bar{X}), \qquad
    \theta = \frac{Cov(Y, X)}{Var(X)}
    $$

    A user who was already above the average ($X_i > \bar{X}$) is lowered, and one
    below it is raised, when $X$ and $Y$ are positively correlated. The overall mean
    of $Y$ does not change, and the variance depends on their correlation $\rho$:

    $$
    Var(Y^{adj}) = (1 - \rho^2) \, Var(Y)
    $$

    For example, with $\rho = 0.8$ only 36% of the variance is left, and with
    $\rho = 0$ nothing is gained.

    $\theta$ and $\bar{X}$ are computed on all groups together, so every unit is
    adjusted by the same rule. $X$ must be measured before the experiment: if the
    treatment can change it, the adjustment removes part of the effect.

    CUPED needs the same users before and during the experiment, because each one is
    adjusted with their own history. New users have no $X$: leave them out or fill it
    in, e.g. with $\bar{X}$, which leaves their $Y$ as it is.

    Parameters
    ----------
    df: pd.DataFrame
        One row per unit, e.g. user.
    target_col: str
        The metric to adjust, $Y$.
    covariate_col: str
        The covariate, $X$. Missing values, e.g. those of new users, raise an error.

    Returns
    -------
    adjusted_values: pd.Series
        The adjusted metric, $Y^{adj}$, named ``<target_col>_cuped``.

    Examples
    --------
    The metric before the experiment (``pre``) predicts well the metric during the
    experiment (``post``), so the standard deviation goes down:

    >>> from ab_bsf.datasets import make_did_data
    >>> df = make_did_data(baseline_gap=0)
    >>> adjusted_values = cuped_adjustment(df, "post", "pre")
    >>> print(round(df["post"].std(), 1), round(adjusted_values.std(), 1))
    11.4 6.8
    """
    y = df[target_col].to_numpy(dtype=float)
    x = df[covariate_col].to_numpy(dtype=float)
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError(
            f"'{target_col}' and '{covariate_col}' cannot have missing values"
        )
    var_x = np.var(x, ddof=1)
    if var_x == 0:
        raise ValueError(f"Covariate '{covariate_col}' has zero variance")
    theta = np.cov(y, x, ddof=1)[0, 1] / var_x
    adjusted_values = pd.Series(
        y - theta * (x - x.mean()), index=df.index, name=f"{target_col}_cuped"
    )
    return adjusted_values


def prepare_data_for_analysis(
    df: pd.DataFrame,
    aggregation_method: Literal["sum", "mean", "max"],
    temporal_col: str = "date",
    user_id_col: str = "user_id",
    metric_col: str = "conversion",
    group_col: str = "group",
    unit_time_col: Literal["s", "m", "h", "d"] = "d",
) -> pd.DataFrame:
    """
    Prepare the data for the regressions: turn a table of events into one row per
    user and time unit, e.g. per day.

    Each event gets an integer, ``time_int``, with the time units that have passed
    since the first event in the data: 0, 1, 2, etc. Then the metric is aggregated
    per user, time unit and group. The regressions use ``time_int`` to account for
    the differences between time units, e.g. days with more sales. The t-tests do not
    need this function.

    Days are periods of 24 hours since the first event, not calendar days. If the
    first event is at 18:00, day 0 ends at 18:00 the next day. To use calendar days,
    pass dates without the time.

    Users only have rows for the time units in which they have events.

    Parameters
    ----------
    df: pd.DataFrame
        One row per event.
    aggregation_method: str
        How to combine the events of a user in the same time unit:

        - "sum": totals, e.g. revenue or number of conversions.
        - "max": the largest value. For a 0/1 metric, whether it happened at least
          once, e.g. whether the user converted.
        - "mean": averages per event, e.g. order value.

        The logistic regression needs a 0/1 metric. If the aggregated metric has
        other values, turn everything above 0 into 1 first (see the example).
    temporal_col: str
        Column with the time of the event, in any format that ``pd.to_datetime``
        accepts.
    user_id_col: str
        Column with the user.
    metric_col: str
        Column with the metric to aggregate.
    group_col: str
        Column with the group of each user.
    unit_time_col: str
        Time unit: "d" (days, default), "h" (hours), "m" (minutes) or "s" (seconds).

    Returns
    -------
    aggregated_data: pd.DataFrame
        One row per user, time unit and group, with columns ``user_id_col``,
        ``time_int``, ``group_col`` and ``metric_col``.

    Examples
    --------
    User 1 converts twice on the first day, and "sum" counts both conversions:

    >>> df = pd.DataFrame({
    ...     "date": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
    ...     "user_id": [1, 1, 1, 2],
    ...     "group": ["control", "control", "control", "treatment"],
    ...     "conversion": [1, 1, 0, 1],
    ... })
    >>> daily = prepare_data_for_analysis(df, "sum")
    >>> daily
       user_id  time_int      group  conversion
    0        1         0    control           2
    1        1         1    control           0
    2        2         1  treatment           1

    The 2 is fine for a linear regression on the number of conversions. For a
    logistic regression, turn everything above 0 into 1. Here, using "max" instead
    of "sum" gives the same result:

    >>> daily["conversion"] = (daily["conversion"] > 0).astype(int)
    >>> daily["conversion"].tolist()
    [1, 0, 1]
    >>> prepare_data_for_analysis(df, "max")["conversion"].tolist()
    [1, 0, 1]
    """
    dfc = df.copy()
    ts = pd.to_datetime(dfc[temporal_col])
    seconds = (ts - ts.min()).dt.total_seconds()
    divisor = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit_time_col]
    dfc["time_int"] = (seconds // divisor).astype(int)
    aggregated_data = (
        dfc.groupby([user_id_col, "time_int", group_col], observed=True)
        .agg({metric_col: aggregation_method})
        .reset_index()
    )
    return aggregated_data
