"""
Synthetic experiment data for examples and tests.

The real effect of the treatment is a parameter, so the estimate of any test can be
compared with it. The same ``seed`` always gives the same data.
"""

import numpy as np
import pandas as pd

__all__ = ["make_conversion_data", "make_did_data", "make_revenue_data"]


def make_conversion_data(
    n_days: int = 28,
    base_rate: float = 0.12,
    lifts: dict[str, float] | None = None,
    users_per_day: int = 1000,
    day_sd: float = 0.15,
    seed: int = 0,
) -> pd.DataFrame:
    r"""
    Conversion of users who appear only once, in an experiment with one or more
    treatments that runs for several days.

    The probability that a user of group $g$ converts on day $d$ is $p_{g,d}$:

    $$
    \log \frac{p_{g,d}}{1 - p_{g,d}} =
    \log \frac{\text{base\_rate}}{1 - \text{base\_rate}}
    + \log(1 + \text{lift}_g) + s_d
    $$

    $$
    s_d = 0.25 \, \sin\left(\frac{2 \pi d}{7}\right) + \varepsilon_d, \qquad
    \varepsilon_d \sim \mathcal{N}(0, \text{day\_sd}^2)
    $$

    $s_d$ makes some days better than others, with a weekly cycle plus noise. It is the
    same for all groups, so it is what the regressions with time effects, e.g.
    ``fixed_effects_logistic_regression``, separate from the effect of the treatment.

    Parameters
    ----------
    n_days : int, default 28
        Number of days of the experiment.
    base_rate : float, default 0.12
        Conversion rate of the control on a day with $s_d = 0$.
    lifts : dict[str, float], optional
        Name of each treatment and its relative lift in the odds, $p / (1 - p)$, not in
        the conversion rate: 0.10 multiplies the odds by 1.10, which takes a
        conversion rate of 12% to 13%. The control is always added. Defaults to
        ``{"treatment": 0.10}``.
    users_per_day : int, default 1000
        Users per day in each group, not in total.
    day_sd : float, default 0.15
        Standard deviation of the noise between days. With 0, only the weekly cycle
        is left.
    seed : int, default 0
        Seed of the random numbers.

    Returns
    -------
    conversion_data : pd.DataFrame
        One row per user, with columns ``day`` (from 0), ``group`` ("control" and the
        names in ``lifts``) and ``conversion`` (0 or 1).

    Examples
    --------
    Two treatments, and only the first one works:

    >>> df = make_conversion_data(lifts={"new_button": 0.2, "new_colour": 0.0})
    >>> df.groupby("group")["conversion"].mean().round(3).to_dict()
    {'control': 0.117, 'new_button': 0.144, 'new_colour': 0.121}
    """
    lifts = {"treatment": 0.10} if lifts is None else lifts
    groups = {"control": 0.0, **lifts}
    rng = np.random.default_rng(seed)
    base = np.log(base_rate / (1 - base_rate))
    frames = []
    for d in range(n_days):
        shock = 0.25 * np.sin(2 * np.pi * d / 7) + rng.normal(0, day_sd)
        for g, lift in groups.items():
            p = 1 / (1 + np.exp(-(base + shock + np.log1p(lift))))
            frames.append(
                pd.DataFrame(
                    {
                        "day": d,
                        "group": g,
                        "conversion": rng.binomial(1, p, users_per_day),
                    }
                )
            )
    conversion_data = pd.concat(frames, ignore_index=True)
    return conversion_data


def make_revenue_data(
    n_per_group: int = 5000,
    conversion_rate: float = 0.3,
    log_mean: float = 3.0,
    log_sd: float = 1.0,
    conversion_lift: float = 0.0,
    magnitude_lift: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    r"""
    Revenue of an experiment where most users spend nothing and a few spend a lot.

    Each user buys with probability $p$. The revenue is 0 for those who do not buy and
    follows a lognormal distribution for those who do:

    $$
    \text{revenue} =
    \begin{cases}
    0 & \text{with probability } 1 - p \\
    e^{z}, \quad z \sim \mathcal{N}(\mu, \sigma^2) & \text{with probability } p
    \end{cases}
    $$

    | | $p$ | $\mu$ |
    |---|---|---|
    | Control | ``conversion_rate`` | ``log_mean`` |
    | Treatment | ``conversion_rate * (1 + conversion_lift)`` | ``log_mean + log(1 + magnitude_lift)`` |

    $\sigma$ is ``log_sd`` in both groups. The treatment can then act on how many users
    buy, on how much they spend, or on both, the two parts that
    ``t_test_delta_lognormal`` tests. By default it has no effect.

    Parameters
    ----------
    n_per_group : int, default 5000
        Users in each group, including those who do not buy.
    conversion_rate : float, default 0.3
        Share of users of the control who buy.
    log_mean : float, default 3.0
        Mean of the log of the revenue of the buyers in the control. Their median
        revenue is $e^{\mu}$, about 20 by default.
    log_sd : float, default 1.0
        Standard deviation of the log of the revenue of the buyers. The higher, the
        more extreme the big spenders.
    conversion_lift : float, default 0.0
        Relative lift in the conversion rate, e.g. 0.10 takes it from 30% to 33%.
    magnitude_lift : float, default 0.0
        Relative lift in the revenue per buyer, e.g. 0.10 multiplies both its median
        and its mean by 1.10.
    seed : int, default 0
        Seed of the random numbers.

    Returns
    -------
    revenue_data : pd.DataFrame
        One row per user, with columns ``group`` ("control" or "treatment") and
        ``revenue``.

    Examples
    --------
    The treatment gets more users to buy, but they spend the same:

    >>> df = make_revenue_data(n_per_group=50_000, conversion_lift=0.1)
    >>> buyers = df[df["revenue"] > 0]
    >>> (buyers.groupby("group").size() / 50_000).round(2).to_dict()
    {'control': 0.3, 'treatment': 0.33}
    >>> buyers.groupby("group")["revenue"].median().round(1).to_dict()
    {'control': 19.8, 'treatment': 20.1}
    """
    rng = np.random.default_rng(seed)
    out = []
    for g, cl, ml in [
        ("control", 0.0, 0.0),
        ("treatment", conversion_lift, magnitude_lift),
    ]:
        conv = rng.random(n_per_group) < conversion_rate * (1 + cl)
        rev = np.where(
            conv, rng.lognormal(log_mean + np.log1p(ml), log_sd, n_per_group), 0.0
        )
        out.append(pd.DataFrame({"group": g, "revenue": rev}))
    revenue_data = pd.concat(out, ignore_index=True)
    return revenue_data


def make_did_data(
    n_per_group: int = 2000,
    control_pre_mean: float = 50.0,
    baseline_gap: float = 2.0,
    common_trend: float = 5.0,
    effect: float = 3.0,
    unit_sd: float = 10.0,
    noise_sd: float = 5.0,
    seed: int = 0,
) -> pd.DataFrame:
    r"""
    Metric of the same users before and during the experiment, for the
    difference-in-differences tests (``t_test_did``) and CUPED
    (``cuped_adjustment``).

    Each user $i$ has their own level $u_i$, e.g. some always spend more than others,
    which is the same in both periods:

    $$
    \begin{aligned}
    \text{pre}_i &= u_i + \varepsilon_i \\
    \text{post}_i &= u_i + \text{common\_trend} + \text{effect} \cdot T_i + \varepsilon'_i
    \end{aligned}
    $$

    - $T_i$: 1 for the users of the treatment and 0 for those of the control.
    - $u_i \sim \mathcal{N}(\text{control\_pre\_mean} + \text{baseline\_gap} \cdot T_i,
      \; \text{unit\_sd}^2)$
    - $\varepsilon_i, \varepsilon'_i \sim \mathcal{N}(0, \text{noise\_sd}^2)$: noise of
      each period.

    During the experiment the groups differ by ``baseline_gap + effect``, so comparing
    only ``post`` gives the wrong answer unless ``baseline_gap`` is 0.

    Because of $u_i$, ``pre`` and ``post`` are correlated, as in real data:

    $$
    \text{corr}(\text{pre}, \text{post}) =
    \frac{\text{unit\_sd}^2}{\text{unit\_sd}^2 + \text{noise\_sd}^2}
    $$

    It is 0.8 by default. The higher it is, the more precision is gained by using the
    data from before the experiment.

    Parameters
    ----------
    n_per_group : int, default 2000
        Users in each group.
    control_pre_mean : float, default 50.0
        Mean of the control before the experiment.
    baseline_gap : float, default 2.0
        How much higher the treatment already was before the experiment. Use 0 for
        groups assigned at random, as CUPED needs.
    common_trend : float, default 5.0
        Change between the two periods that has nothing to do with the treatment. It is
        the same for both groups, which is what the difference-in-differences assumes.
    effect : float, default 3.0
        Effect of the treatment, in the units of the metric (not relative).
    unit_sd : float, default 10.0
        Standard deviation between users, i.e. of $u_i$.
    noise_sd : float, default 5.0
        Standard deviation of the noise of each user in each period.
    seed : int, default 0
        Seed of the random numbers.

    Returns
    -------
    did_data : pd.DataFrame
        One row per user, with columns ``group`` ("control" or "treatment"), ``pre``
        and ``post``.

    Examples
    --------
    The control goes up by about 5 (the trend) and the treatment by about 8 (the trend
    plus the effect):

    >>> df = make_did_data(n_per_group=50_000, common_trend=5, effect=3)
    >>> change = df["post"] - df["pre"]
    >>> change.groupby(df["group"]).mean().round(1).to_dict()
    {'control': 5.0, 'treatment': 8.0}
    """
    rng = np.random.default_rng(seed)
    out = []
    for g, gap, eff in [("control", 0.0, 0.0), ("treatment", baseline_gap, effect)]:
        level = rng.normal(control_pre_mean + gap, unit_sd, n_per_group)
        pre = level + rng.normal(0, noise_sd, n_per_group)
        post = level + common_trend + eff + rng.normal(0, noise_sd, n_per_group)
        out.append(pd.DataFrame({"group": g, "pre": pre, "post": post}))
    did_data = pd.concat(out, ignore_index=True)
    return did_data
