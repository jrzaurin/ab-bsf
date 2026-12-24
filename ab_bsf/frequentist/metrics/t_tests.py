from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from ab_bsf.frequentist.metrics.preprocessing import cuped_adjustment, winsorize

__all__ = [
    "t_test",
    "t_test_delta_lognormal",
    "t_test_did",
    "t_test_did_log",
    "t_test_did_regr",
]

Alternative = Literal["two-sided", "larger", "smaller"]
Results = dict[str, dict[str, Any]]  # mostly floats; t_test_delta_lognormal adds str


def t_test(
    df: pd.DataFrame,
    target_col: str = "conversion",
    group_col: str = "group",
    reference_group: str | None = None,
    agg_col: str | None = None,
    covariate_col: str | None = None,
    confidence_level: float = 0.95,
    alternative: Alternative = "larger",
    winsorization_method: Literal["pooled", "group"] = "pooled",
    winsorize_lower: float = 0.0,
    winsorize_upper: float = 1.0,
) -> Results:
    """
    Welch t-test on a binary or continuous metric.

    Parameters
    ----------
    agg_col : str, optional
        Column to average over before testing (e.g. "user_id" so
        each user counts once, or a day column to test daily means).
    covariate_col : str, optional
        Pre-experiment covariate; if given, CUPED is applied first.
    alternative : {"two-sided", "larger", "smaller"}, default "larger"
        "larger" tests whether the treatment is above the control, so a drop is
        never significant. The confidence intervals follow it: "larger" has no
        upper limit (``inf``) and "smaller" no lower limit (``-inf``).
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
    Per comparison: ``control_mean``, ``feature_mean``, ``mean_differences``,
    ``ci_lower``/``ci_upper``, ``relative_difference`` with its CI, ``t_statistics``,
    ``p_values``, ``effect_sizes`` (Cohen's d), ``n_control``, ``n_feature``.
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

    ref, others = _resolve_groups(dfc, group_col, reference_group)
    xc = dfc.loc[dfc[group_col] == ref, target_col].to_numpy(float)
    out: Results = {}
    for g in others:
        w = _welch(
            dfc.loc[dfc[group_col] == g, target_col].to_numpy(float),
            xc,
            confidence_level,
            alternative,
        )
        out[f"{g}_vs_{ref}"] = _welch_row(w, confidence_level, alternative)
    return out


def t_test_delta_lognormal(
    df: pd.DataFrame,
    target_col: str = "revenue",
    group_col: str = "group",
    reference_group: str | None = None,
    confidence_level: float = 0.95,
    alternative: Alternative = "larger",
    bonferroni: bool = True,
    min_positive: float = 0.0,
    winsorization_method: Literal["pooled", "group"] = "pooled",
    winsorize_lower: float = 0.0,
    winsorize_upper: float = 1.0,
) -> Results:
    """
    Two-part test for zero-inflated, lognormal-ish metrics (mirrors the Bayesian
    delta-lognormal):

    1. conversion: z-test of P(value > min_positive), pooled SE for the test and
       unpooled SE for the CI;
    2. magnitude: Welch t-test on log(value) among converters, reported as the
       ratio of geometric means, exp(diff) - 1.

    With ``bonferroni`` each part is judged at alpha / 2 (``significant_*`` flags;
    p-values are raw). ``min_positive`` treats tiny values (dust) as zeros.

    Returns
    -------
    Per comparison, the same keys as ``t_test`` for the overall Welch test on raw
    means (``control_mean``, ``mean_differences``, ``p_values``, ...), plus the
    two parts:

    - conversion: ``conversion_control``, ``conversion_feature``,
      ``conversion_difference`` with ``conversion_ci_lower``/``conversion_ci_upper``,
      ``relative_diff_conversion``, ``z_statistics_conversion``,
      ``p_values_conversion``, ``n_converters_control``, ``n_converters_feature``;
    - magnitude: ``geometric_mean_control``, ``geometric_mean_feature``,
      ``log_mean_difference``, ``relative_diff_magnitude`` with
      ``magnitude_ci_lower``/``magnitude_ci_upper``, ``t_statistics_magnitude``,
      ``p_values_magnitude``;
    - decision: ``alpha_per_part``, ``significant_conversion``,
      ``significant_magnitude`` and ``which_significant``.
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
    alpha_part = alpha / 2 if bonferroni else alpha
    ref, others = _resolve_groups(dfc, group_col, reference_group)

    control_values = dfc.loc[dfc[group_col] == ref, target_col].to_numpy(float)
    control_converted = control_values > min_positive

    out: Results = {}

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
        p_conv = _p_value(z, np.inf, alternative)
        se_unp = np.sqrt(
            treatment_conversion * (1 - treatment_conversion) / n_treatment
            + control_conversion * (1 - control_conversion) / n_control
        )
        conv_ci_lower, conv_ci_upper = _confidence_interval(
            treatment_conversion - control_conversion,
            se_unp,
            np.inf,
            confidence_level,
            alternative,
        )

        # Part 2: magnitude on log scale
        treatment_log_positives = np.log(treatment_values[treatment_converted])
        control_log_positives = np.log(control_values[control_converted])
        if len(treatment_log_positives) >= 2 and len(control_log_positives) >= 2:
            w = _welch(
                treatment_log_positives,
                control_log_positives,
                confidence_level,
                alternative,
            )
            mag = {
                "log_mean_difference": w["diff"],
                "relative_diff_magnitude": float(np.exp(w["diff"]) - 1),
                "magnitude_ci_lower": float(np.exp(w["ci_lower"]) - 1),
                "magnitude_ci_upper": float(np.exp(w["ci_upper"]) - 1),
                "t_statistics_magnitude": w["t"],
                "p_values_magnitude": w["p"],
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

        overall = _welch(
            treatment_values, control_values, confidence_level, alternative
        )
        sig_conv = p_conv < alpha_part
        sig_mag = mag["p_values_magnitude"] < alpha_part
        out[f"{group}_vs_{ref}"] = {
            **_welch_row(overall, confidence_level, alternative),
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
    return out


def t_test_did(
    df: pd.DataFrame,
    target_col: str,
    target_pre_col: str,
    group_col: str = "group",
    reference_group: str | None = None,
    confidence_level: float = 0.95,
    alternative: Alternative = "larger",
    winsorization_method: Literal["pooled", "group"] = "pooled",
    winsorize_lower: float = 0.0,
    winsorize_upper: float = 1.0,
) -> Results:
    """
    Difference-in-differences as a Welch t-test on per-unit changes (post - pre).
    Each row is one unit observed in both periods.

    ``relative_did`` is the DiD over the treatment's counterfactual post mean,
    feature_pre_mean + (control_post_mean - control_pre_mean); its CI scales the
    DiD CI by that level and ignores the level's own uncertainty.
    """
    dfc = _winsorize_cols(
        df.copy(),
        [target_col, target_pre_col],
        winsorization_method,
        group_col,
        winsorize_lower,
        winsorize_upper,
    )
    ref, others = _resolve_groups(dfc, group_col, reference_group)
    return _did_core(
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


def t_test_did_log(
    df: pd.DataFrame,
    target_col: str,
    target_pre_col: str,
    group_col: str = "group",
    reference_group: str | None = None,
    confidence_level: float = 0.95,
    alternative: Alternative = "larger",
    winsorization_method: Literal["pooled", "group"] = "pooled",
    winsorize_lower: float = 0.0,
    winsorize_upper: float = 1.0,
) -> Results:
    """
    DiD in log space: Welch t-test on per-unit log(post / pre).

    ``did_estimates`` and its CI are log ratios; ``relative_did`` = exp(did) - 1 is
    the multiplicative effect on the *geometric* mean, and the reported group means
    are geometric means. Values must be strictly positive (winsorizing happens on the
    raw values, before the log).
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
    ref, others = _resolve_groups(dfc, group_col, reference_group)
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


def t_test_did_regr(
    df: pd.DataFrame,
    target_col: str,
    target_pre_col: str,
    group_col: str = "group",
    reference_group: str | None = None,
    covariate_cols: list[str] | None = None,
    confidence_level: float = 0.95,
    winsorization_method: Literal["pooled", "group"] = "pooled",
    winsorize_lower: float = 0.0,
    winsorize_upper: float = 1.0,
) -> Results:
    """
    DiD via the interaction regression on the long (unit x period) panel:

        y_it = b0 + b1 treated_i + b2 post_t + b3 treated_i:post_t [+ covariates] + e_it

    ``b3`` is the DiD. Standard errors are clustered by unit: each unit contributes
    a pre and a post row, so treating rows as independent (plain HC3) would ignore
    the within-unit correlation and misstate the SE. Without covariates the estimate
    equals ``t_test_did``'s and the SE is asymptotically the same.

    ``covariate_cols`` are unit-level columns added as additive terms.
    """
    covariate_cols = list(covariate_cols or [])
    dfc = _winsorize_cols(
        df.copy(),
        [target_col, target_pre_col],
        winsorization_method,
        group_col,
        winsorize_lower,
        winsorize_upper,
    )
    ref, others = _resolve_groups(dfc, group_col, reference_group)
    dfc = dfc.reset_index(drop=True)
    dfc["_unit"] = np.arange(len(dfc))
    keep = ["_unit", group_col] + covariate_cols
    pre = (
        dfc[keep + [target_pre_col]]
        .rename(columns={target_pre_col: "_y"})
        .assign(period=0)
    )
    post = dfc[keep + [target_col]].rename(columns={target_col: "_y"}).assign(period=1)
    long = pd.concat([pre, post], ignore_index=True)
    alpha = 1 - confidence_level

    out: Results = {}
    for g in others:
        sub = long[long[group_col].isin([ref, g])].copy()
        sub["treated"] = (sub[group_col] == g).astype(int)
        formula = "_y ~ treated + period + treated:period" + "".join(
            f" + {c}" for c in covariate_cols
        )
        model = smf.ols(formula, data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub["_unit"]}
        )
        b3 = "treated:period"
        lo, hi = model.conf_int(alpha=alpha).loc[b3]
        means = sub.groupby(["treated", "period"])["_y"].mean()
        c_pre, c_post, t_pre, t_post = (
            means[(0, 0)],
            means[(0, 1)],
            means[(1, 0)],
            means[(1, 1)],
        )
        counterfactual = t_pre + (c_post - c_pre)
        did = float(model.params[b3])
        out[f"{g}_vs_{ref}"] = {
            "did_estimates": did,
            "ci_lower": float(lo),
            "ci_upper": float(hi),
            "t_statistics": float(model.tvalues[b3]),
            "p_values": float(model.pvalues[b3]),
            "std_error": float(model.bse[b3]),
            "effect_sizes": (
                did / float(np.sqrt(model.mse_resid)) if model.mse_resid > 0 else 0.0
            ),
            "post_differences": float(t_post - c_post),
            "pre_differences": float(t_pre - c_pre),
            "control_pre_mean": float(c_pre),
            "control_post_mean": float(c_post),
            "feature_pre_mean": float(t_pre),
            "feature_post_mean": float(t_post),
            "relative_did": did / counterfactual if counterfactual else float("nan"),
            "relative_ci_lower": (
                float(lo) / counterfactual if counterfactual else float("nan")
            ),
            "relative_ci_upper": (
                float(hi) / counterfactual if counterfactual else float("nan")
            ),
        }
    return out


def _resolve_groups(
    df: pd.DataFrame, group_col: str, reference_group: str | None
) -> tuple:
    groups = sorted(df[group_col].unique())
    if reference_group is None:
        reference_group = "control" if "control" in groups else groups[0]
    if reference_group not in groups:
        raise ValueError(
            f"reference_group '{reference_group}' not found in groups: {groups}"
        )
    return reference_group, [g for g in groups if g != reference_group]


def _winsorize_cols(dfc, cols, method, group_col, lower, upper):
    if lower > 0.0 or upper < 1.0:
        for col in cols:
            dfc[col] = winsorize(dfc, col, method, group_col, lower, upper)
    return dfc


def _p_value(t_stat: float, dof: float, alternative: Alternative) -> float:
    if alternative == "two-sided":
        return float(2 * stats.t.sf(abs(t_stat), dof))
    if alternative == "larger":
        return float(stats.t.sf(t_stat, dof))
    if alternative == "smaller":
        return float(stats.t.cdf(t_stat, dof))
    raise ValueError("alternative must be 'two-sided', 'larger' or 'smaller'")


def _confidence_interval(
    estimate: float,
    se: float,
    dof: float,
    confidence_level: float,
    alternative: Alternative,
) -> tuple[float, float]:
    if alternative == "two-sided":
        margin = stats.t.ppf((1 + confidence_level) / 2, dof) * se
        return float(estimate - margin), float(estimate + margin)
    margin = stats.t.ppf(confidence_level, dof) * se
    if alternative == "larger":
        return float(estimate - margin), float("inf")
    return float("-inf"), float(estimate + margin)


def _welch(
    xt: np.ndarray, xc: np.ndarray, confidence_level: float, alternative: Alternative
) -> dict[str, float]:
    """Welch t-test of mean(xt) - mean(xc) with CI and Cohen's d."""
    nt, nc = len(xt), len(xc)
    if nt < 2 or nc < 2:
        raise ValueError("Each group needs at least two observations")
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
    ci_lower, ci_upper = _confidence_interval(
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
        "p": _p_value(t_stat, dof, alternative),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "d": float(diff / pooled_sd) if pooled_sd > 0 else 0.0,
    }


def _welch_row(
    w: dict[str, float], confidence_level: float, alternative: Alternative
) -> dict[str, float]:
    """The result row shared by ``t_test`` and ``t_test_delta_lognormal``."""
    return {
        "control_mean": w["mean_c"],
        "feature_mean": w["mean_t"],
        "mean_differences": w["diff"],
        "ci_lower": w["ci_lower"],
        "ci_upper": w["ci_upper"],
        **_relative(w, confidence_level, alternative),
        "t_statistics": w["t"],
        "p_values": w["p"],
        "effect_sizes": w["d"],
        "n_control": w["n_c"],
        "n_feature": w["n_t"],
    }


def _relative(
    w: dict[str, float], confidence_level: float, alternative: Alternative
) -> dict[str, float]:
    """Relative difference mean_t / mean_c - 1 with a delta-method CI (both
    means uncertain)."""
    mt, mc = w["mean_t"], w["mean_c"]
    if mc == 0:
        return {
            "relative_difference": float("inf"),
            "relative_ci_lower": float("nan"),
            "relative_ci_upper": float("nan"),
        }
    ratio = mt / mc
    rel_var = (w["var_t"] / (w["n_t"] * mt**2) if mt != 0 else 0.0) + w["var_c"] / (
        w["n_c"] * mc**2
    )
    se = (
        abs(ratio) * np.sqrt(rel_var)
        if mt != 0
        else np.sqrt(w["var_t"] / w["n_t"]) / abs(mc)
    )
    ci_lower, ci_upper = _confidence_interval(
        ratio - 1, se, w["dof"], confidence_level, alternative
    )
    return {
        "relative_difference": float(ratio - 1),
        "relative_ci_lower": ci_lower,
        "relative_ci_upper": ci_upper,
    }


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
    def arrays(g: str) -> tuple[np.ndarray, np.ndarray]:
        sub = dfc[dfc[group_col] == g]
        post, pre = sub[post_col].to_numpy(float), sub[pre_col].to_numpy(float)
        return (np.log(post), np.log(pre)) if log_space else (post, pre)

    c_post, c_pre = arrays(ref)
    out: Results = {}
    for g in others:
        t_post, t_pre = arrays(g)
        w = _welch(t_post - t_pre, c_post - c_pre, confidence_level, alternative)
        res = {
            "did_estimates": w["diff"],
            "ci_lower": w["ci_lower"],
            "ci_upper": w["ci_upper"],
            "t_statistics": w["t"],
            "p_values": w["p"],
            "effect_sizes": w["d"],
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
                    "relative_did": float(np.exp(w["diff"]) - 1),
                    "relative_ci_lower": float(np.exp(w["ci_lower"]) - 1),
                    "relative_ci_upper": float(np.exp(w["ci_upper"]) - 1),
                }
            )
        else:
            res.update({k: float(v) for k, v in means.items()})
            counterfactual = means["feature_pre_mean"] + (
                means["control_post_mean"] - means["control_pre_mean"]
            )
            if counterfactual != 0:
                res.update(
                    {
                        "relative_did": float(w["diff"] / counterfactual),
                        "relative_ci_lower": float(w["ci_lower"] / counterfactual),
                        "relative_ci_upper": float(w["ci_upper"] / counterfactual),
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
        out[f"{g}_vs_{ref}"] = res
    return out
