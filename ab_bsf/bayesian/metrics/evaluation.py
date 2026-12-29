r"""
How the variants are compared, from the samples of their posteriors.

All the functions take the same matrix, ``data``, with one row per variant and one
column per sample.

``BayesianTest`` takes the samples and calls these functions, so you only need them
directly if you have your own samples.
"""

import numpy as np

__all__ = [
    "estimate_credible_intervals",
    "estimate_expected_loss",
    "estimate_probabilities",
    "estimate_relative_credible_intervals",
    "estimate_relative_differences",
]


def estimate_probabilities(data: np.ndarray, min_is_best: bool = False) -> list[float]:
    r"""
    Probability that each variant is the best one: the share of samples in which it has
    the highest metric.

    $$
    P(k \text{ is best}) = \frac{1}{S} \sum_{s=1}^{S}
    \mathbf{1}\left[\theta_k^{(s)} = \max_j \theta_j^{(s)}\right]
    $$

    - $k$: the variant whose probability we want, e.g. the treatment.
    - $s$: the number of the sample, from 1 to $S$ (20,000 by default in
      ``BayesianTest``). Each one has one value per variant.
    - $\theta_k^{(s)}$: metric of variant $k$ in sample $s$, e.g. its conversion rate.
    - $j$: goes through all the variants, including $k$, so
      $\max_j \theta_j^{(s)}$ is the highest of their values in sample $s$.
    - $\mathbf{1}[\cdot]$: we use this notation to indicate that the expression
      is 1 if what is inside is true, i.e. if $k$ is the best variant in that
      sample, and 0 if not.

    If two variants are tied in a sample, it counts for the first one. This only
    happens in practice when neither of them has any non-zero value in a delta model.

    Parameters
    ----------
    data : np.ndarray
        Posterior samples, one row per variant and one column per sample.
    min_is_best : bool, default False
        Whether the lowest metric is the best one, e.g. for waiting times. The formula
        then uses the minimum.

    Returns
    -------
    probabilities : list[float]
        One probability per variant. They add up to 1.

    Examples
    --------
    The second variant is better in three of the four samples:

    >>> samples = np.array([[0.10, 0.12, 0.13, 0.11], [0.15, 0.14, 0.12, 0.16]])
    >>> estimate_probabilities(samples)
    [0.25, 0.75]
    """
    data = np.asarray(data)
    best = np.argmin(data, axis=0) if min_is_best else np.argmax(data, axis=0)
    counts = np.bincount(best, minlength=data.shape[0])
    probabilities = [float(x) for x in np.round(counts / data.shape[1], 7)]
    return probabilities


def estimate_expected_loss(data: np.ndarray, min_is_best: bool = False) -> list[float]:
    r"""
    How far each variant is from the best one, on average. It is 0 in the samples in
    which the variant is the best.

    $$
    \text{loss}_k = \frac{1}{S} \sum_{s=1}^{S}
    \left(\max_j \theta_j^{(s)} - \theta_k^{(s)}\right)
    $$

    - $k$: the variant whose loss we want.
    - $s$: the number of the sample, from 1 to $S$. Each one has one value per variant.
    - $\theta_k^{(s)}$: metric of variant $k$ in sample $s$.
    - $j$: goes through all the variants, including $k$, so
      $\max_j \theta_j^{(s)}$ is the highest of their values in sample $s$.

    Parameters
    ----------
    data : np.ndarray
        Posterior samples, one row per variant and one column per sample.
    min_is_best : bool, default False
        Whether the lowest metric is the best one. The loss is then the distance to the
        minimum, also positive.

    Returns
    -------
    losses : list[float]
        One loss per variant, in the units of the metric.

    Examples
    --------
    The second variant only loses in the third sample, by 0.01. Divided by the four
    samples, its loss is 0.0025:

    >>> samples = np.array([[0.10, 0.12, 0.13, 0.11], [0.15, 0.14, 0.12, 0.16]])
    >>> estimate_expected_loss(samples)
    [0.03, 0.0025]
    """
    data = np.asarray(data)
    best = np.min(data, axis=0) if min_is_best else np.max(data, axis=0)
    losses = [float(x) for x in np.abs(np.mean(best - data, axis=1)).round(7)]
    return losses


def estimate_credible_intervals(
    data: np.ndarray, alpha: float = 0.90
) -> list[list[float]]:
    r"""
    Interval that contains the metric of each variant with probability $\alpha$, given
    the data and the prior.

    It leaves out the same share of samples on each side:

    $$
    \left[q_{(1 - \alpha) / 2}, \; q_{(1 + \alpha) / 2}\right]
    $$

    where $q_x$ is the value with a share $x$ of the samples of the variant below it.
    With $\alpha = 0.90$, they are the 5% and 95% quantiles.

    Parameters
    ----------
    data : np.ndarray
        Posterior samples, one row per variant and one column per sample.
    alpha : float, default 0.90
        Probability inside the interval. It is not a significance level.

    Returns
    -------
    intervals : list[list[float]]
        ``[lower, upper]`` for each variant.

    Examples
    --------
    One variant whose samples are 0, 1, 2, ..., 100:

    >>> samples = np.array([np.arange(101)])
    >>> estimate_credible_intervals(samples)
    [[5.0, 95.0]]
    """
    if not 0 <= alpha <= 1:
        raise ValueError(
            "Credible interval's probability alpha has to be between 0 and 1."
        )
    lo, hi = (1 - alpha) / 2, (1 + alpha) / 2
    quantiles = np.quantile(np.asarray(data), [lo, hi], axis=1)
    intervals = np.round(quantiles.T, 7).tolist()
    return intervals


def estimate_relative_differences(
    data: np.ndarray, reference_idx: int = 0
) -> list[float]:
    r"""
    Relative difference between each variant and the reference, averaged over the
    samples.

    $$
    \delta_k = \frac{1}{S} \sum_{s=1}^{S} \delta_k^{(s)}, \qquad
    \delta_k^{(s)} = \frac{\theta_k^{(s)} - \theta_{ref}^{(s)}}
    {\left|\theta_{ref}^{(s)}\right|}
    $$

    - $k$: the variant that we compare with the reference.
    - $s$: the number of the sample, from 1 to $S$. Each one has one value per variant.
    - $\theta_k^{(s)}$ and $\theta_{ref}^{(s)}$: metric of variant $k$ and of the
      reference in sample $s$.
    - $\delta_k^{(s)}$: relative difference in sample $s$.

    The absolute value keeps the right sign when the reference is negative, e.g. for
    profit: going from -10 to -5 is an improvement of 50%.

    It is an average of ratios, so it is not exactly the relative difference between
    the two posterior means. If the reference is close to 0, the ratios can be huge and
    the result is not reliable.

    Parameters
    ----------
    data : np.ndarray
        Posterior samples, one row per variant and one column per sample.
    reference_idx : int, default 0
        Row of the reference.

    Returns
    -------
    relative_differences : list[float]
        One per variant, e.g. 0.05 is 5% more than the reference. It is 0 for the
        reference.

    Examples
    --------
    The second variant is 50% better in one sample and 20% in the other:

    >>> samples = np.array([[0.10, 0.10], [0.15, 0.12]])
    >>> estimate_relative_differences(samples)
    [0.0, 0.35]
    """
    rel = _relative_samples(np.asarray(data, dtype=float), reference_idx)
    relative_differences = [float(x) for x in np.round(rel.mean(axis=1), 7)]
    relative_differences[reference_idx] = 0.0
    return relative_differences


def estimate_relative_credible_intervals(
    data: np.ndarray, reference_idx: int = 0, alpha: float = 0.90
) -> list[list[float]]:
    r"""
    Credible interval of the relative difference between each variant and the
    reference.

    The same as ``estimate_credible_intervals``, but with the quantiles of the relative
    differences $\delta_k^{(s)}$ (see ``estimate_relative_differences``) instead of
    those of the metric.

    Parameters
    ----------
    data : np.ndarray
        Posterior samples, one row per variant and one column per sample.
    reference_idx : int, default 0
        Row of the reference.
    alpha : float, default 0.90
        Probability inside the interval. It is not a significance level.

    Returns
    -------
    relative_intervals : list[list[float]]
        ``[lower, upper]`` for each variant. It is ``[0, 0]`` for the reference.

    Examples
    --------
    The reference is always 100, and the samples of the other variant are 100, 101,
    102, ..., 200:

    >>> samples = np.array([np.full(101, 100), np.arange(100, 201)])
    >>> estimate_relative_credible_intervals(samples)
    [[0.0, 0.0], [0.05, 0.95]]
    """
    rel = _relative_samples(np.asarray(data, dtype=float), reference_idx)
    relative_intervals = estimate_credible_intervals(rel, alpha)
    relative_intervals[reference_idx] = [0.0, 0.0]
    return relative_intervals


def _relative_samples(
    data: np.ndarray, reference_idx: int, eps: float = 1e-12
) -> np.ndarray:
    ref = data[reference_idx]
    ref_safe = np.where(np.abs(ref) < eps, eps, ref)
    return (data - ref) / np.abs(ref_safe)
