"""Wilson score confidence interval for a binomial proportion."""

import statistics


def wilson_interval(successes: float, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Return the Wilson score interval for *successes* out of *n* trials.

    Parameters
    ----------
    successes:
        Number of observed successes; a sum of shares need not be a whole number.
    n:
        Total number of trials.
    confidence:
        Confidence level, strictly between 0 and 1 (default 0.95).

    Returns
    -------
    ``(low, high)`` — proportions clamped to ``[0, 1]``.

    Raises
    ------
    ValueError
        If *n* <= 0, *successes* < 0, *successes* > *n*, or *confidence*
        is not strictly between 0 and 1.
    """
    if n <= 0:
        raise ValueError("n must be > 0")
    if successes < 0 or successes > n:
        raise ValueError("successes must be in [0, n]")
    if not (0 < confidence < 1):
        raise ValueError("confidence must be strictly between 0 and 1")

    p = successes / n
    z = statistics.NormalDist().inv_cdf((1 + confidence) / 2)

    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = abs(z) / denom * (p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5

    if successes == 0:
        return (0.0, min(1.0, centre + half))
    if successes == n:
        return (max(0.0, centre - half), 1.0)

    low = centre - half
    high = centre + half
    return (max(0.0, min(1.0, low)), max(0.0, min(1.0, high)))
