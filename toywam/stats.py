"""Seed-level statistics. The unit of replication is a trained model, not an episode."""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Estimate:
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Contrast(Estimate):
    p: float  # two-sided paired t-test
    p_holm: float  # adjusted within the family
    p_flip: float  # exact sign-flip test, a check that does not assume normality
    p_equivalence: float  # two one-sided tests against the margin
    verdict: str  # "difference", "equivalent" or "inconclusive"
    n: int


def mean_ci(values: np.ndarray, level: float = 0.95) -> Estimate:
    """Mean over seeds with a t interval."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    half = stats.t.ppf(0.5 + level / 2, len(values) - 1) * stats.sem(values)
    return Estimate(float(mean), float(mean - half), float(mean + half))


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    scaled = p_values[order] * np.arange(len(p_values), 0, -1)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def _p_values(diff: np.ndarray, margin: float) -> tuple[float, float]:
    """Two-sided p for zero, and the TOST p for lying inside +-margin."""
    mean, error, df = diff.mean(), stats.sem(diff), len(diff) - 1
    if error == 0:  # identical in every seed
        return (1.0 if mean == 0 else 0.0), (0.0 if abs(mean) < margin else 1.0)
    p = 2 * stats.t.sf(abs(mean) / error, df)
    p_equivalence = max(
        stats.t.sf((mean + margin) / error, df), stats.t.cdf((mean - margin) / error, df)
    )
    return float(p), float(p_equivalence)


def _signed_sums(values: np.ndarray) -> np.ndarray:
    totals = np.zeros(1)
    for value in values:
        totals = np.concatenate([totals + value, totals - value])
    return totals


def sign_flip_p(diff: np.ndarray) -> float:
    """Exact two-sided sign-flip test of a zero-centred difference (up to 40 seeds).

    The sums over all sign patterns are counted from the two halves of the data, so 32
    seeds need two lists of 65,536 sums and not one of 4 billion.
    """
    diff = np.asarray(diff, dtype=float)
    if len(diff) > 40:
        raise ValueError("exact test is only practical for up to 40 seeds")
    observed = abs(diff.sum()) - 1e-12
    if observed <= 0:
        return 1.0
    half = len(diff) // 2
    left, right = _signed_sums(diff[:half]), np.sort(_signed_sums(diff[half:]))
    above = len(right) - np.searchsorted(right, observed - left, side="left")
    below = np.searchsorted(right, -observed - left, side="right")
    return float((above.sum() + below.sum()) / (len(left) * len(right)))


def contrast_family(
    differences: dict[str, np.ndarray], margin: float, alpha: float = 0.05
) -> dict[str, Contrast]:
    """Test a family of paired differences, Holm-corrected together.

    A non-significant result is only called "equivalent" if the equivalence test
    passes. Otherwise it is "inconclusive", which is not evidence of no effect.
    """
    raw = {k: _p_values(np.asarray(d, dtype=float), margin) for k, d in differences.items()}
    adjusted = holm(np.array([p for p, _ in raw.values()]))
    out = {}
    for (name, diff), p_holm in zip(differences.items(), adjusted, strict=True):
        p, p_equivalence = raw[name]
        ci = mean_ci(diff)
        if p_holm < alpha:
            verdict = "difference"
        elif p_equivalence < alpha:
            verdict = "equivalent"
        else:
            verdict = "inconclusive"
        out[name] = Contrast(
            ci.mean,
            ci.low,
            ci.high,
            p,
            float(p_holm),
            sign_flip_p(diff),
            p_equivalence,
            verdict,
            len(diff),
        )
    return out
