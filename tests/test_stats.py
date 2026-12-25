import numpy as np
import pytest
from scipy import stats

from toywam.stats import contrast_family, holm, mean_ci, sign_flip_p


def test_holm_matches_hand_calculation():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_mean_ci_matches_scipy():
    x = np.random.default_rng(0).normal(size=12)
    low, high = stats.t.interval(0.95, 11, loc=x.mean(), scale=stats.sem(x))
    ci = mean_ci(x)
    assert (ci.mean, ci.low, ci.high) == pytest.approx((x.mean(), low, high))


def test_intervals_cover_at_the_nominal_rate():
    rng = np.random.default_rng(1)
    cis = [mean_ci(rng.normal(size=12)) for _ in range(2000)]
    assert np.mean([c.low <= 0 <= c.high for c in cis]) == pytest.approx(0.95, abs=0.02)


def test_verdicts_separate_null_results_from_missing_evidence():
    rng = np.random.default_rng(2)
    unit = rng.normal(size=12)
    unit = (unit - unit.mean()) / unit.std(ddof=1)
    out = contrast_family(
        {"big": 0.2 + 0.02 * unit, "tiny": 0.001 + 0.01 * unit, "noisy": 0.02 + 0.2 * unit},
        margin=0.05,
    )
    verdicts = {k: v.verdict for k, v in out.items()}
    assert verdicts == {"big": "difference", "tiny": "equivalent", "noisy": "inconclusive"}


def test_identical_conditions_are_equivalent():
    result = contrast_family({"same": np.zeros(12)}, margin=0.05)["same"]
    assert result.verdict == "equivalent" and result.p == 1.0


def test_sign_flip_matches_enumeration():
    assert sign_flip_p([1.0, 2.0, 3.0]) == pytest.approx(2 / 8)
    assert sign_flip_p([1.0, -1.0]) == 1.0


def test_sign_flip_counts_every_pattern_for_any_length():
    rng = np.random.default_rng(3)
    for n in (5, 8, 13):
        diff = rng.normal(0.4, 1.0, n)
        signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1)
        brute = np.mean(np.abs(diff @ signs) >= abs(diff.sum()) - 1e-12)
        assert sign_flip_p(diff) == pytest.approx(brute, abs=1e-12)
    many = rng.normal(0.5, 1.0, 32)
    t_test = stats.ttest_1samp(many, 0).pvalue
    assert sign_flip_p(many) == pytest.approx(t_test, rel=0.5)
