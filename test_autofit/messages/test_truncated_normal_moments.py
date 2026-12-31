"""
The moments and the KL divergence of truncated normal distributions, from the middle of
the interval to far in a tail.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import truncnorm

from autofit.messages import truncated_normal
from autofit.messages.truncated_normal import (
    TruncatedNaturalNormal,
    TruncatedNormalMessage,
    truncated_normal_moments,
)

INF = np.inf

# mean, sigma, lower limit, upper limit
CENTRAL = [(1.0, 0.5, -4.0, 6.0), (3.0, 2.0, -INF, INF)]
NEAR = [(0.3, 0.5, 0.0, 5.0), (0.0, 1.0, 0.0, INF), (0.0, 1.0, -0.5, 3.0)]
BEYOND = [(-3.0, 1.0, 0.0, INF), (4.0, 1.5, -2.0, 0.0)]
TAIL = [(-12.0, 1.0, 0.0, 4.0), (-40.0, 1.0, 0.0, INF), (40.0, 1.0, -INF, 0.0)]


@pytest.mark.parametrize("case", CENTRAL + NEAR + BEYOND + TAIL)
def test_moments_match_scipy(case):
    mean, sigma, lower, upper = case
    a, b = (lower - mean) / sigma, (upper - mean) / sigma
    m, v, log_mass = truncated_normal_moments(*case)
    expected = truncnorm.stats(a, b, loc=mean, scale=sigma, moments="mv")

    assert m == pytest.approx(expected[0], rel=1e-8)
    assert v == pytest.approx(expected[1], rel=1e-5)
    # `truncnorm.logpdf` is the uncut density less the log mass.
    x = np.clip(mean, lower, upper)
    assert log_mass == pytest.approx(
        -0.5 * ((x - mean) / sigma) ** 2
        - np.log(sigma * np.sqrt(2 * np.pi))
        - truncnorm.logpdf(x, a, b, loc=mean, scale=sigma),
        rel=1e-10,
        abs=1e-14,
    )


def test_an_interval_much_narrower_than_sigma():
    """
    The distribution is uniform, which `truncnorm` is three times too wide for.
    """
    m, v, log_mass = truncated_normal_moments(0.0, 100.0, 1.0, 1.001)

    assert m == pytest.approx(1.0005)
    assert v == pytest.approx(0.001 ** 2 / 12, rel=1e-6)
    assert log_mass == pytest.approx(
        np.log(0.001 / (100.0 * np.sqrt(2 * np.pi))), abs=1e-4
    )


def test_very_far_in_a_tail():
    """
    The distribution is exponential there.
    """
    m, v, _ = truncated_normal_moments(-1e5, 1.0, 0.0, INF)

    assert m == pytest.approx(1e-5, rel=1e-8)
    assert v == pytest.approx(1e-10, rel=1e-8)


def test_arrays():
    means, sigmas = np.array([[0.3, -12.0, 1.0]] * 2), np.array([0.5, 1.0, 2.0])
    result = truncated_normal_moments(means, sigmas, 0.0, 5.0)

    for i, sigma in enumerate(sigmas):
        expected = truncated_normal_moments(means[0, i], sigma, 0.0, 5.0)
        for r, e in zip(result, expected):
            assert r.shape == (2, 3)
            assert r[:, i] == pytest.approx([e, e], rel=1e-12)


@pytest.mark.parametrize("case", CENTRAL + NEAR + BEYOND + TAIL)
def test_message(case):
    mean, sigma, lower, upper = case
    message = TruncatedNormalMessage(*case)
    m, v, log_mass = truncated_normal_moments(*case)

    assert message.truncated_moments() == pytest.approx((m, v))
    # The parameters are still those of the Gaussian before it is cut.
    assert (message.mean, message.variance) == (mean, sigma ** 2)
    assert message.log_partition() == pytest.approx(
        0.5 * (mean / sigma) ** 2 + np.log(sigma) + log_mass, abs=1e-10
    )
    natural = TruncatedNaturalNormal(
        mean / sigma ** 2, -0.5 / sigma ** 2, lower, upper
    )
    assert natural.truncated_moments() == pytest.approx((m, v))


def _integrated_kl(p, q):
    """
    By quadrature, in the distance from the limit the density is highest at.
    """
    mean, sigma, lower, upper = p
    peak = np.clip(mean, lower, upper)
    reach = 40 * sigma / (1 + abs(peak - mean) / sigma)
    log_p, log_q = (
        lambda x, d=d: truncnorm.logpdf(
            x, (d[2] - d[0]) / d[1], (d[3] - d[0]) / d[1], loc=d[0], scale=d[1]
        )
        for d in (p, q)
    )
    return quad(
        lambda x: np.exp(log_p(x)) * (log_p(x) - log_q(x)),
        max(lower, peak - reach),
        min(upper, peak + reach),
        points=[peak],
        epsabs=1e-12,
        limit=200,
    )[0]


@pytest.mark.parametrize("case", CENTRAL + NEAR + BEYOND + TAIL)
def test_kl(case):
    mean, sigma, lower, upper = case
    other = (mean + 0.4 * sigma, 1.3 * sigma, lower, upper)
    p, q = TruncatedNormalMessage(*case), TruncatedNormalMessage(*other)

    assert p.kl(q) == pytest.approx(_integrated_kl(case, other), rel=1e-5)
    assert p.kl(p) == 0.0


@pytest.mark.parametrize("distance", [1e2, 1e4, 1e5])
def test_kl_very_far_in_a_tail(distance):
    """
    Exponential distributions there, whose rates are the distances of the means. The
    absolute error grows as the distance squared.
    """
    p = TruncatedNormalMessage(-distance, 1.0, 0.0, INF)
    q = TruncatedNormalMessage(-1.05 * distance, 1.0, 0.0, INF)

    expected = 0.05 - np.log(1.05)
    assert p.kl(q) == pytest.approx(
        expected, abs=2.0 / distance ** 2 + 1e-15 * distance ** 2
    )


def test_kl_where_rounding_decides_is_not_small():
    p = TruncatedNormalMessage(-1.0e9, 1.0, 0.0, INF)
    q = TruncatedNormalMessage(-1.1e9, 1.0, 0.0, INF)
    for a, b in ((p, q), (q, p)):
        assert a.kl(b) == INF
    assert p.kl(p) == 0.0


def test_the_quadrature_rule_is_computed_once_and_is_read_only(monkeypatch):
    leggauss = np.polynomial.legendre.leggauss
    calls = []

    def counted(n):
        calls.append(n)
        return leggauss(n)

    monkeypatch.setattr(np.polynomial.legendre, "leggauss", counted)
    truncated_normal._quadrature_rule.cache_clear()

    message = TruncatedNormalMessage(-3.0, 1.0, lower_limit=0.0, upper_limit=INF)
    other = TruncatedNormalMessage(-2.0, 1.0, lower_limit=0.0, upper_limit=INF)
    first = message.kl(other), *message.truncated_moments()
    assert (message.kl(other), *message.truncated_moments()) == first
    assert calls == [100]

    rule = truncated_normal._quadrature_rule()
    for values, expected in zip(rule, leggauss(100)):
        assert np.array_equal(values, expected)
        with pytest.raises(ValueError, match="read-only"):
            values[0] = 0.0
