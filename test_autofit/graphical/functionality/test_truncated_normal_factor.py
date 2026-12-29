"""
`TruncatedNormalFactor` against numerical integration of the density it is part of.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm, truncnorm

import autofit as af
import autofit.graphical as g
from autofit.graphical.mean_field import MeanField
from autofit.messages.normal import NormalMessage


def _moments(density, lower, upper):
    integral, first, second = (
        quad(lambda t: t ** n * density(t), lower, upper, epsabs=0, epsrel=1e-10)[0]
        for n in range(3)
    )
    mean = first / integral
    return np.log(integral), mean, second / integral - mean ** 2


@pytest.fixture(name="x")
def make_x():
    return g.Variable("x")


@pytest.mark.parametrize("cavity", [(0.5, 0.8), (3.0, 0.4), (-2.0, 0.5)])
@pytest.mark.parametrize("limits", [(0.0, 2.0), (-1.0, 8.0)])
def test_projection(x, cavity, limits):
    mean, sigma = 0.7, 1.5
    a, b = ((limit - mean) / sigma for limit in limits)
    factor = g.TruncatedNormalFactor(x, mean, sigma, *limits)
    projection = factor.calc_exact_projection(MeanField({x: NormalMessage(*cavity)}))

    log_norm, m, v = _moments(
        lambda t: truncnorm.pdf(t, a, b, mean, sigma) * norm.pdf(t, *cavity), *limits
    )
    assert projection.log_norm == pytest.approx(log_norm)
    assert projection[x].mean == pytest.approx(m)
    assert projection[x].variance == pytest.approx(v)


def test_projection_of_an_array(x):
    """
    Each element has a mean, a sigma and a cavity of its own.
    """
    means, sigmas = np.array([0.7, -1.0, 3.0]), np.array([1.5, 0.6, 2.0])
    cavity = NormalMessage(np.array([0.5, 3.0, -2.0]), np.array([0.8, 0.4, 0.5]))
    projection = g.TruncatedNormalFactor(x, means, sigmas, 0.0, 2.0)
    projection = projection.calc_exact_projection(MeanField({x: cavity}))

    log_norms, m, v = np.transpose(
        [
            _moments(
                lambda t: truncnorm.pdf(t, -mean / sigma, (2.0 - mean) / sigma, mean, sigma)
                * norm.pdf(t, *parameters),
                0.0,
                2.0,
            )
            for mean, sigma, *parameters in zip(means, sigmas, cavity.mean, cavity.sigma)
        ]
    )
    assert projection.log_norm == pytest.approx(log_norms.sum())
    assert projection[x].mean == pytest.approx(m)
    assert projection[x].variance == pytest.approx(v)


@pytest.mark.parametrize("setting", ["mean", "sigma"])
@pytest.mark.parametrize("x_shape, shape", [((), (3,)), ((3,), (3, 1))])
def test_settings_larger_than_x(x, setting, x_shape, shape):
    """
    They would count each x several times.
    """
    kwargs = {"mean": 0.0, "sigma": 1.0, setting: np.ones(shape)}
    factor = g.TruncatedNormalFactor(x, lower_limit=0.0, **kwargs)
    values = {x: np.ones(x_shape)}
    message = NormalMessage(np.ones(x_shape)[()], np.ones(x_shape)[()])
    for call in (
        lambda: factor(values),
        lambda: factor.func_jacobian(values),
        lambda: factor.calc_exact_projection(MeanField({x: message})),
    ):
        with pytest.raises(ValueError, match=f"{setting} has shape"):
            call()


def test_flat_cavity(x):
    factor = g.TruncatedNormalFactor(x, -1.0, 1.0, lower_limit=0.0)
    projection = factor.calc_exact_projection(
        MeanField({x: NormalMessage(0.0, 1.0).zeros_like()})
    )
    assert projection.log_norm == pytest.approx(0.0, abs=1e-12)
    assert projection[x].mean == pytest.approx(truncnorm.mean(1.0, np.inf) - 1.0)


def test_density_and_gradient(x):
    means = np.array([0.7, -1.0])
    factor = g.TruncatedNormalFactor(x, means, 1.5, 0.0, 2.0)
    values = {x: np.array([0.4, 1.9])}

    expected = truncnorm.logpdf(
        values[x], -means / 1.5, (2.0 - means) / 1.5, means, 1.5
    )
    assert factor(values).log_value == pytest.approx(expected.sum())
    assert factor({x: np.array([0.4, 2.1])}).log_value == -np.inf
    gradient = factor.func_jacobian(values)[1].grad()[x]
    assert gradient == pytest.approx((means - values[x]) / 1.5 ** 2)


def test_limits_on_a_regression(x):
    """
    A Normal variable seen through a linear factor whose value has limits. The limited
    factor is the only one that is not Gaussian and its cavity is exact, so the moments
    and the evidence are too.
    """
    theta = g.Variable("theta")
    graph = g.FactorGraph(
        [
            NormalMessage(-0.5, 1.0).as_factor(x, name="prior"),
            g.LinearGaussianFactor(x, y=theta, sigma=0.3, A=2.0, b=0.1),
            g.TruncatedNormalFactor(theta, 0.7, 1.5, lower_limit=0.0),
        ]
    )
    approx = g.EPMeanField.from_approx_dists(
        graph, {x: NormalMessage(0.0, 2.0), theta: NormalMessage(1.0, 2.0)}
    )
    approx = g.EPOptimiser.from_meanfield(approx, paths=False).run(approx, max_steps=20)

    # Without the factor of the limits.
    mean, sigma = 2.0 * -0.5 + 0.1, np.hypot(2.0, 0.3)
    log_norm, m, v = _moments(
        lambda t: truncnorm.pdf(t, -0.7 / 1.5, np.inf, 0.7, 1.5)
        * norm.pdf(t, mean, sigma),
        0.0,
        20.0,
    )
    assert approx.mean_field[theta].mean == pytest.approx(m)
    assert approx.mean_field[theta].variance == pytest.approx(v)
    gain = 2.0 / sigma ** 2
    assert approx.mean_field[x].mean == pytest.approx(-0.5 + gain * (m - mean))
    assert approx.mean_field[x].variance == pytest.approx(
        1.0 - 2.0 * gain + gain ** 2 * v
    )
    assert approx.log_evidence == pytest.approx(log_norm)


def test_arguments(x):
    with pytest.raises(TypeError, match="sigma must be a fixed"):
        g.TruncatedNormalFactor(x, 0.0, g.Variable("s"))
    with pytest.raises(ValueError, match="below upper_limit"):
        g.TruncatedNormalFactor(x, 0.0, 1.0, 1.0, 0.0)
    with pytest.raises(TypeError, match="x must be a variable"):
        g.TruncatedNormalFactor(1.0, 0.0, 1.0)


@pytest.mark.parametrize("limit", [af.GaussianPrior(0.5, 1.0), None, np.zeros(2), "low"])
def test_limits_are_numbers(x, limit):
    with pytest.raises(TypeError, match="lower_limit must be a fixed number"):
        g.TruncatedNormalFactor(x, 0.0, 1.0, limit, 5.0)
    with pytest.raises(TypeError, match="upper_limit must be a fixed number"):
        g.TruncatedNormalFactor(x, 0.0, 1.0, -5.0, limit)
