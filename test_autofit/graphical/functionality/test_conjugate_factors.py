"""
`PoissonCountFactor` and `BinomialFactor` against numerical integration of the density
they are part of.
"""

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad

import autofit as af
import autofit.graphical as g
from autofit.graphical.expectation_propagation.factor_optimiser import ExactFactorFit
from autofit.graphical.mean_field import MeanField
from autofit.messages.beta import BetaMessage
from autofit.messages.gamma import GammaMessage
from autofit.messages.normal import NormalMessage


@pytest.fixture(name="x")
def make_x():
    return g.Variable("x")


def moments(density, upper):
    """
    The log of the integral of a density from zero, and its mean and variance.
    """
    integral, first, second = (
        quad(lambda t: t ** n * density(t), 0.0, upper, epsabs=0, epsrel=1e-10, limit=200)[0]
        for n in range(3)
    )
    mean = first / integral
    return np.log(integral), mean, second / integral - mean ** 2


def assert_projects(factor, x, cavity, density, upper):
    projection = factor.calc_exact_projection(MeanField({x: cavity}))
    log_norm, mean, variance = moments(density, upper)

    assert factor.has_exact_projection(MeanField({x: cavity}))
    assert projection.log_norm == pytest.approx(log_norm, abs=1e-8)
    assert projection[x].mean == pytest.approx(mean)
    assert projection[x].variance == pytest.approx(variance, rel=1e-6)
    assert projection[x].id == cavity.id


@pytest.mark.parametrize("alpha, beta", [(2.0, 0.5), (0.7, 1.3), (30.0, 4.0)])
@pytest.mark.parametrize(
    "counts, exposure", [(3, 1.0), (0, 2.5), ([4, 7, 5], [1.0, 2.0, 0.5])]
)
def test_poisson(x, alpha, beta, counts, exposure):
    counts, exposure = np.array(counts), np.array(exposure)

    def density(rate):
        return np.prod(stats.poisson.pmf(counts, rate * exposure)) * stats.gamma.pdf(
            rate, alpha, scale=1 / beta
        )

    factor = g.PoissonCountFactor(x, counts=counts, exposure=exposure)
    assert_projects(factor, x, GammaMessage(alpha, beta), density, upper=60.0)


@pytest.mark.parametrize("alpha, beta", [(2.0, 1.5), (1.0, 1.0), (30.0, 4.0)])
@pytest.mark.parametrize(
    "successes, trials", [(1, 1), (0, 1), ([1, 0, 1, 1], 1), ([4, 7], [9, 7])]
)
def test_binomial(x, alpha, beta, successes, trials):
    successes = np.array(successes)

    def density(p):
        return np.prod(stats.binom.pmf(successes, trials, p)) * stats.beta.pdf(
            p, alpha, beta
        )

    factor = g.BinomialFactor(x, successes=successes, trials=trials)
    assert_projects(factor, x, BetaMessage(alpha, beta), density, upper=1.0)


def test_flat_cavities(x):
    """
    A variable no other factor constrains has a cavity of density 1.
    """
    counts = np.array([4, 7, 5])
    factor = g.PoissonCountFactor(x, counts=counts)
    assert_projects(
        factor,
        x,
        GammaMessage(2.0, 3.0).zeros_like(),
        lambda rate: np.prod(stats.poisson.pmf(counts, rate)),
        upper=60.0,
    )
    factor = g.BinomialFactor(x, successes=3, trials=5)
    assert_projects(
        factor,
        x,
        BetaMessage(2.0, 3.0).zeros_like(),
        lambda p: stats.binom.pmf(3, 5, p),
        upper=1.0,
    )


@pytest.mark.parametrize(
    "make_factor, make_message",
    [
        (lambda x, k: g.PoissonCountFactor(x, counts=k, exposure=0.7), GammaMessage),
        (lambda x, k: g.BinomialFactor(x, successes=k, trials=9), BetaMessage),
    ],
)
def test_arrays_and_gradients(x, make_factor, make_message):
    """
    An array of variables is as many scalar ones, each with a column of the data.
    """
    data = np.random.default_rng(2).integers(0, 9, size=(5, 3))
    alpha, beta = np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.5, 2.5])
    factor = make_factor(x, data)

    projection = factor.calc_exact_projection(MeanField({x: make_message(alpha, beta)}))
    columns = [
        make_factor(x, data[:, i]).calc_exact_projection(
            MeanField({x: make_message(alpha[i], beta[i])})
        )
        for i in range(3)
    ]
    assert projection[x].mean == pytest.approx([c[x].mean for c in columns])
    assert projection.log_norm == pytest.approx(sum(c.log_norm for c in columns))

    values = {x: np.array([0.2, 0.5, 0.8])}
    gradient = factor.func_jacobian(values)[1].grad()[x]
    numerical = factor.numerical_func_jacobian(values, eps=1e-7)[1].grad()[x]
    assert gradient == pytest.approx(numerical, rel=1e-4)


@pytest.mark.parametrize(
    "factors, message, density, upper",
    [
        (
            lambda x: [
                GammaMessage(2.0, 0.5).as_factor(x, name="prior"),
                g.PoissonCountFactor(x, counts=[4, 7], name="a"),
                g.PoissonCountFactor(x, counts=0, exposure=0.5, name="b"),
            ],
            GammaMessage(1.0, 1.0),
            lambda t: stats.gamma.pdf(t, 2.0, scale=2.0)
            * np.prod(stats.poisson.pmf([4, 7], t))
            * stats.poisson.pmf(0, 0.5 * t),
            60.0,
        ),
        (
            lambda x: [
                BetaMessage(2.0, 1.5).as_factor(x, name="prior"),
                g.BinomialFactor(x, successes=[1, 1, 0], name="a"),
                g.BinomialFactor(x, successes=7, trials=9, name="b"),
            ],
            BetaMessage(1.5, 1.5),
            lambda t: stats.beta.pdf(t, 2.0, 1.5)
            * t ** 2
            * (1 - t)
            * stats.binom.pmf(7, 9, t),
            1.0,
        ),
    ],
)
def test_graph(x, factors, message, density, upper):
    """
    A conjugate prior and two sets of data: EP is exact.
    """
    graph = g.FactorGraph(factors(x))
    approx = g.EPMeanField.from_approx_dists(graph, {x: message})
    optimiser = g.EPOptimiser.from_meanfield(approx, paths=False)
    assert all(
        isinstance(o, ExactFactorFit) for o in optimiser.factor_optimisers.values()
    )
    approx = optimiser.run(approx, max_steps=5)

    log_evidence, mean, variance = moments(density, upper)
    assert approx.mean_field[x].mean == pytest.approx(mean)
    assert approx.mean_field[x].variance == pytest.approx(variance)
    assert approx.log_evidence == pytest.approx(log_evidence, abs=1e-8)


def test_other_cavities_are_fitted_numerically():
    """
    A rate with a log-normal prior.
    """
    rate = af.LogGaussianPrior(mean=1.0, sigma=0.5)
    factor = g.PoissonCountFactor(rate, counts=[40, 35, 47])
    assert not factor.has_exact_projection(MeanField({rate: rate.message}))
    assert not g.BinomialFactor(rate, successes=1).has_exact_projection(
        MeanField({rate: NormalMessage(0.5, 0.1)})
    )

    graph = g.PriorFactor(rate) * factor
    approx = g.EPMeanField.from_approx_dists(graph, {rate: rate.message})
    approx = g.EPOptimiser.from_meanfield(
        approx, default_optimiser=g.LaplaceOptimiser(), paths=False
    ).run(approx, max_steps=5)

    _, mean, variance = moments(
        lambda t: np.prod(stats.poisson.pmf([40, 35, 47], t))
        * stats.lognorm.pdf(t, 0.5, scale=np.e)
        if t > 0
        else 0.0,
        100.0,
    )
    assert approx.mean_field[rate].mean == pytest.approx(mean, rel=0.02)
    assert approx.mean_field[rate].variance == pytest.approx(variance, rel=0.05)


def test_outside_the_support(x):
    assert g.PoissonCountFactor(x, counts=0)({x: -0.1}).log_value == -np.inf
    assert g.PoissonCountFactor(x, counts=0)({x: 0.0}).log_value == 0.0
    for p in (-0.1, 1.1):
        assert g.BinomialFactor(x, successes=1)({x: p}).log_value == -np.inf


def test_data_that_does_not_fit(x):
    with pytest.raises(ValueError, match="whole numbers"):
        g.PoissonCountFactor(x, counts=1.5)
    with pytest.raises(ValueError, match="whole numbers"):
        g.PoissonCountFactor(x, counts=-1)
    with pytest.raises(ValueError, match="exposure must be positive"):
        g.PoissonCountFactor(x, counts=1, exposure=0.0)
    with pytest.raises(ValueError, match="more than trials"):
        g.BinomialFactor(x, successes=2)
    with pytest.raises(TypeError, match="exposure must be a fixed"):
        g.PoissonCountFactor(x, counts=1, exposure=g.Variable("t"))
    with pytest.raises(ValueError, match="must end with the shape of the variable"):
        g.PoissonCountFactor(x, counts=[1, 2]).calc_exact_projection(
            MeanField({x: GammaMessage(np.ones(3), np.ones(3))})
        )


@pytest.mark.parametrize(
    "make_factor",
    [
        lambda x: g.PoissonCountFactor(x, 3),
        lambda x: g.BinomialFactor(x, 1),
    ],
)
def test_arithmetic_on_a_prior_is_refused(make_factor):
    with pytest.raises(TypeError, match="must be a variable"):
        make_factor(af.UniformPrior(lower_limit=0.0, upper_limit=1.0) * 2)
