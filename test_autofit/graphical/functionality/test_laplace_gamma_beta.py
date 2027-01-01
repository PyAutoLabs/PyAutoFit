"""
`LaplaceOptimiser` on Gamma and Beta variables, against numerical integration.

The factors are not conjugate, so `ExactFactorFit` does not apply to them.
"""
import numpy as np
import pytest
from scipy import integrate, special, stats

import autofit as af
from autofit import graphical as g
from autofit.graphical.expectation_propagation.factor_optimiser import ExactFactorFit
from autofit.graphical.mean_field import FactorApproximation, MeanField
from autofit.graphical.utils import StatusFlag
from autofit.messages.beta import BetaMessage
from autofit.messages.gamma import GammaMessage
from autofit.messages.normal import NormalMessage
from autofit.messages.truncated_normal import TruncatedNormalMessage

x, y = g.variables("x, y")


def normal_logpdf(x, loc=0.0, scale=1.0):
    """
    ``stats.norm.logpdf``, bit for bit, without the checks of its arguments. The projections call
    it many thousands of times for a few points, where the checks take most of the time.
    """
    return -(((x - loc) / scale) ** 2) / 2.0 - np.log(np.sqrt(2 * np.pi)) - np.log(scale)


def test__normal_logpdf():
    rng = np.random.default_rng(1)
    x, loc = rng.normal(0.0, 5.0, (2, 10000))
    scale = 10.0 ** rng.uniform(-3.0, 3.0, 10000)
    assert np.array_equal(normal_logpdf(x, loc, scale), stats.norm.logpdf(x, loc, scale))
    assert normal_logpdf(4.0, 1.5, 0.3) == stats.norm.logpdf(4.0, 1.5, 0.3)


def project(function, cavity, optimiser=None, **factor_kwargs):
    factor = g.Factor(function, *cavity, name="factor", **factor_kwargs)
    dist = MeanField(cavity)
    return (optimiser or af.LaplaceOptimiser()).optimise(
        FactorApproximation(factor, dist, dist, dist)
    )


def density_of_log(u, message):
    return stats.gamma.logpdf(np.exp(u), message.alpha, scale=1 / message.beta) + u


def density_of_logit(u, message):
    a, b = message.alpha, message.beta
    return -a * np.logaddexp(0, -u) - b * np.logaddexp(0, u) - special.betaln(a, b)


def density_of_normal(u, message):
    return normal_logpdf(u, message.mean, message.std)


COORDINATES = {
    GammaMessage: (np.exp, density_of_log, (-40, 6)),
    BetaMessage: (special.expit, density_of_logit, (-40, 40)),
    NormalMessage: (lambda u: u, density_of_normal, (-10, 12)),
}


def exact(function, cavity, n):
    """
    The log of the integral of function times cavity, and the mean and variance of each
    variable, summed on a grid of the log, the logit or the variable.
    """
    parts = [COORDINATES[type(m)] for m in cavity.values()]
    u = np.meshgrid(*(np.linspace(*limits, n) for *_, limits in parts), indexing="ij")
    values = [to_physical(v) for (to_physical, *_), v in zip(parts, u)]
    log_density = function(*values) + sum(
        log_pdf(v, m) for (_, log_pdf, _), v, m in zip(parts, u, cavity.values())
    )
    peak = log_density.max()
    weights = np.exp(log_density - peak)
    volume = np.prod([(b - a) / (n - 1) for *_, (a, b) in parts])
    total = weights.sum()
    means = [np.sum(weights * v) / total for v in values]
    variances = [
        np.sum(weights * (v - mean) ** 2) / total for v, mean in zip(values, means)
    ]
    return peak + np.log(total * volume), means, variances


def assert_moments(projection, cavity, expected, tol):
    log_norm, means, variances = expected
    for (v, message), mean, variance in zip(cavity.items(), means, variances):
        assert type(projection[v]) is type(message)
        assert projection[v].id == message.id
        assert abs(projection[v].mean - mean) < tol * np.sqrt(variance)
        assert projection[v].variance == pytest.approx(variance, rel=tol)
    assert projection.log_norm == pytest.approx(log_norm, abs=tol)


GAMMA_FACTORS = [
    lambda x: normal_logpdf(1.0, x, 0.5),
    lambda x: normal_logpdf(4.0, x, 1.0),
    # A count of 3 above a background of 2
    lambda x: 3 * np.log(x + 2) - x,
]
BETA_FACTORS = [
    lambda x: normal_logpdf(0.3, x, 0.2),
    lambda x: normal_logpdf(0.9, x, 0.05),
    # 5 of 7 trials, a tenth of which are reported wrongly
    lambda x: 5 * np.log(0.05 + 0.9 * x) + 2 * np.log(0.95 - 0.9 * x),
]


@pytest.mark.parametrize(
    "message, function",
    [
        (GammaMessage(*parameters), function)
        for parameters in [(0.5, 0.5), (1.0, 1.0), (2.0, 0.5), (20.0, 4.0)]
        for function in GAMMA_FACTORS
    ]
    + [
        (BetaMessage(*parameters), function)
        for parameters in [(0.5, 0.5), (1.0, 1.0), (1.5, 8.0), (20.0, 10.0)]
        for function in BETA_FACTORS
    ],
)
def test__one_parameter(message, function):
    cavity = {x: message}
    projection, status = project(function, cavity)

    assert status.success and status.updated
    assert_moments(projection, cavity, exact(function, cavity, 40001), tol=2e-3)


@pytest.mark.parametrize(
    "message, function",
    [
        (GammaMessage(5.0, 2.0), GAMMA_FACTORS[2]),
        (BetaMessage(2.0, 3.0), BETA_FACTORS[2]),
    ],
)
def test__laplace_alone_is_less_accurate(message, function):
    """
    The mode and curvature in log or logit space, without the integration.
    """
    cavity = {x: message}
    expected = exact(function, cavity, 40001)
    projection, status = project(
        function, cavity, af.LaplaceOptimiser(n_gauss_hermite=0)
    )

    assert status.success
    assert_moments(projection, cavity, expected, tol=0.05)
    with pytest.raises(AssertionError):
        assert_moments(projection, cavity, expected, tol=2e-3)


@pytest.mark.parametrize("alpha", [0.3, 1.0, 40.0])
def test__laplace_alone_is_exact_for_the_family(alpha):
    """
    A tilted density that is a Gamma or Beta density, however skewed.
    """
    optimiser = af.LaplaceOptimiser(n_gauss_hermite=0)
    projection, _ = project(
        lambda x: 4 * np.log(x) - 0.5 * x, {x: GammaMessage(alpha, 2.0)}, optimiser
    )
    assert projection[x].alpha == pytest.approx(alpha + 4, rel=1e-3)
    assert projection[x].beta == pytest.approx(2.5, rel=1e-3)

    projection, _ = project(
        lambda x: 4 * np.log(x) + 3 * np.log(1 - x),
        {x: BetaMessage(alpha, 2.0)},
        optimiser,
    )
    assert projection[x].alpha == pytest.approx(alpha + 4, rel=1e-3)
    assert projection[x].beta == pytest.approx(5.0, rel=1e-3)
    assert projection.log_norm == pytest.approx(
        special.betaln(alpha + 4, 5.0) - special.betaln(alpha, 2.0), abs=1e-4
    )


@pytest.mark.parametrize(
    "cavity, function",
    [
        (
            {x: GammaMessage(3.0, 1.0), y: NormalMessage(1.0, 1.0)},
            lambda x, y: normal_logpdf(3.0, x + y, 0.5),
        ),
        (
            {x: GammaMessage(3.0, 1.0), y: BetaMessage(2.0, 3.0)},
            lambda x, y: 5 * np.log(x * y) - 4 * x * y,
        ),
    ],
    ids=["gamma-normal", "gamma-beta"],
)
def test__two_parameters(cavity, function):
    projection, status = project(function, cavity)

    assert "n_nodes" in status.messages[-1]
    assert_moments(projection, cavity, exact(function, cavity, 1501), tol=5e-3)


@pytest.mark.parametrize(
    "cavity, function",
    [
        # Along a curve, as x + y is known well
        (
            {x: GammaMessage(1.0, 1.0), y: NormalMessage(1.0, 1.0)},
            lambda x, y: normal_logpdf(3.0, x + y, 0.1),
        ),
        # A Poisson count of zero, whose y is far from a Gaussian given x
        (
            {x: GammaMessage(1.0, 1.0), y: NormalMessage(0.0, 2.0)},
            lambda x, y: -x * np.exp(y),
        ),
        # Zero density at some points, which has no part in the curvature at the mode
        (
            {x: GammaMessage(2.0, 0.3), y: GammaMessage(2.0, 1.0)},
            lambda x, y: np.where(x > y, 0.0, -np.inf),
        ),
        # Two peaks
        (
            {x: GammaMessage(3.0, 1.0), y: GammaMessage(3.0, 1.0)},
            lambda x, y: np.logaddexp(
                -50 * ((x - 2) ** 2 + (y - 4) ** 2), -50 * ((x - 4) ** 2 + (y - 2) ** 2)
            ),
        ),
    ],
    ids=["curved", "count of zero", "order", "two peaks"],
)
def test__two_parameters_far_from_a_gaussian(cavity, function):
    projection, status = project(function, cavity)
    assert status.success
    assert_moments(projection, cavity, exact(function, cavity, 4001), tol=0.02)


# Changes at the level of rounding, some of which made a matrix singular
@pytest.mark.parametrize(
    "change",
    [0.0, 1.04900117153039717e-11, 3.64572396186075721e-12, 1.89053381793533066e-10],
)
def test__scale_of_two_other_variables(change):
    # The width of q - m goes to zero with x: no lattice with fixed axes covers it
    z = g.Variable("z")
    cavity = {
        x: GammaMessage(1.0, 1.0),
        y: NormalMessage(0.0, 3.0),
        z: NormalMessage(1.0, 1.0),
    }

    def function(x, y, z):
        return normal_logpdf(z, y, x) * (1 + change)

    dist = MeanField(cavity)
    projection, status = af.LaplaceOptimiser().optimise(
        FactorApproximation(g.Factor(function, x, y, z), dist, dist, dist)
    )

    # With y and z integrated out
    u = np.linspace(-40, 6, 200001)
    weights = u - np.exp(u) + normal_logpdf(1.0, 0.0, np.sqrt(10 + np.exp(2 * u)))
    log_norm = np.log(np.sum(np.exp(weights)) * (u[1] - u[0]))
    weights = np.exp(weights) / np.sum(np.exp(weights))
    mean = weights @ np.exp(u)
    variance = weights @ (np.exp(u) - mean) ** 2

    assert status.success
    assert "kept" not in status.messages[-1]
    assert projection[x].mean == pytest.approx(mean, abs=0.01)
    assert projection[x].variance == pytest.approx(variance, rel=0.02)
    assert projection.log_norm == pytest.approx(log_norm, abs=0.01)


@pytest.mark.parametrize("width", [0.05, 0.3])
def test__scale_of_a_variable_with_two_peaks(width):
    """
    The sign of ``m`` is not determined. The second peak is easy to find where the scale is
    wide, and has to be followed to where it is narrow.
    """
    projection, status = project(
        lambda s, m: normal_logpdf(1.0, m**2, width * s + 1e-3),
        {x: GammaMessage(1.0, 1.0), y: NormalMessage(0.0, 1.0)},
    )
    u, m = np.linspace(-14.0, 4.0, 1201)[:, None], np.linspace(0.0, 6.0, 40001)
    s = np.exp(u)
    # Half of the plane, as the density is even in `m`
    weights = 2 * np.exp(
        normal_logpdf(1.0, m**2, width * s + 1e-3) + normal_logpdf(m) - s + u
    )
    total = weights.sum()
    mean = (weights * s).sum() / total
    variance = (weights * (s - mean) ** 2).sum() / total

    assert "kept" not in status.messages[-1]
    assert projection[x].mean == pytest.approx(mean, rel=1e-3)
    assert projection[x].variance == pytest.approx(variance, rel=1e-3)
    assert projection[y].mean == pytest.approx(0.0, abs=1e-3)
    assert projection[y].variance == pytest.approx(
        (weights * m**2).sum() / total, rel=1e-3
    )


@pytest.mark.parametrize(
    "centres, widths, log_weights",
    [
        ((0.76, 0.95, 1.86), (0.15, 0.15, 1.0), (1.9, 1.1, -1.1)),
        ((-1.0, 0.6), (1.0, 0.05), (0.0, 0.0)),
    ],
)
def test__scale_of_a_variable_with_peaks_of_different_widths(
    centres, widths, log_weights
):
    """
    A search for a peak can end on the side of a wide one, which is no peak to follow, or
    step over a narrow one.
    """
    centres, widths, log_weights = map(np.array, (centres, widths, log_weights))

    projection, status = project(
        lambda s, m: special.logsumexp(
            log_weights + normal_logpdf(m, centres, widths * s + 1e-3)
        ),
        {x: GammaMessage(1.0, 1.0), y: NormalMessage(0.0, 1.0)},
    )
    # Each component times the cavity of `m` is a Gaussian
    s = np.exp(np.linspace(-25.0, 4.0, 20001))[:, None]
    variances = (widths * s + 1e-3) ** 2
    weights = s * np.exp(
        log_weights - s + normal_logpdf(centres, 0.0, np.sqrt(1 + variances))
    )
    weights /= weights.sum()
    means = centres / (1 + variances)
    mean_s, mean_m = (weights * s).sum(), (weights * means).sum()
    square = (weights * (means**2 + variances / (1 + variances))).sum()

    assert "kept" not in status.messages[-1]
    assert projection[x].mean == pytest.approx(mean_s, rel=2e-3)
    assert projection[x].variance == pytest.approx(
        (weights * (s - mean_s) ** 2).sum(), rel=2e-3
    )
    assert projection[y].mean == pytest.approx(mean_m, abs=2e-3)
    assert projection[y].variance == pytest.approx(square - mean_m**2, rel=2e-3)


def test__scale_of_a_variable_with_peaks_that_move():
    """
    Looking for the peaks must leave enough of the budget for the sum itself.

    The sum is only as accurate as its own tolerance here, and rounding decides where
    within it the result is.
    """

    def log_density(s, m):
        width = 0.1 * s + 1e-3
        return np.logaddexp(
            normal_logpdf(m, np.sin(3 * s) + 0.1, width),
            normal_logpdf(m, -1.0 - s, width),
        )

    projection, status = project(
        log_density, {x: GammaMessage(1.0, 1.0), y: NormalMessage(0.0, 1.0)}
    )
    u, m = np.linspace(-9.0, 3.5, 2001)[:, None], np.linspace(-9.0, 5.0, 8001)
    s = np.exp(u)
    weights = np.exp(log_density(s, m) + normal_logpdf(m) - s + u)
    weights /= weights.sum()
    mean_s, mean_m = (weights * s).sum(), (weights * m).sum()

    assert "kept" not in status.messages[-1]
    assert projection[x].mean == pytest.approx(mean_s, rel=0.01)
    assert projection[x].variance == pytest.approx(
        (weights * (s - mean_s) ** 2).sum(), rel=0.02
    )
    assert projection[y].mean == pytest.approx(mean_m, abs=0.01)
    assert projection[y].variance == pytest.approx(
        (weights * (m - mean_m) ** 2).sum(), rel=0.02
    )


@pytest.mark.parametrize("n", [40, 65])
@pytest.mark.parametrize(
    "function",
    [
        lambda z: -0.5 * np.sum((np.diff(np.log(z)) / 0.05) ** 2),
        lambda z: normal_logpdf(4.05, np.mean(z), 0.03),
    ],
)
def test__a_large_array_that_is_not_independent(n, function):
    """
    With this many elements a std in each of them takes the density far below its peak.
    """
    z = g.Variable("z", g.Plate())
    _, status = project(
        function, {z: GammaMessage(np.full(n, 400.0), np.full(n, 100.0))}
    )
    assert "Laplace projection kept" in status.messages[-1]


def test__more_elements_than_the_hessian_takes():
    n = 70
    dist = MeanField({x: GammaMessage(np.full(n, 2.0), np.full(n, 0.5))})
    projection, status = af.LaplaceOptimiser().optimise(
        FactorApproximation(
            g.Factor(lambda x: np.sum(normal_logpdf(3.0, x, 1.0)), x),
            dist,
            dist,
            dist,
        )
    )
    _, mean, variance = exact(
        lambda x: normal_logpdf(3.0, x, 1.0), {x: GammaMessage(2.0, 0.5)}, 200001
    )

    assert status.success
    assert projection[x].mean == pytest.approx(np.full(n, mean[0]), abs=0.01)
    assert projection[x].variance == pytest.approx(np.full(n, variance[0]), rel=0.02)


@pytest.mark.parametrize(
    "message, function",
    [
        # The width of the likelihood in x is far below that of the message
        (GammaMessage(2.0, 0.02), lambda x: normal_logpdf(1.0, x, 0.05)),
        (BetaMessage(1.0, 1.0), lambda x: normal_logpdf(0.9, x, 0.01)),
        (BetaMessage(1.0, 1.0), lambda x: normal_logpdf(0.5, x, 0.003)),
        # The density of log x is far from a parabola within a step of the search
        (GammaMessage(0.2, 1.0), lambda x: normal_logpdf(4.0, x, 1.0)),
        # x rounds to 1 in the tail
        (BetaMessage(1.0, 0.2), lambda x: normal_logpdf(0.9, x, 0.05)),
    ],
)
def test__hard_searches(message, function):
    cavity = {x: message}
    projection, status = project(function, cavity)
    assert status.success and status.updated
    # A finer grid, as the exact density is narrow
    expected = exact(function, cavity, 400001)
    assert_moments(projection, cavity, expected, tol=2e-3)


def test__quadrature_that_does_not_apply_is_reported(caplog):
    """
    Four Gamma variables that are coupled: too many for the rules.
    """
    cavity = {v: GammaMessage(1.0, 1.0) for v in g.variables("p, q, r, s")}
    factor = g.Factor(
        lambda *args: normal_logpdf(6.0, sum(args), 0.5), *cavity, name="factor"
    )
    dist = MeanField(cavity)
    optimiser = af.LaplaceOptimiser()
    for _ in range(2):
        _, status = optimiser.optimise(FactorApproximation(factor, dist, dist, dist))
        assert status.success
        assert "Laplace projection kept" in status.messages[-1]
    warnings = [r for r in caplog.records if "not its mean and variance" in r.message]
    assert len(warnings) == 1


def test__array_of_variables():
    z = g.Variable("z", g.Plate())
    alpha, beta = np.array([4.0, 9.0, 1.0, 0.5, 2.0]), np.array([1.0, 2.0, 1.0, 0.1, 3.0])
    function = GAMMA_FACTORS[1]
    projection, status = project(
        lambda z: np.sum(function(z)), {z: GammaMessage(alpha, beta)}
    )
    log_norm = 0.0
    for i in range(len(alpha)):
        log_norm_i, (mean,), (variance,) = exact(
            function, {x: GammaMessage(alpha[i], beta[i])}, 20001
        )
        log_norm += log_norm_i
        assert projection[z].mean[i] == pytest.approx(mean, rel=2e-3)
        assert projection[z].variance[i] == pytest.approx(variance, rel=5e-3)
    assert projection.log_norm == pytest.approx(log_norm, abs=5e-3)


@pytest.mark.parametrize("scale", [1e-9, 1e9])
def test__units(scale):
    """
    A forward difference of 1e-8 in x says nothing about a rate of 1e-9.
    """
    function = GAMMA_FACTORS[1]
    reference, _ = project(function, {x: GammaMessage(2.0, 0.5)})
    projection, status = project(
        lambda x: function(x / scale), {x: GammaMessage(2.0, 0.5 / scale)}
    )
    assert status.success
    assert projection[x].mean / scale == pytest.approx(reference[x].mean, rel=1e-6)
    assert projection[x].std / scale == pytest.approx(reference[x].std, rel=1e-6)


def test__factor_with_its_own_gradient():
    """
    The chain rule from x to its log and logit, against finite differences.
    """
    cavity = {x: GammaMessage(3.0, 1.0), y: BetaMessage(2.0, 3.0)}

    def function(x, y):
        return 5 * np.log(x * y) - 4 * x * y

    def jacobian(x, y):
        return function(x, y), (5 / x - 4 * y, 5 / y - 4 * x)

    numerical, _ = project(function, cavity)
    analytic, _ = project(function, cavity, factor_jacobian=jacobian)
    for v in cavity:
        assert analytic[v].mean == pytest.approx(numerical[v].mean, rel=1e-4)
        assert analytic[v].variance == pytest.approx(numerical[v].variance, rel=1e-4)


def test__deterministic_output():
    """
    The output takes the value and linearised variance of the factor at the mode of x.
    """
    factor = g.Factor(lambda x: x**2, x, factor_out=y, name="factor")
    dist = MeanField({x: GammaMessage(400.0, 200.0), y: GammaMessage(9.0, 1.0)})
    projection, status = af.LaplaceOptimiser().optimise(
        FactorApproximation(factor, dist, dist, dist)
    )
    assert status.success
    assert projection[y].mean == pytest.approx(projection[x].mean ** 2, rel=0.01)
    assert projection[y].std == pytest.approx(
        2 * projection[x].mean * projection[x].std, rel=0.01
    )


def test__moments_projection():
    """
    A Gamma variable is an inner one of `projection="moments"`, next to a bounded one: a
    Laplace fit at each node, so not as accurate as the integration above.
    """
    cavity = {
        x: GammaMessage(30.0, 20.0),
        y: TruncatedNormalMessage(1.0, 1.0, lower_limit=0.0, upper_limit=np.inf),
    }
    projection, status = project(
        lambda x, y: normal_logpdf(2.0, x * y, 0.5),
        cavity,
        af.LaplaceOptimiser(projection="moments"),
    )
    assert status.success and "moments: " in status.messages[-1]

    def integral(power):
        return integrate.dblquad(
            lambda b, a: a**power
            * stats.norm.pdf(2.0, a * b, 0.5)
            * stats.gamma.pdf(a, 30.0, scale=1 / 20.0)
            * stats.norm.pdf(b, 1.0, 1.0),
            0.3,
            4.0,
            0.0,
            7.0,
        )[0]

    total, first, second = (integral(n) for n in range(3))
    mean, variance = first / total, second / total - (first / total) ** 2
    assert abs(projection[x].mean - mean) < 0.15 * np.sqrt(variance)
    assert projection[x].variance == pytest.approx(variance, rel=0.1)


@pytest.mark.parametrize(
    "name, message",
    [
        ("LogMessage", GammaMessage(np.array([0.4, 3.0]), np.array([2.0, 0.1]))),
        ("LogitMessage", BetaMessage(np.array([0.4, 30.0]), np.array([2.0, 0.6]))),
    ],
)
def test__coordinates(name, message):
    from autofit.graphical.laplace import unconstrained

    cls = getattr(unconstrained, name)
    matched = cls.like(message).matched()
    assert matched.alpha == pytest.approx(message.alpha)
    assert matched.beta == pytest.approx(message.beta)

    u, h = np.array([-1.3, 0.8]), 1e-6
    assert cls.to_unconstrained(cls.to_physical(u)) == pytest.approx(u)
    derivative = (cls.to_physical(u + h) - cls.to_physical(u - h)) / (2 * h)
    log_det, gradient = cls.log_det(u)
    assert np.exp(log_det) == pytest.approx(derivative)
    assert gradient == pytest.approx(
        (cls.log_det(u + h)[0] - cls.log_det(u - h)[0]) / (2 * h)
    )


def test__improper_start():
    """
    A product of messages need not be a proper density. The fit starts elsewhere.
    """
    cavity = MeanField({x: GammaMessage(2.0, 0.5)})
    factor = g.Factor(GAMMA_FACTORS[1], x, name="factor")
    improper = MeanField({x: GammaMessage(-0.5, 0.2)})
    projection, status = af.LaplaceOptimiser().optimise(
        FactorApproximation(factor, cavity, improper, improper)
    )
    reference, _ = project(GAMMA_FACTORS[1], {x: GammaMessage(2.0, 0.5)})
    assert status.success
    assert projection[x].mean == pytest.approx(reference[x].mean, rel=1e-4)


def test__failed_fit_keeps_the_message():
    def function(x):
        return 0.0 if x == 1.0 else np.nan

    dist = MeanField({x: GammaMessage(2.0, 2.0)})
    factor = g.Factor(function, x, name="factor")
    projection, status = af.LaplaceOptimiser().optimise(
        FactorApproximation(factor, dist, dist, dist)
    )
    assert not status.success
    assert projection is dist


@pytest.mark.parametrize(
    "prior, conjugate, function",
    [
        (
            GammaMessage(2.0, 0.5),
            lambda: g.PoissonCountFactor(x, counts=[4, 7], name="counts"),
            GAMMA_FACTORS[1],
        ),
        (
            BetaMessage(2.0, 1.5),
            lambda: g.BinomialFactor(x, successes=[1, 1, 0], name="trials"),
            BETA_FACTORS[0],
        ),
    ],
    ids=["gamma", "beta"],
)
def test__ep(prior, conjugate, function):
    """
    A graph with a prior, an exact factor and one that only Laplace can fit. With two
    conjugate factors EP has one approximation left, which matches the moments.
    """
    conjugate = conjugate()
    graph = g.FactorGraph(
        [prior.as_factor(x, name="prior"), conjugate, g.Factor(function, x, name="f")]
    )
    approx = g.EPMeanField.from_approx_dists(graph, {x: type(prior)(1.5, 1.5)})
    optimiser = g.EPOptimiser.from_meanfield(
        approx, default_optimiser=af.LaplaceOptimiser(), paths=False
    )
    assert sum(
        isinstance(o, ExactFactorFit) for o in optimiser.factor_optimisers.values()
    ) == 2
    result = optimiser.run(approx, max_steps=5)

    log_evidence, (mean,), (variance,) = exact(
        lambda value: np.sum(
            [
                function(value),
                np.vectorize(lambda v: float(conjugate({x: v}).log_value))(value),
            ],
            axis=0,
        ),
        {x: prior},
        4001,
    )
    assert result.mean_field[x].mean == pytest.approx(mean, rel=2e-3)
    assert result.mean_field[x].variance == pytest.approx(variance, rel=5e-3)
    assert result.log_evidence == pytest.approx(log_evidence, abs=5e-3)


def test__lost_gradient_is_reported():
    def function(x):
        return float(np.float32(-10) * (np.float32(x) - np.float32(5)) ** 2)

    projection, status = project(function, {x: GammaMessage(3.0, 1.0)})
    assert status.flag is StatusFlag.FAILURE
    assert "gradient of factor factor is exactly zero" in status.messages[-1]


@pytest.mark.parametrize("message", [GammaMessage(3.0, 2.0), BetaMessage(3.0, 2.0)])
def test__from_mode_takes_a_mean_and_a_variance(message):
    result = message.from_mode(
        message.mean, message.variance, lower_limit=-np.inf, upper_limit=np.inf
    )
    assert result.alpha == pytest.approx(message.alpha)
    assert result.beta == pytest.approx(message.beta)


def test__number_of_nodes():
    assert af.LaplaceOptimiser(n_gauss_hermite=0).n_gauss_hermite == 0
    with pytest.raises(ValueError, match="0 or at least 6"):
        af.LaplaceOptimiser(n_gauss_hermite=3)
