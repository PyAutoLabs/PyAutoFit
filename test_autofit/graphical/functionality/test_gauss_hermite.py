"""
Gauss-Hermite refinement of the Laplace projection (PyAutoFit#1823).

The refined moments and evidence are checked against closed forms (a probit factor
under a Gaussian cavity) and against `scipy.integrate` for skewed 1D and 2D tilted
densities.
"""
import numpy as np
import pytest
from scipy import integrate, stats

import autofit as af
from autofit import graphical as graph
from autofit.graphical.mean_field import FactorApproximation, MeanField
from autofit.graphical.utils import StatusFlag
from autofit.mapper.identifier import Identifier
from autofit.messages.normal import LogNormalMessage, NormalMessage
from autofit.messages.truncated_normal import TruncatedNormalMessage


def _project(function, cavity, n=15, **kwargs):
    factor = graph.Factor(function, *cavity, name="factor")
    dist = MeanField(cavity)
    return af.LaplaceOptimiser(n_gauss_hermite=n, **kwargs).optimise(
        FactorApproximation(factor, dist, dist, dist)
    )


def _is_refined(status):
    return "n_nodes" in status.messages[-1]


def _probit_moments(weights, mean, variance):
    """The evidence, means and variances of Phi(w.x) N(x | mean, diag(variance))."""
    scale = np.sqrt(1 + np.sum(weights**2 * variance))
    z = np.sum(weights * mean) / scale
    evidence = stats.norm.cdf(z)
    ratio = stats.norm.pdf(z) / evidence
    return (
        np.log(evidence),
        mean + variance * weights * ratio / scale,
        variance - (variance * weights / scale) ** 2 * ratio * (z + ratio),
    )


def _quad_moments(log_density, *limits):
    """The evidence, means and variances of a density by `scipy.integrate`."""
    axes = [np.linspace(*limit, 801) for limit in limits]
    grid = np.meshgrid(*axes, indexing="ij")
    density = np.exp(log_density(*grid))

    def integral(g):
        value = g * density
        for axis in reversed(axes):
            value = integrate.simpson(value, x=axis)
        return value

    evidence = integral(1.0)
    means = [integral(u) / evidence for u in grid]
    variances = [
        integral((u - mean) ** 2) / evidence for u, mean in zip(grid, means)
    ]
    return np.log(evidence), np.array(means), np.array(variances)


def _assert_moments(projection, variables, expected, tol=0.01):
    log_evidence, means, variances = expected
    # Moments are matched in the base coordinates of the messages
    messages = [
        getattr(projection[v], "base_message", projection[v]) for v in variables
    ]
    for message, mean, variance in zip(messages, means, variances):
        assert abs(message.mean - mean) < tol * np.sqrt(variance)
        assert message.variance == pytest.approx(variance, rel=2 * tol)
    assert projection.log_norm == pytest.approx(log_evidence, abs=tol)


def test__gaussian_factor_is_exact():
    x = graph.Variable("x")
    projection, status = _project(
        lambda x: stats.norm.logpdf(x, 3.0, 0.5), {x: NormalMessage(1.0, 2.0)}
    )
    precision = 4.0 + 0.25

    assert _is_refined(status)
    assert status.success and status.updated
    assert projection[x].mean == pytest.approx(12.25 / precision, abs=1e-6)
    assert projection[x].variance == pytest.approx(1 / precision, rel=1e-6)
    assert projection.log_norm == pytest.approx(
        stats.norm.logpdf(3.0, 1.0, np.sqrt(4.25)), abs=1e-6
    )


def test__probit_1d_closed_form():
    x = graph.Variable("x")
    cavity = {x: NormalMessage(-1.0, 1.0)}
    function = lambda x: stats.norm.logcdf(x)
    expected = _probit_moments(np.ones(1), -np.ones(1), np.ones(1))

    projection, status = _project(function, cavity)
    assert _is_refined(status)
    _assert_moments(projection, [x], expected, tol=1e-3)


def test__probit_2d_closed_form():
    x, y = graph.variables("x, y")
    weights = np.array([1.0, -0.7])
    mean, std = np.array([-1.0, 0.5]), np.array([1.0, 0.8])
    cavity = {v: NormalMessage(m, s) for v, m, s in zip((x, y), mean, std)}
    expected = _probit_moments(weights, mean, std**2)

    projection, status = _project(
        lambda x, y: stats.norm.logcdf(weights[0] * x + weights[1] * y), cavity, n=11
    )
    assert _is_refined(status)
    _assert_moments(projection, [x, y], expected, tol=5e-3)


def _poisson(x):
    # A count of zero whose log rate is x: the tilted density is skewed to low x
    return -np.exp(x)


def test__skewed_1d():
    x = graph.Variable("x")
    cavity = {x: NormalMessage(0.0, 2.0)}
    expected = _quad_moments(
        lambda u: _poisson(u) + stats.norm.logpdf(u, 0.0, 2.0), (-25, 6)
    )

    projection, status = _project(_poisson, cavity)
    assert _is_refined(status)
    _assert_moments(projection, [x], expected)

    # The Laplace projection is not this close
    laplace, _ = _project(_poisson, cavity, n=None)
    assert abs(laplace[x].mean - expected[1][0]) > 0.25 * np.sqrt(expected[2][0])


def test__skewed_and_correlated_2d():
    x, y = graph.variables("x, y")
    cavity = {x: NormalMessage(0.0, 1.5), y: NormalMessage(0.5, 1.0)}

    def function(x, y):
        return 2 * (x + y) - np.exp(x + y) - 0.5 * np.exp(-y)

    expected = _quad_moments(
        lambda u, v: function(u, v)
        + stats.norm.logpdf(u, 0.0, 1.5)
        + stats.norm.logpdf(v, 0.5, 1.0),
        (-12, 12),
        (-8, 8),
    )
    projection, status = _project(function, cavity, n=11)
    assert _is_refined(status)
    _assert_moments(projection, [x, y], expected)


@pytest.mark.parametrize("family", ["log-normal", "uniform"])
def test__transformed_messages_use_base_coordinates(family):
    x = graph.Variable("x")
    if family == "log-normal":
        message = LogNormalMessage(-1.0, 0.8)
        to_physical = np.exp
    else:
        message = af.UniformPrior(lower_limit=0.0, upper_limit=10.0).message(-1.0, 0.8)
        to_physical = lambda u: 10.0 * stats.norm.cdf(u)

    def function(x):
        return -0.5 * (x - 1.5) ** 2 / 0.7**2

    expected = _quad_moments(
        lambda u: function(to_physical(u)) + stats.norm.logpdf(u, -1.0, 0.8), (-8, 6)
    )
    projection, status = _project(function, {x: message})

    assert _is_refined(status)
    assert type(projection[x]) is type(message)
    assert projection[x].id == message.id
    _assert_moments(projection, [x], expected)


def test__array_variable():
    x = graph.Variable("x", graph.Plate())
    means = np.array([0.0, 1.0])
    cavity = {x: NormalMessage(means, np.array([2.0, 1.0]))}
    projection, status = _project(lambda x: np.sum(_poisson(x)), cavity, n=11)

    assert _is_refined(status)
    log_evidence = 0.0
    for i, (mean, std) in enumerate(zip(means, (2.0, 1.0))):
        logz, (m,), (v,) = _quad_moments(
            lambda u: _poisson(u) + stats.norm.logpdf(u, mean, std), (-25, 6)
        )
        log_evidence += logz
        assert abs(projection[x].mean[i] - m) < 0.01 * np.sqrt(v)
        assert projection[x].variance[i] == pytest.approx(v, rel=0.02)
    assert projection.log_norm == pytest.approx(log_evidence, abs=0.01)


def test__truncated_message_with_distant_limits():
    x = graph.Variable("x")
    message = TruncatedNormalMessage(10.0, 1.0, lower_limit=0.0, upper_limit=20.0)
    function = lambda x: _poisson(x - 10.0)
    expected = _quad_moments(
        lambda u: function(u) + stats.norm.logpdf(u, 10.0, 1.0), (0, 20)
    )
    projection, status = _project(function, {x: message})

    assert _is_refined(status)
    assert (projection[x].lower_limit, projection[x].upper_limit) == (0.0, 20.0)
    _assert_moments(projection, [x], expected)


def _heavy_tailed(x):
    return -np.log(1 + (x - 2.0) ** 2 / 0.01)


def _raises_away_from_mode(x):
    if x > 2.0:
        raise ValueError("cannot be evaluated here")
    return _poisson(x)


@pytest.mark.parametrize(
    "function, message, kwargs, reason",
    [
        (_heavy_tailed, NormalMessage(0.0, 10.0), {}, "two rules disagree"),
        (
            _poisson,
            TruncatedNormalMessage(1.0, 1.0, lower_limit=-1.5, upper_limit=20.0),
            {},
            "reaches a limit of its support",
        ),
        (_raises_away_from_mode, NormalMessage(0.0, 2.0), {}, "ValueError"),
        (
            _poisson,
            NormalMessage(0.0, 2.0),
            dict(gauss_hermite_max_size=0),
            "exceed gauss_hermite_max_size=0",
        ),
    ],
)
def test__falls_back_to_laplace(function, message, kwargs, reason):
    x = graph.Variable("x")
    projection, status = _project(function, {x: message}, **kwargs)
    laplace, laplace_status = _project(function, {x: message}, n=None)

    assert reason in status.messages[-1]
    assert "Laplace projection kept" in status.messages[-1]
    assert status.flag is laplace_status.flag is StatusFlag.SUCCESS
    assert projection[x].mean == laplace[x].mean
    assert projection[x].variance == laplace[x].variance
    assert float(projection.log_norm) == float(laplace.log_norm)


def test__deterministic_variables_fall_back():
    x, z = graph.variables("x, z")
    factor = graph.Factor(lambda x: 2.0 * x, x, factor_out=z, name="factor")
    dist = MeanField({x: NormalMessage(0.0, 1.0), z: NormalMessage(1.0, 1.0)})
    _, status = af.LaplaceOptimiser(n_gauss_hermite=9).optimise(
        FactorApproximation(factor, dist, dist, dist)
    )
    assert "deterministic variables" in status.messages[-1]


def test__failed_mode_is_not_refined():
    x = graph.Variable("x")
    _, status = _project(lambda x: 0.5 * x**2, {x: NormalMessage(0.0, 1.5)})
    assert not status.success
    assert "Gauss-Hermite" not in " ".join(status.messages)


def test__ep_recovers_the_evidence_and_moments():
    # One likelihood and one prior: EP is exact once the likelihood is projected by
    # its moments, and its evidence is the evidence of the model
    x = graph.Variable("x")
    prior = NormalMessage(0.0, 2.0)
    likelihood = graph.Factor(_poisson, x, name="likelihood")
    model = prior.as_factor(x, name="prior") * likelihood
    model_approx = graph.EPMeanField.from_approx_dists(model, {x: prior})
    result = graph.EPOptimiser.from_meanfield(
        model_approx,
        default_optimiser=af.LaplaceOptimiser(n_gauss_hermite=15),
        paths=False,
    ).run(model_approx, max_steps=5)

    log_evidence, (mean,), (variance,) = _quad_moments(
        lambda u: _poisson(u) + stats.norm.logpdf(u, 0.0, 2.0), (-25, 6)
    )
    assert result.mean_field[x].mean == pytest.approx(mean, abs=0.01)
    assert result.mean_field[x].variance == pytest.approx(variance, rel=0.02)
    assert result.log_evidence == pytest.approx(log_evidence, abs=0.01)


def test__deterministic():
    x = graph.Variable("x")
    first, _ = _project(_poisson, {x: NormalMessage(0.0, 2.0)})
    second, _ = _project(_poisson, {x: NormalMessage(0.0, 2.0)})
    assert first[x].mean == second[x].mean
    assert float(first.log_norm) == float(second.log_norm)


def test__settings():
    with pytest.raises(ValueError):
        af.LaplaceOptimiser(n_gauss_hermite=2)
    with pytest.raises(ValueError):
        af.LaplaceOptimiser(n_gauss_hermite=9, hessian="quasi")


def test__identifier():
    default = Identifier(af.LaplaceOptimiser())
    # The default must not rename the output folders of existing EP runs
    assert not any("gauss_hermite" in s for s in default.hash_list)
    assert str(default) != str(Identifier(af.LaplaceOptimiser(n_gauss_hermite=9)))


def test__peak_between_the_nodes_is_not_missed():
    # The peak lies between two nodes of either rule, which see only the floor
    x = graph.Variable("x")

    def function(x):
        return np.logaddexp(-0.5 * ((x - 1.0) / 0.1) ** 2, -3.0)

    _, status = _project(function, {x: NormalMessage(0.3, 2.0)})
    assert not _is_refined(status)
    assert "fine grid" in status.messages[-1]


def test__factor_that_is_a_lookup_table():
    x = graph.Variable("x")
    table = -0.5 * (np.linspace(-3.0, 3.0, 601) - 0.5) ** 2

    def function(x):
        return np.interp(x, np.linspace(-3.0, 3.0, 601), table) + 0 * table[int(x) * 200]

    _, status = _project(function, {x: NormalMessage(0.0, 1.0)})
    assert status.success
    assert "IndexError" in status.messages[-1]


@pytest.mark.parametrize("n", [6, 7])
def test__a_gaussian_passes_with_the_fewest_nodes(n):
    x = graph.Variable("x")
    _, status = _project(
        lambda x: -0.5 * (x - 1.0) ** 2, {x: NormalMessage(0.0, 1.0)}, n=n
    )
    assert _is_refined(status)


def test__second_mode_inside_the_cavity_is_not_missed():
    # The rule settles on one of two equal peaks, 20 widths apart
    x = graph.Variable("x")

    def function(x):
        return np.logaddexp(*(-0.5 * ((x - m) / 0.1) ** 2 for m in (-1.0, 1.0)))

    _, status = _project(function, {x: NormalMessage(0.3, 1.0)})
    assert not _is_refined(status)


@pytest.mark.parametrize("sigma", [3.0, 1e3, 1e7])
def test__wide_cavity_is_refined(sigma):
    x = graph.Variable("x")
    dist, status = _project(
        lambda x: -0.5 * ((x - 1.0) / 0.5) ** 2, {x: NormalMessage(1.0, sigma)}
    )
    assert _is_refined(status)
    if sigma > 10:
        assert dist[x].mean == pytest.approx(1.0, abs=1e-3)
        assert dist[x].sigma == pytest.approx(0.5, abs=1e-3)


def test__variable_without_a_cavity_message_is_refined():
    x, y = graph.variables("x, y")

    def function(x, y):
        return 3.0 * (x + y) - np.exp(x + y)

    start = {x: NormalMessage(0.0, 0.3), y: NormalMessage(0.0, 1.0)}
    factor = graph.Factor(function, x, y)
    cavity = graph.MeanField({x: start[x]})
    _, status = af.LaplaceOptimiser(n_gauss_hermite=11).optimise(
        graph.FactorApproximation(
            factor, cavity, graph.MeanField(start), graph.MeanField(start)
        )
    )
    assert _is_refined(status)


def test__likelihood_far_outside_the_cavity_is_cheap():
    x = graph.Variable("x")
    calls = []

    def function(x):
        calls.append(x)
        return -0.5 * ((x - 3000.0) / 0.01) ** 2

    _project(function, {x: NormalMessage(0.0, 1.0)})
    assert len(calls) < 1500
