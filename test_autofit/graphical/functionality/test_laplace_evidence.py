"""
The evidence of a Laplace update of a factor which correlates its parameters.

The projection is a product of messages. The integral of the tilted distribution is that
of the Gaussian with the whole covariance, which is smaller than the integral of one with
the same widths and no correlation.
"""

import numpy as np
import pytest
from scipy.stats import norm

import autofit as af
import autofit.graphical as g
from autofit.messages.normal import NormalMessage
from autofit.messages.truncated_normal import TruncatedNormalMessage


def _sum_factor(a, b, s, **kwargs):
    """``N(1 | a + b, s)``, or for several values of ``a`` that of their sum."""
    return g.Factor(
        lambda a, b: norm.logpdf(1.0, np.sum(a) + b, s), a, b, name="sum", **kwargs
    )


def _projection(factor, cavity, optimiser=None):
    """One Laplace fit of ``factor``, whose own message is flat."""
    cavity = g.MeanField(cavity)
    approx = g.mean_field.FactorApproximation(
        factor, cavity, g.MeanField({v: m**0.0 for v, m in cavity.items()}), cavity
    )
    projection, status = (optimiser or af.LaplaceOptimiser()).optimise(approx)
    assert status.success
    return projection


@pytest.mark.parametrize("s", [2.0, 0.5, 0.1, 0.02])
def test_ep_run(s):
    a, b = g.Variable("a"), g.Variable("b")
    graph = g.FactorGraph(
        [
            g.Factor(NormalMessage(0.0, 1.0), a, name="prior_a"),
            g.Factor(NormalMessage(0.0, 1.0), b, name="prior_b"),
            _sum_factor(a, b, s),
        ]
    )
    approx = g.EPMeanField.from_approx_dists(
        graph, {a: NormalMessage(0.0, 1.0), b: NormalMessage(0.0, 1.0)}
    )
    result = g.EPOptimiser(graph, default_optimiser=af.LaplaceOptimiser()).run(
        approx, max_steps=5
    )

    variance = 2.0 + s**2
    assert result.log_evidence == pytest.approx(
        norm.logpdf(1.0, 0.0, np.sqrt(variance)), abs=1e-6
    )
    for v in (a, b):
        assert result.mean_field[v].mean == pytest.approx(1 / variance, abs=1e-5)
        assert result.mean_field[v].std == pytest.approx(
            np.sqrt(1 - 1 / variance), rel=1e-4
        )


def test_variable_with_several_values():
    """The values of one variable are correlated too."""
    a, b = g.Variable("a", g.Plate()), g.Variable("b")
    projection = _projection(
        _sum_factor(a, b, 0.1),
        {a: NormalMessage(np.zeros(3), np.ones(3)), b: NormalMessage(0.0, 1.0)},
    )

    assert projection.log_norm == pytest.approx(
        norm.logpdf(1.0, 0.0, np.sqrt(4.0 + 0.1**2)), abs=1e-6
    )


def test_no_correlation():
    """The evidence is that of the projection where it has the whole covariance."""
    a, b = g.Variable("a"), g.Variable("b")
    projection = _projection(
        g.Factor(
            lambda a, b: norm.logpdf(1.0, a, 0.5) + norm.logpdf(2.0, b, 0.2), a, b
        ),
        {a: NormalMessage(0.0, 1.0), b: NormalMessage(0.0, 1.0)},
    )

    assert projection.log_norm == pytest.approx(
        norm.logpdf(1.0, 0.0, np.sqrt(1.25)) + norm.logpdf(2.0, 0.0, np.sqrt(1.04)),
        abs=1e-6,
    )


def test_truncated_message():
    """
    The mass of the Gaussian inside the limits of one variable depends only on its own
    width, so the evidence is exact.
    """
    a, b = g.Variable("a"), g.Variable("b")
    s = 0.2
    projection = _projection(
        _sum_factor(a, b, s),
        {
            a: TruncatedNormalMessage(0.0, 1.0, lower_limit=0.0, upper_limit=np.inf),
            b: NormalMessage(0.0, 1.0),
        },
    )

    x = np.linspace(0.0, 12.0, 200001)
    exact = np.log(
        np.trapezoid(2 * norm.pdf(x) * norm.pdf(1.0, x, np.sqrt(1 + s**2)), x)
    )
    assert projection.log_norm == pytest.approx(exact, abs=1e-5)


@pytest.mark.parametrize(
    "prior",
    [
        af.UniformPrior(lower_limit=-10.0, upper_limit=10.0),
        af.LogUniformPrior(lower_limit=0.1, upper_limit=100.0),
        af.LogGaussianPrior(mean=0.0, sigma=1.0),
    ],
)
def test_transformed_message(prior):
    """
    The correlation is the same in the coordinate of the base message, in which the
    tilted distribution is Gaussian here and so the evidence is exact.
    """
    b = g.Variable("b")
    message = prior.message
    s = 0.5
    factor = g.Factor(
        lambda a, b: norm.logpdf(1.0, message._transform(a) + b, s), prior, b, name="sum"
    )
    projection = _projection(factor, {prior: message, b: NormalMessage(0.0, 1.0)})

    assert projection.log_norm == pytest.approx(
        norm.logpdf(1.0, 0.0, np.sqrt(2.0 + s**2)), abs=2e-3
    )


def test_deterministic_variable():
    """
    The tilted distribution is a density of the free variables only: a deterministic
    variable is a function of them, so there is no integral over it.
    """
    a, b, z = (g.Variable(name) for name in "abz")
    s = 0.1
    likelihood = NormalMessage(1.0, s)
    graph = g.FactorGraph(
        [
            g.Factor(NormalMessage(0.0, 1.0), a, name="prior_a"),
            g.Factor(NormalMessage(0.0, 1.0), b, name="prior_b"),
            g.Factor(lambda a, b: a + b, a, b, factor_out=z, name="sum"),
            g.Factor(likelihood, z, name="likelihood"),
        ]
    )
    approx = g.EPMeanField.from_approx_dists(
        graph, {v: NormalMessage(0.0, 2.0) for v in (a, b, z)}
    )
    result = g.EPOptimiser(graph, default_optimiser=af.LaplaceOptimiser()).run(
        approx, max_steps=10
    )

    variance = 2.0 + s**2
    assert result.mean_field[a].mean == pytest.approx(1 / variance, abs=1e-4)
    assert result.log_evidence == pytest.approx(
        norm.logpdf(1.0, 0.0, np.sqrt(variance)), abs=1e-4
    )
