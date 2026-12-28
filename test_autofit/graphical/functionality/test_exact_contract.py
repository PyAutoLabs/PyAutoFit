"""
The contract of a factor that supplies its own exact projection
(`autofit/graphical/README.md` §3.2): what EP asks it for, and where the evidence of its
update goes.
"""

import numpy as np
import pytest
from scipy.stats import norm

import autofit as af
import autofit.graphical as g
from autofit.graphical.expectation_propagation.factor_optimiser import ExactFactorFit
from autofit.graphical.mean_field import MeanField
from autofit.messages.normal import NormalMessage

GRID = np.linspace(-15.0, 15.0, 30001)


class Probit:
    """
    The factor Phi(x), whose tilted moments against a Gaussian cavity are known.
    """

    __name__ = "probit"

    def __call__(self, x):
        return np.sum(norm.logcdf(x))

    @staticmethod
    def has_exact_projection(cavity):
        return isinstance(cavity, NormalMessage)

    @staticmethod
    def calc_exact_projection(cavity):
        mean, variance = cavity.mean, cavity.variance
        t = 1.0 / np.sqrt(1.0 + variance)
        z = mean * t
        ratio = np.exp(norm.logpdf(z) - norm.logcdf(z))
        return (
            NormalMessage(
                mean + variance * t * ratio,
                np.sqrt(variance - (variance * t) ** 2 * ratio * (z + ratio)),
                log_norm=norm.logcdf(z),
            ),
        )


def test_evidence_of_an_exact_projection():
    x = g.Variable("x")
    cavity = MeanField({x: NormalMessage(-0.4, 1.3)})

    projection = g.Factor(Probit(), x).calc_exact_projection(cavity)

    density = norm.cdf(GRID) * norm.pdf(GRID, -0.4, 1.3)
    integral = np.trapezoid(density, GRID)
    assert projection.log_norm == pytest.approx(np.log(integral), abs=1e-8)
    assert projection[x].mean == pytest.approx(
        np.trapezoid(GRID * density, GRID) / integral
    )
    assert projection[x].log_norm == 0.0


def test_the_evidence_of_a_plate_is_its_sum():
    x = g.Variable("x")
    means = np.array([-0.4, 0.3, 2.0])
    cavity = MeanField({x: NormalMessage(means, np.ones(3))})

    projection = g.Factor(Probit(), x).calc_exact_projection(cavity)

    assert projection.log_norm == pytest.approx(
        np.sum(norm.logcdf(means / np.sqrt(2.0)))
    )


def test_the_cavity_does_not_add_to_the_evidence():
    x = g.Variable("x")

    class Flat(Probit):
        def calc_exact_projection(self, cavity):
            return (cavity,)

    cavity = MeanField({x: NormalMessage(0.0, 1.0, log_norm=-7.0)})

    assert g.Factor(Flat(), x).calc_exact_projection(cavity).log_norm == 0.0
    assert cavity[x].log_norm == -7.0


def test_a_transformed_message_carries_its_evidence():
    prior = af.LogGaussianPrior(mean=0.0, sigma=1.0)

    class Scaled(Probit):
        def calc_exact_projection(self, cavity):
            return (cavity.from_natural_parameters(
                cavity.natural_parameters(), log_norm=-2.0
            ),)

    projection = g.Factor(Scaled(), prior).calc_exact_projection(
        MeanField({prior: prior.message})
    )

    assert projection.log_norm == -2.0
    assert projection[prior].base_message.log_norm == 0.0
    assert projection[prior].transforms == prior.message.transforms


def test_evidence_of_a_fit():
    """
    The evidence of a whole EP run: a probit factor with a single Gaussian prior is exact.
    """
    x = g.Variable("x")
    graph = NormalMessage(-0.4, 1.3).as_factor(x, name="prior") * g.Factor(
        Probit(), x, name="probit"
    )
    approx = g.EPMeanField.from_approx_dists(graph, {x: NormalMessage(0.0, 5.0)})

    approx = g.EPOptimiser.from_meanfield(approx, paths=False).run(approx, max_steps=5)

    density = norm.cdf(GRID) * norm.pdf(GRID, -0.4, 1.3)
    assert approx.log_evidence == pytest.approx(
        np.log(np.trapezoid(density, GRID)), abs=1e-8
    )


def test_an_exact_factor_beside_a_declarative_graph():
    """
    `FactorGraphModel` holds analyses, not low-level factors. An exact factor over a
    model's priors is added to the graph it lowers to, and given `ExactFactorFit`.
    """

    class Gaussian(af.Analysis):
        def log_likelihood_function(self, instance):
            return norm.logpdf(instance.centre, 0.5, 0.4)

    centre = af.GaussianPrior(mean=0.0, sigma=1.0)
    model = g.FactorGraphModel(
        g.AnalysisFactor(
            af.Model(af.ex.Gaussian, centre=centre, normalization=1.0, sigma=1.0),
            analysis=Gaussian(),
        )
    )
    exact = g.Factor(Probit(), centre, name="probit")
    graph = g.FactorGraph([*model.graph.factors, exact])
    approx = g.EPMeanField.from_approx_dists(graph, {centre: centre.message})

    approx = g.EPOptimiser(
        graph,
        default_optimiser=af.LaplaceOptimiser(),
        factor_optimisers={exact: ExactFactorFit()},
        paths=False,
    ).run(approx, max_steps=5)

    density = (
        norm.cdf(GRID) * norm.pdf(GRID) * norm.pdf(GRID, 0.5, 0.4)
    )
    integral = np.trapezoid(density, GRID)
    assert approx.mean_field[centre].mean == pytest.approx(
        np.trapezoid(GRID * density, GRID) / integral, abs=1e-3
    )
    assert approx.log_evidence == pytest.approx(np.log(integral), abs=1e-3)
