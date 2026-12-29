"""
``EPMeanField.log_evidence`` against evidences known exactly or by quadrature
(PyAutoFit#1864).

It was wrong wherever three or more messages met at a variable, as they do at any
parameter shared by two datasets, and wherever updates were damped.
"""

import numpy as np
import pytest
from scipy.stats import norm, qmc

import autofit as af
import autofit.graphical as g
from autofit.graphical.expectation_propagation.factor_optimiser import (
    AbstractFactorOptimiser,
)
from autofit.graphical.mean_field import MeanField
from autofit.graphical.utils import Status, StatusFlag
from autofit.messages.normal import NormalMessage

# (mean, sigma) of normalised Gaussian factors of one variable.
SITES = ((0.0, 1.0), (0.4, 0.2), (-0.1, 0.4), (0.2, 0.7))

GRID = np.linspace(-15.0, 15.0, 30001)


def _log_integral(*densities, x=GRID):
    return np.log(np.trapezoid(np.prod(densities, axis=0), x))


def _exact(sites):
    return _log_integral(*(norm.pdf(GRID, *site) for site in sites))


def _update(approx, factor, tilted, delta=1.0):
    """
    One EP update of ``factor``; ``tilted`` maps its cavity to the fitted distribution.
    """
    factor_approx = approx.factor_approximation(factor)
    return approx.project_mean_field(
        tilted(factor_approx.cavity_dist), factor_approx, delta=delta
    )


def _gaussian_update(variable, message):
    def tilted(cavity):
        return MeanField(
            {variable: cavity[variable] * message},
            log_norm=float(message.log_normalisation(cavity[variable])),
        )

    return tilted


def _gaussian_sites_evidence(sites, sweeps, delta=1.0):
    x = g.Variable("x")
    messages = [NormalMessage(*site) for site in sites]
    factors = [g.Factor(m, x, name=f"f{i}") for i, m in enumerate(messages)]
    approx = g.EPMeanField.from_approx_dists(
        g.FactorGraph(factors), {x: NormalMessage(0.0, 5.0)}
    )
    for _ in range(sweeps):
        for factor, message in zip(factors, messages):
            approx, _status = _update(
                approx, factor, _gaussian_update(x, message), delta=delta
            )
    return approx.log_evidence


@pytest.mark.parametrize("n_sites", [2, 3, 4])
def test_gaussian_sites(n_sites):
    """
    Two sweeps: the first update is made against a start-point cavity, and its site is
    already exact, but the second sweep checks that nothing drifts.
    """
    sites = SITES[:n_sites]
    exact = _exact(sites)

    assert _gaussian_sites_evidence(sites, sweeps=1) == pytest.approx(exact, abs=1e-6)
    assert _gaussian_sites_evidence(sites, sweeps=2) == pytest.approx(exact, abs=1e-6)


@pytest.mark.parametrize("n_sites", [2, 3, 4])
def test_damped_updates_converge_to_the_evidence(n_sites):
    sites = SITES[:n_sites]

    assert _gaussian_sites_evidence(sites, sweeps=40, delta=0.5) == pytest.approx(
        _exact(sites), abs=1e-6
    )


@pytest.mark.parametrize("extra", [(), ((1.0, 0.5),), ((1.0, 0.5), (0.8, 0.6))])
def test_factor_of_two_variables(extra):
    """
    One non-Gaussian factor of two variables and otherwise Gaussian factors: its cavity
    is exact, so the EP evidence is too.
    """
    x, y = g.Variable("x"), g.Variable("y")
    grid = np.linspace(-8.0, 8.0, 801)
    X, Y = np.meshgrid(grid, grid, indexing="ij")
    area = (grid[1] - grid[0]) ** 2
    likelihood = norm.pdf(1.5, X * np.exp(Y / 2.0), 0.5)

    gaussians = [(x, (0.0, 1.0)), (y, (0.0, 1.0))] + [(x, site) for site in extra]
    factors = [
        g.Factor(NormalMessage(*site), v, name=f"f{i}")
        for i, (v, site) in enumerate(gaussians)
    ]
    joint = g.Factor(lambda a, b: 0.0, x, y, name="joint")

    def joint_update(cavity):
        p = (
            likelihood
            * norm.pdf(X, cavity[x].mean, cavity[x].sigma)
            * norm.pdf(Y, cavity[y].mean, cavity[y].sigma)
        )
        log_z = np.log(p.sum() * area)
        p /= p.sum()
        messages = {}
        for v, values in ((x, X), (y, Y)):
            mean = (p * values).sum()
            messages[v] = NormalMessage(
                mean, np.sqrt((p * (values - mean) ** 2).sum())
            )
        return MeanField(messages, log_norm=log_z)

    approx = g.EPMeanField.from_approx_dists(
        g.FactorGraph(factors + [joint]),
        {x: NormalMessage(0.0, 3.0), y: NormalMessage(0.0, 3.0)},
    )
    for _ in range(2):
        for factor, (v, site) in zip(factors, gaussians):
            approx, _status = _update(
                approx, factor, _gaussian_update(v, NormalMessage(*site))
            )
        approx, status = _update(approx, joint, joint_update)
        assert status.flag == StatusFlag.SUCCESS

    posterior = likelihood * np.prod(
        [norm.pdf(X if v is x else Y, *site) for v, site in gaussians], axis=0
    )
    assert approx.log_evidence == pytest.approx(
        np.log(posterior.sum() * area), abs=1e-6
    )


def test_truncated_messages():
    """
    The tolerance allows for the projection of a truncated message, which is numerical.
    """
    prior = af.TruncatedGaussianPrior(1.0, 0.5, 0.0, 2.0)
    grid = np.linspace(1e-6, 2.0 - 1e-6, 20001)
    densities = [
        np.exp(prior.message.logpdf(grid)),
        norm.pdf(grid, 1.6, 0.5),
        norm.pdf(grid, 0.2, 0.6),
    ]
    factors = [g.Factor(lambda v: 0.0, prior, name=f"f{i}") for i in range(3)]
    approx = g.EPMeanField.from_approx_dists(
        g.FactorGraph(factors), {prior: prior.message ** (1.0 / 3.0)}
    )

    def quadrature_update(density):
        def tilted(cavity):
            weights = density * np.exp(cavity[prior].logpdf(grid))
            return MeanField(
                {prior: cavity[prior].project(grid, np.log(weights))},
                log_norm=_log_integral(weights, x=grid),
            )

        return tilted

    for _ in range(15):
        for factor, density in zip(factors, densities):
            approx, _status = _update(approx, factor, quadrature_update(density))

    assert approx.log_evidence == pytest.approx(
        _log_integral(*densities, x=grid), abs=0.01
    )


def test_exact_updates_of_message_factors():
    """
    Messages used directly as factors, updated through ``calc_exact_update``.
    """
    x = g.Variable("x")
    factors = [
        NormalMessage(*site).as_factor(x, name=f"f{i}")
        for i, site in enumerate(SITES[:3])
    ]
    approx = g.EPMeanField.from_approx_dists(
        g.FactorGraph(factors), {x: NormalMessage(0.0, 5.0)}
    )
    approx = g.EPOptimiser.from_meanfield(approx).run(approx, max_steps=3)

    assert approx.log_evidence == pytest.approx(_exact(SITES[:3]), abs=1e-6)


def test_laplace_updates():
    x = g.Variable("x")
    factors = [
        g.Factor(
            lambda v, site=site: float(np.sum(norm.logpdf(v, *site))),
            x,
            name=f"f{i}",
        )
        for i, site in enumerate(SITES[:3])
    ]
    approx = g.EPMeanField.from_approx_dists(
        g.FactorGraph(factors), {x: NormalMessage(0.0, 5.0)}
    )
    approx = g.EPOptimiser(
        approx.factor_graph,
        default_optimiser=g.LaplaceOptimiser(),
        ep_history=af.EPHistory(kl_tol=None),
    ).run(approx, max_steps=4)

    assert approx.log_evidence == pytest.approx(_exact(SITES[:3]), abs=1e-3)


@pytest.mark.parametrize("delta", [1.0, 0.5])
def test_scale_matches_the_message_kept(delta):
    """
    One variable's projection is wider than its cavity and is reverted. The scale still
    makes the factor's message integrate against the cavity to the factor's evidence.
    """
    v, w = g.Variable("v"), g.Variable("w")
    cavity = MeanField({v: NormalMessage(0.0, 1.0), w: NormalMessage(0.0, 1.0)})
    last = MeanField(
        {v: NormalMessage(0.0, 2.0), w: NormalMessage(0.0, 2.0)}, log_norm=-3.0
    )
    tilted = MeanField(
        {v: NormalMessage(0.0, 3.0), w: NormalMessage(0.0, 0.5)}, log_norm=-7.0
    )

    site, status = tilted.update_factor_mean_field(cavity, last, delta=delta)

    assert status.flag == StatusFlag.BAD_PROJECTION
    assert site[v].sigma == pytest.approx(2.0)
    assert site[w].sigma != pytest.approx(2.0)
    assert site.log_norm + sum(
        _log_integral(
            norm.pdf(GRID, site[u].mean, site[u].sigma), norm.pdf(GRID, 0.0, 1.0)
        )
        for u in (v, w)
    ) == pytest.approx(-7.0, abs=1e-6)


def test_update_invalid_keeps_log_norm():
    v = g.Variable("v")
    mean_field = MeanField({v: NormalMessage(0.0, 1.0)}, log_norm=-7.0)

    assert mean_field.update_invalid(mean_field).log_norm == -7.0


class GaussianLikelihood(af.Analysis):
    def __init__(self, mean, sigma):
        super().__init__()
        self.mean = mean
        self.sigma = sigma

    def log_likelihood_function(self, instance):
        return -0.5 * ((instance.centre - self.mean) / self.sigma) ** 2


class CubeSearch(AbstractFactorOptimiser):
    """
    A deterministic stand-in for a nested-sampling factor search: an even unit cube
    mapped through the cavity, whose mean likelihood is the evidence.
    """

    def optimise(self, factor_approx, status=Status()):
        factor = factor_approx.factor
        model = factor.prior_model.mapper_from_prior_arguments(
            {
                prior: prior.with_message(message)
                for prior, message in factor_approx.cavity_dist.arguments.items()
            }
        )
        # As a search does before it samples: otherwise every instance built below looks
        # the model's priors up again.
        model.freeze()
        (prior,) = model.priors_ordered_by_id
        cube = qmc.Sobol(1, seed=1).random_base2(12)
        samples = af.PriorVectorized(model=model)(cube)
        log_likelihoods = np.array(
            [
                factor.analysis.log_likelihood_function(model.instance_from_vector(row))
                for row in samples
            ]
        )
        return (
            MeanField.from_priors(
                [prior.project(samples[:, 0], log_likelihoods)],
                log_norm=np.log(np.mean(np.exp(log_likelihoods))),
            ),
            status,
        )


def test_shared_uniform_prior():
    """
    The case EP is used for: datasets sharing a parameter with a ``UniformPrior``,
    through the declarative interface.
    """
    lower, upper = 0.0, 2.5
    likelihoods = ((1.6, 0.2), (1.2, 0.4), (1.4, 0.3))
    shared = af.UniformPrior(lower, upper)
    factor_graph_model = g.FactorGraphModel(
        *(
            g.AnalysisFactor(
                af.Model(af.ex.Gaussian, centre=shared, normalization=1.0, sigma=1.0),
                analysis=GaussianLikelihood(*likelihood),
            )
            for likelihood in likelihoods
        )
    )
    approx = g.EPOptimiser(
        factor_graph_model.graph,
        default_optimiser=af.LaplaceOptimiser(),
        factor_optimisers={
            factor: CubeSearch() for factor in factor_graph_model.model_factors
        },
        ep_history=af.EPHistory(kl_tol=None),
    ).run(factor_graph_model.mean_field_approximation(), max_steps=4)

    x = np.linspace(lower, upper, 20001)
    exact = _log_integral(
        *(np.exp(-0.5 * ((x - m) / s) ** 2) for m, s in likelihoods), x=x
    ) - np.log(upper - lower)

    assert approx.log_evidence == pytest.approx(exact, abs=0.03)
