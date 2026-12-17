"""
EP over factors that share a ``UniformPrior`` (PyAutoFit#1861).

Two defects, each hiding the other:

- ``PriorVectorized``, the unit-cube transform Nautilus calls, mapped a Uniform or
  LogUniform prior through its limits and never read the cavity EP had put on it, so
  every factor search sampled the original prior and EP returned the last factor alone.
- A ``PriorFactor`` was updated by a numerical fit in physical space, which lost a
  Uniform prior's own message after the first sweep.
"""

import numpy as np
import pytest
from scipy.stats import qmc

import autofit as af
import autofit.graphical as g
from autofit.graphical.declarative.factor.prior import PriorFactor
from autofit.graphical.expectation_propagation.factor_optimiser import (
    AbstractFactorOptimiser,
    ExactFactorFit,
)
from autofit.graphical.mean_field import MeanField
from autofit.graphical.utils import Status
from autofit.non_linear.search.nest.nautilus import search as nautilus_search

LIMITS = (0.0, 2.5)

# (mean, sigma) of each factor's likelihood of the shared parameter; the second is the
# wider one, whose stand-alone posterior is wider than the cavity the first gives it.
FACTORS = ((1.6, 0.2), (1.2, 0.4))

PRIORS = {
    af.UniformPrior: LIMITS,
    af.LogUniformPrior: (1e-2, 1e2),
    af.GaussianPrior: (1.0, 0.5),
    af.TruncatedGaussianPrior: (1.0, 0.5, 0.0, 2.0),
    af.LogGaussianPrior: (1.0, 0.5),
}


class GaussianLikelihood(af.Analysis):
    def __init__(self, mean, sigma):
        super().__init__()
        self.mean = mean
        self.sigma = sigma

    def log_likelihood_function(self, instance):
        return -0.5 * ((instance.centre - self.mean) / self.sigma) ** 2 - 0.5 * (
            instance.sigma - 5.0
        ) ** 2


class CubeSearch(AbstractFactorOptimiser):
    """
    A deterministic stand-in for a nested-sampling factor search: a low-discrepancy
    unit cube, mapped by ``PriorVectorized`` as Nautilus maps it, weighted by the
    likelihood and projected.
    """

    def optimise(self, factor_approx, status=Status()):
        factor = factor_approx.factor
        model = factor.prior_model.mapper_from_prior_arguments(
            {
                prior: prior.with_message(message)
                for prior, message in factor_approx.cavity_dist.arguments.items()
            }
        )
        priors = model.priors_ordered_by_id
        cube = qmc.Sobol(len(priors), seed=1).random_base2(11)
        samples = af.PriorVectorized(model=model)(cube)
        log_weights = np.array(
            [
                factor.analysis.log_likelihood_function(model.instance_from_vector(row))
                for row in samples
            ]
        )
        return (
            MeanField.from_priors(
                [
                    prior.project(samples[:, i], log_weights)
                    for i, prior in enumerate(priors)
                ]
            ),
            status,
        )


def _factor_graph_model(likelihoods=FACTORS, shared=None):
    # `is None`: a prior has no plates, so its length, and truth value, is zero.
    shared = af.UniformPrior(*LIMITS) if shared is None else shared
    factors = []
    for mean, sigma in likelihoods:
        model = af.Model(af.ex.Gaussian, centre=shared, normalization=1.0)
        model.sigma = af.UniformPrior(0.0, 10.0)
        factors.append(
            g.AnalysisFactor(model, analysis=GaussianLikelihood(mean, sigma))
        )
    return g.FactorGraphModel(*factors), shared


def _exact_posterior(likelihoods=FACTORS):
    x = np.linspace(*LIMITS, 20001)
    p = np.exp(sum(-0.5 * ((x - m) / s) ** 2 for m, s in likelihoods))
    p /= p.sum()
    mean = (x * p).sum()
    return mean, np.sqrt(((x - mean) ** 2 * p).sum())


def _run(factor_graph_model, max_steps):
    optimiser = g.EPOptimiser(
        factor_graph_model.graph,
        default_optimiser=af.LaplaceOptimiser(),
        factor_optimisers={
            factor: CubeSearch() for factor in factor_graph_model.model_factors
        },
        ep_history=af.EPHistory(kl_tol=None, evidence_tol=None),
    )
    return optimiser.run(
        factor_graph_model.mean_field_approximation(), max_steps=max_steps
    ).mean_field


def test_two_factors_combine():
    factor_graph_model, shared = _factor_graph_model()
    message = _run(factor_graph_model, max_steps=4)[shared]
    mean, sigma = _exact_posterior()

    assert float(message.mean) == pytest.approx(mean, abs=0.02)
    assert float(np.sqrt(message.variance)) == pytest.approx(sigma, rel=0.05)


def test_uniform_priors_survive_sweeps():
    """
    Each factor's own parameter has posterior 5 +- 1 under its U(0, 10) prior. Losing
    the prior leaves its cavity flat in base space, which piles samples on the limits.
    """
    factor_graph_model, shared = _factor_graph_model()
    mean_field = _run(factor_graph_model, max_steps=4)

    own = [message for prior, message in mean_field.items() if prior != shared]
    assert len(own) == 2
    for message in own:
        assert float(message.mean) == pytest.approx(5.0, abs=0.05)
        assert float(np.sqrt(message.variance)) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("prior_cls", PRIORS)
def test_prior_factor_message_is_the_prior(prior_cls):
    """
    Whatever the cavity, the exact update leaves the prior's own message on its factor.
    """
    prior = prior_cls(*PRIORS[prior_cls])
    factor_graph_model, shared = _factor_graph_model(shared=prior)
    approx = factor_graph_model.mean_field_approximation()
    prior_factor = next(
        f for f in factor_graph_model.prior_factors if f.prior == shared
    )
    factor_approx = approx.factor_approximation(prior_factor)
    factor_approx.cavity_dist[shared] = factor_approx.cavity_dist[
        shared
    ] * prior.project(
        np.array([prior.value_for(u) for u in (0.5, 0.6, 0.7)]), np.zeros(3)
    ).message

    new_model_dist, status = ExactFactorFit().optimise(factor_approx)
    site = new_model_dist[shared] / factor_approx.cavity_dist[shared]

    assert status.success
    assert site.natural_parameters() == pytest.approx(
        prior.message.natural_parameters(), rel=1e-6, abs=1e-8
    )


@pytest.mark.parametrize("prior_cls", [af.GaussianPrior, af.TruncatedGaussianPrior])
def test_prior_factor_log_norm_is_the_tilted_evidence(prior_cls):
    """
    ``log_norm`` is the integral of ``prior * cavity``, checked by quadrature for the
    untransformed families, whose messages are densities of the variable itself.
    """
    prior = prior_cls(*PRIORS[prior_cls])
    cavity = prior.message**2
    tilted = PriorFactor(prior).calc_exact_projection(MeanField({prior: cavity}))

    x = np.linspace(-1.5, 3.5, 20001)
    if isinstance(prior, af.TruncatedGaussianPrior):
        x = np.linspace(1e-9, 2.0 - 1e-9, 20001)
    integral = np.trapezoid(np.exp(prior.message.logpdf(x) + cavity.logpdf(x)), x)

    assert tilted.log_norm == pytest.approx(np.log(integral), abs=1e-5)


def test_prior_factor_rejects_a_cavity_of_another_family():
    prior = af.UniformPrior(*LIMITS)
    factor = PriorFactor(prior)
    cavity = MeanField({prior: af.GaussianPrior(1.0, 0.5).message})

    assert not factor.has_exact_projection(cavity)
    with pytest.raises(ValueError, match="family"):
        factor.calc_exact_projection(cavity)


def test_optimiser_chosen_for_prior_factors():
    factor_graph_model, _ = _factor_graph_model()
    default, explicit = CubeSearch(), CubeSearch()
    named, *rest = factor_graph_model.prior_factors

    optimisers = g.EPOptimiser(
        factor_graph_model.graph,
        default_optimiser=default,
        factor_optimisers={named: explicit},
    ).factor_optimisers

    assert optimisers[named] is explicit
    assert all(isinstance(optimisers[factor], ExactFactorFit) for factor in rest)
    assert all(optimisers[f] is default for f in factor_graph_model.model_factors)


def test_nautilus_draws_the_shared_parameter_from_the_cavity(monkeypatch):
    """
    The real search, cut to one tiny run by ``PYAUTO_TEST_MODE``: every point it maps
    lies in the cavity's range, which the original U(0, 2.5) prior does not respect.
    """
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
    drawn = []

    class Recorder(af.PriorVectorized):
        def __call__(self, cube):
            out = super().__call__(cube)
            index = [p.id for p in self.prior_list].index(shared.id)
            drawn.append(np.atleast_2d(out)[:, index])
            return out

    monkeypatch.setattr(nautilus_search, "PriorVectorized", Recorder)

    factor_graph_model, shared = _factor_graph_model()
    factor_approx = factor_graph_model.mean_field_approximation().factor_approximation(
        factor_graph_model.model_factors[1]
    )
    narrow = shared.project(np.array([1.55, 1.6, 1.65]), np.zeros(3)).message
    factor_approx.cavity_dist[shared] = narrow

    af.Nautilus(number_of_cores=1).optimise(factor_approx)

    drawn = np.concatenate(drawn)
    sigma = float(np.sqrt(narrow.variance))
    assert len(drawn) > 10
    assert np.all(np.abs(drawn - 1.6) < 6 * sigma)
