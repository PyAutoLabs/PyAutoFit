"""
EP over a factor whose model ties one prior across several paths, e.g. one centre shared
by every Gaussian of a multi-Gaussian expansion.

``prior_counts`` counted such a prior once per path, so its initial message was raised to
too small a power and the first cavity was far wider than the prior: a Uniform prior's
samples then landed on its limits and the first EP update of every factor failed.
"""

import numpy as np
import pytest

import autofit as af
import autofit.graphical as g

TIED = 20


class Analysis(af.Analysis):
    def log_likelihood_function(self, instance):
        return 0.0


def _factor_graph_model(n_factors=1, shared=None):
    tied, factors = [], []
    for _ in range(n_factors):
        centre = af.UniformPrior(-1.0, 1.0)
        gaussians = [
            af.Model(
                af.ex.Gaussian,
                centre=centre,
                normalization=1.0,
                sigma=1.0 if shared is None else shared,
            )
            for _ in range(TIED)
        ]
        tied.append(centre)
        factors.append(
            g.AnalysisFactor(af.Collection(gaussians), analysis=Analysis())
        )
    return g.FactorGraphModel(*factors), tied


def test_prior_counts_are_factors_not_paths():
    shared = af.UniformPrior(0.0, 10.0)
    factor_graph_model, tied = _factor_graph_model(n_factors=3, shared=shared)
    counts = dict(factor_graph_model.prior_counts)

    # One more than the model factors: each prior also has a PriorFactor.
    assert counts[shared] == 4
    assert [counts[prior] for prior in tied] == [2, 2, 2]


@pytest.mark.parametrize("n_factors", [1, 3])
def test_first_cavity_is_the_prior(n_factors):
    shared = af.UniformPrior(0.0, 10.0)
    factor_graph_model, tied = _factor_graph_model(n_factors=n_factors, shared=shared)
    approx = factor_graph_model.mean_field_approximation()

    for factor, prior in zip(factor_graph_model.model_factors, tied):
        cavity = approx.factor_approximation(factor).cavity_dist
        for p in (prior, shared):
            assert cavity[p].natural_parameters() == pytest.approx(
                p.message.natural_parameters()
            )


def test_first_update_of_a_tied_prior_projects():
    """
    Draws from the first cavity stay inside the limits, so they project to a finite message.
    """
    factor_graph_model, (centre,) = _factor_graph_model()
    approx = factor_graph_model.mean_field_approximation()
    factor = factor_graph_model.model_factors[0]
    cavity = approx.factor_approximation(factor).cavity_dist

    prior = centre.with_message(cavity[centre])
    samples = prior.message.value_for(np.linspace(1e-4, 1.0 - 1e-4, 2001))
    projected = prior.project(samples, np.zeros(len(samples)))

    assert np.all((samples > -1.0) & (samples < 1.0))
    assert np.all(np.isfinite(projected.message.natural_parameters()))
