"""
A Laplace fit whose first Newton step leaves the support of a bounded prior.

Both Wolfe line searches then meet an infinite value and give up. Before
`backtrack_from_invalid` the factor failed on every sweep, so EP returned the prior.
"""
import numpy as np
import pytest

import autofit as af
from autofit import graphical as g
from autofit.graphical.laplace import line_search
from autofit.messages.normal import NormalMessage


class Model:
    def __init__(self, value=0.0):
        self.value = value


class Analysis(af.Analysis):
    def __init__(self, mean, sigma):
        super().__init__(use_jax=False)
        self.mean = mean
        self.sigma = sigma

    def log_likelihood_function(self, instance):
        return -0.5 * ((instance.value - self.mean) / self.sigma) ** 2


def fit(prior, mean, sigma):
    factor = g.AnalysisFactor(af.Model(Model, value=prior), Analysis(mean, sigma))
    result = g.FactorGraphModel(factor).optimise(af.LaplaceOptimiser(), max_steps=2)
    statuses = [status for _, status in result.ep_history[factor].history]
    return result.updated_ep_mean_field.mean_field[prior], statuses


@pytest.mark.parametrize("mean", (1.0, 3.0, 5.5, 9.0))
@pytest.mark.parametrize(
    "make_prior",
    (
        lambda: af.UniformPrior(lower_limit=0.0, upper_limit=10.0),
        lambda: af.LogUniformPrior(lower_limit=0.1, upper_limit=10.0),
    ),
    ids=("uniform", "log_uniform"),
)
def test_bounded_prior(make_prior, mean):
    message, statuses = fit(make_prior(), mean=mean, sigma=0.1)

    assert all(status.success for status in statuses)
    assert message.mean == pytest.approx(mean, abs=0.02)
    assert np.sqrt(message.variance) == pytest.approx(0.1, rel=0.05)


def test_not_used_by_a_fit_that_stays_in_the_support(monkeypatch):
    calls = []
    monkeypatch.setattr(
        line_search,
        "backtrack_from_invalid",
        lambda state: calls.append(state) or (None, state),
    )
    message, _ = fit(af.GaussianPrior(mean=5.0, sigma=3.0), mean=3.0, sigma=0.1)

    assert not calls
    assert message.mean == pytest.approx(3.0, abs=0.02)


@pytest.mark.parametrize("bad", [np.nan, -np.inf])
def test_undefined_beyond_an_edge(bad):
    # The Wolfe search returns a step at which the function is NaN
    x = g.Variable("x")

    def likelihood(x):
        return bad if x > 7.0 else -0.5 * ((x - 6.5) / 0.05) ** 2

    message = af.UniformPrior(lower_limit=0.0, upper_limit=10.0).message
    dist = g.MeanField({x: message})
    factor_approx = g.FactorApproximation(
        g.Factor(likelihood, x), dist, dist, dist
    )
    projection, status = af.LaplaceOptimiser().optimise(factor_approx)

    assert status.success
    assert projection[x].mean == pytest.approx(6.5, abs=0.02)


@pytest.mark.parametrize("mean", [0.0, 5.0])
@pytest.mark.parametrize("sigma", [100.0, 300.0, 3000.0])
def test__width_of_a_posterior_much_narrower_than_the_prior(mean, sigma):
    # The step of the finite differences is a hundredth of the prior's sigma. It gave
    # widths of 0.53, 0.32 and 0.
    x = g.Variable("x")
    factor = g.Factor(lambda x: 3.0 * x - np.exp(x), x)
    dist = g.MeanField({x: NormalMessage(mean, sigma)})
    result, status = af.LaplaceOptimiser().optimise(
        g.FactorApproximation(factor, dist, dist, dist)
    )
    assert status.success
    assert result[x].mean == pytest.approx(np.log(3.0), abs=1e-3)
    assert result[x].sigma == pytest.approx(3.0**-0.5, rel=2e-2)
