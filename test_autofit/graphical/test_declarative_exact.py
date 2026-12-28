"""
Seam tests for the factors with a closed form update (`LinearGaussianFactor` and the
like) in a `FactorGraphModel` (`autofit/graphical/README.md` §7).
"""
import logging
import pickle

import numpy as np
import pytest

import autofit as af
from autofit import graphical as g
from autofit.graphical.declarative.factor.exact import ExactModelFactor
from autofit.graphical.expectation_propagation.factor_optimiser import ExactFactorFit
from autofit.graphical.expectation_propagation.identity import ep_identity_from
from autofit.messages.normal import NormalMessage

COVARIATES = np.array([[1.0, -0.7], [1.0, 0.1], [1.0, 0.4], [1.0, 1.3]])
OBSERVED = np.array([0.2, 1.1, 1.3, 2.9])
NOISE, SCATTER = 0.3, 0.5


class Measurement(af.Analysis):
    """
    One noisy measurement of `theta`.
    """

    def __init__(self, value):
        super().__init__()
        self.value = value

    def log_likelihood_function(self, instance):
        return -0.5 * ((instance.theta - self.value) / NOISE) ** 2 - np.log(
            NOISE * np.sqrt(2 * np.pi)
        )


def regression(joint, prior=lambda: af.GaussianPrior(mean=0.0, sigma=2.0), flat=5.0):
    """
    `theta_i ~ N(x_i . w, SCATTER)`, each `theta_i` measured once.
    """
    weights = [prior(), prior()]
    thetas = [af.GaussianPrior(mean=0.0, sigma=flat) for _ in OBSERVED]
    factors = [
        g.AnalysisFactor(af.Collection(theta=theta), analysis=Measurement(value))
        for theta, value in zip(thetas, OBSERVED)
    ]
    if joint:
        factors.append(
            g.LinearGaussianFactor(
                [*weights, *thetas],
                y=np.zeros(len(thetas)),
                sigma=SCATTER,
                A=[*COVARIATES.T, *-np.eye(len(thetas))],
            )
        )
    else:
        factors += [
            g.LinearGaussianFactor(weights, y=theta, sigma=SCATTER, A=list(row))
            for row, theta in zip(COVARIATES, thetas)
        ]
    return weights, thetas, factors


def exact_posterior(flat=5.0):
    """
    The mean and covariance of the weights and then the `theta_i`.
    """
    n, p = COVARIATES.shape
    design = np.concatenate([COVARIATES, -np.eye(n)], axis=1) / SCATTER
    precision = design.T @ design + np.diag([0.25] * p + [flat ** -2 + NOISE ** -2] * n)
    covariance = np.linalg.inv(precision)
    return covariance @ np.r_[np.zeros(p), OBSERVED / NOISE ** 2], covariance


def fit(graph, **kwargs):
    return graph.optimise(g.LaplaceOptimiser(), paths=False, max_steps=20, **kwargs)


@pytest.mark.parametrize("joint", [True, False])
def test__same_posterior_as_from_meanfield(joint):
    weights, thetas, factors = regression(joint)
    graph = g.FactorGraphModel(*factors)

    # Tolerances of zero: both runs take all 20 sweeps.
    history = lambda: g.expectation_propagation.EPHistory(
        kl_tol=None, evidence_tol=None
    )
    result = fit(graph, ep_history=history())

    approx = graph.mean_field_approximation()
    optimiser = g.EPOptimiser.from_meanfield(
        approx,
        default_optimiser=g.LaplaceOptimiser(),
        ep_history=history(),
        paths=False,
    )
    expected = optimiser.run(approx, max_steps=20)

    mean_field = result.updated_ep_mean_field.mean_field
    for prior in [*weights, *thetas]:
        for name in ("mean", "sigma"):
            assert getattr(mean_field[prior], name) == pytest.approx(
                getattr(expected.mean_field[prior], name), rel=1e-10
            )
    assert result.updated_ep_mean_field.log_evidence == pytest.approx(
        expected.log_evidence, rel=1e-10
    )


def test__joint_factor_gives_the_exact_posterior():
    weights, thetas, factors = regression(joint=True)
    result = fit(g.FactorGraphModel(*factors))
    mean, covariance = exact_posterior()

    mean_field = result.updated_ep_mean_field.mean_field
    for i, prior in enumerate([*weights, *thetas]):
        assert mean_field[prior].mean == pytest.approx(mean[i], abs=1e-4)
        assert mean_field[prior].sigma == pytest.approx(
            covariance[i, i] ** 0.5, rel=1e-3
        )


def test__closed_form_is_selected():
    _, _, factors = regression(joint=False)
    graph = g.FactorGraphModel(*factors)
    laplace = g.LaplaceOptimiser()
    optimisers = graph._make_ep_optimiser(laplace, paths=False).factor_optimisers

    n_exact = 0
    for factor, optimiser in optimisers.items():
        if isinstance(factor, ExactModelFactor):
            n_exact += 1
            assert isinstance(optimiser, ExactFactorFit)
        elif isinstance(factor, g.AnalysisFactor):
            assert optimiser is laplace
    assert n_exact == len(OBSERVED)


def test__other_priors_use_the_given_optimiser_with_a_warning(caplog):
    _, _, factors = regression(
        joint=True, prior=lambda: af.UniformPrior(lower_limit=-10.0, upper_limit=10.0)
    )
    graph = g.FactorGraphModel(*factors)
    laplace = g.LaplaceOptimiser()
    with caplog.at_level(logging.WARNING):
        optimisers = graph._make_ep_optimiser(laplace, paths=False).factor_optimisers

    (factor,) = [f for f in optimisers if isinstance(f, ExactModelFactor)]
    assert optimisers[factor] is laplace
    assert "no closed form update" in caplog.text
    assert "UniformPrior" in caplog.text


def test__log_likelihood_of_the_whole_graph():
    """
    A fit of the whole graph with one search includes the density of the factor.
    """
    _, _, factors = regression(joint=False)
    graph = g.FactorGraphModel(*factors)
    model = graph.global_prior_model
    vector = np.linspace(-1.0, 1.0, model.prior_count)
    instance = model.instance_from_vector(vector)
    value = dict(zip(model.priors_ordered_by_id, vector))

    expected = sum(
        factor({prior: value[prior] for prior in factor.variables}).log_value
        for factor in factors
    )
    assert graph.log_likelihood_function(instance) == pytest.approx(expected)


def test__limits_and_add():
    x = af.GaussianPrior(mean=0.0, sigma=1.0)
    graph = g.FactorGraphModel(
        g.TruncatedNormalFactor(x, mean=0.0, sigma=1e3, lower_limit=0.0)
    )
    graph.add(g.LinearGaussianFactor(x, y=0.5, sigma=1.0))
    result = graph.optimise(g.LaplaceOptimiser(), paths=False, max_steps=50)

    # The posterior is N(0.25, 1/2) cut at zero.
    grid = np.linspace(0.0, 10.0, 200001)
    density = np.exp(-((grid - 0.25) ** 2))
    mean = np.sum(grid * density) / np.sum(density)
    variance = np.sum((grid - mean) ** 2 * density) / np.sum(density)
    message = result.updated_ep_mean_field.mean_field[x]
    assert message.mean == pytest.approx(mean, abs=1e-4)
    assert message.variance == pytest.approx(variance, abs=1e-4)


def test__names_and_info():
    x, y = af.GaussianPrior(mean=0.0, sigma=1.0), af.GaussianPrior(mean=0.0, sigma=1.0)
    graph = g.FactorGraphModel(
        g.LinearGaussianFactor(x, y=y, sigma=1.0),
        g.LinearGaussianFactor(y, y=1.0, sigma=1.0),
        g.LinearGaussianFactor(x, y=1.0, sigma=1.0, name="prediction"),
    )
    names = [factor.name for factor in graph.model_factors]
    assert len(set(names)) == 3
    assert names[0].startswith("LinearGaussianFactor")
    assert names[2] == "prediction"
    assert "ExactFactors" in graph.info
    assert f"{names[0]}.x0" in graph.info


def test__result():
    weights, _, factors = regression(joint=True)
    graph = g.FactorGraphModel(*factors)
    result = fit(graph)

    assert len(result.latest_results) == len(factors)
    assert result.latest_for(factors[-1]) is None
    name = graph.model_factors[-1].name
    posterior = result.updated_ep_mean_field.mean_field[weights[0]]
    assert getattr(result.model, name).x0.mean == pytest.approx(posterior.mean)
    assert getattr(result.instance, name).x0 == pytest.approx(posterior.mean)


def test__output_folder_depends_on_the_settings():
    x = af.GaussianPrior(mean=0.0, sigma=1.0)

    def identity(**settings):
        settings = {**dict(y=1.0, sigma=1.0, A=2.0, name="f"), **settings}
        graph = g.FactorGraphModel(g.LinearGaussianFactor(x, **settings))
        optimiser = graph._make_ep_optimiser(g.LaplaceOptimiser(), paths=False)
        return ep_identity_from(
            optimiser.factors, optimiser.factor_optimisers, optimiser.updater
        )

    assert identity() == identity()
    changes = [dict(y=2.0), dict(sigma=1e-12), dict(sigma=2e-12), dict(A=3.0), dict(b=1.0)]
    identities = [identity()] + [identity(**change) for change in changes]
    assert len(set(map(tuple, identities))) == len(identities)


def test__message_as_a_factor():
    x = af.GaussianPrior(mean=0.0, sigma=1.0)
    graph = g.FactorGraphModel(NormalMessage(2.0, 1.0).as_factor(x, name="message"))
    message = graph.optimise(g.LaplaceOptimiser(), paths=False).updated_ep_mean_field.mean_field[x]
    assert (message.mean, message.variance) == pytest.approx((1.0, 0.5))


def test__pickle_after_a_fit():
    """
    A search of the whole graph pickles it to save its state.
    """
    _, _, factors = regression(joint=True)
    graph = g.FactorGraphModel(*factors)
    fit(graph)
    graph = pickle.loads(pickle.dumps(graph))
    instance = graph.global_prior_model.instance_from_prior_medians()
    assert np.isfinite(graph.log_likelihood_function(instance))


def test__refused():
    x, y = af.GaussianPrior(mean=0.0, sigma=1.0), g.Variable("y")
    with pytest.raises(TypeError, match="no closed form"):
        g.FactorGraphModel(g.Factor(lambda a: -(a ** 2), x))
    with pytest.raises(TypeError, match="must be a prior"):
        g.FactorGraphModel(g.LinearGaussianFactor(x, y=y, sigma=1.0))
