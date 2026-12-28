"""
Seam tests for the factors with a closed form update (`LinearGaussianFactor` and the
like) in a `FactorGraphModel` (`autofit/graphical/README.md` §7).
"""
import functools
import logging
import os
import pickle
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import autofit as af
from autofit import graphical as g
from autofit.graphical.declarative.factor.exact import ExactModelFactor
from autofit.graphical.expectation_propagation.factor_optimiser import ExactFactorFit
from autofit.graphical.expectation_propagation.identity import ep_identity_from
from autofit.messages.normal import NormalMessage
from autofit.messages.truncated_normal import TruncatedNormalMessage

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


class Shifted:
    """`x ~ N(value, 1)`, with the closed form of a user's own factor."""

    sign = 1.0

    def __init__(self, value):
        self.value = value

    @property
    def message(self):
        return NormalMessage(self.sign * self.value, 1.0)

    def __call__(self, x):
        return self.message(x)

    def has_exact_projection(self, cavity):
        return isinstance(cavity, NormalMessage)

    def calc_exact_update(self, cavity):
        return (self.message,)


class Mirrored(Shifted):
    sign = -1.0


class HoldsAMessage(Shifted):
    def __init__(self, message):
        self.held = message

    message = property(lambda self: self.held)


class Linked(Shifted):
    """Its settings are functions and a reference to itself."""

    def __init__(self, link):
        self.link = link
        self.family = NormalMessage
        self.owner = self
        self.bands = {"g", "r", "i", "z"}

    message = property(lambda self: self.family(self.link(3.0), 1.0))


class Limited(Shifted):
    """The setting is in an object, and only matters far from the median of the prior."""

    def __init__(self, config):
        self.config = config
        self.value = 1.0

    def __call__(self, x):
        return -np.inf if x > self.config.limit else super().__call__(x)


def times(factor):
    return lambda x: factor * x


class Vector(Shifted):
    def __call__(self, x):
        return np.full(3, -0.5 * x ** 2)


def test__output_folder_depends_on_the_class_and_every_setting():
    x = af.GaussianPrior(mean=0.0, sigma=1.0)

    def identity(function):
        factor = g.Factor(function, x, name="f", arg_names=["x"])
        optimiser = g.FactorGraphModel(factor)._make_ep_optimiser(
            g.LaplaceOptimiser(), paths=False
        )
        return tuple(
            ep_identity_from(
                optimiser.factors, optimiser.factor_optimisers, optimiser.updater
            )
        )

    functions = [
        lambda: Shifted(3.0),
        lambda: Shifted(4.0),
        lambda: Mirrored(3.0),
        lambda: HoldsAMessage(NormalMessage(0.0, 1.0)),
        lambda: HoldsAMessage(NormalMessage(5.0, 0.1)),
        lambda: HoldsAMessage(TruncatedNormalMessage(0.0, 1.0, lower_limit=-9.0)),
        lambda: HoldsAMessage(TruncatedNormalMessage(0.0, 1.0, lower_limit=-8.0)),
        lambda: Linked(times(1.0)),
        lambda: Linked(times(-1.0)),
        lambda: Linked(functools.partial(np.multiply, 2.0)),
        lambda: Limited(SimpleNamespace(limit=2.5)),
        lambda: Limited(SimpleNamespace(limit=3.0)),
    ]
    assert [identity(f()) for f in functions] == [identity(f()) for f in functions]
    assert len({identity(f()) for f in functions}) == len(functions)


@pytest.mark.parametrize("vjp", [True, False])
def test__derivatives_of_the_factor_are_kept(vjp):
    x = af.UniformPrior(lower_limit=0.0, upper_limit=4.0)
    calls = []

    def factor_vjp(value):
        calls.append(value)
        return -0.5 * value ** 2, lambda cotangent: (-value * cotangent,)

    function = Shifted(0.0)
    factor = g.Factor(
        function, x, name="f", arg_names=["x"], vjp=vjp, factor_vjp=factor_vjp
    )
    (wrapped,) = g.FactorGraphModel(factor).model_factors
    _, jacobian = wrapped.func_jacobian({x: np.array(2.0)})
    assert calls and jacobian.grad()[x] == pytest.approx(-2.0)

    linear = g.LinearGaussianFactor(x, y=1.0, sigma=0.5)
    (wrapped,) = g.FactorGraphModel(linear).model_factors
    assert wrapped._factor_jacobian == linear._factor_jacobian


def test__uniform_prior_and_hierarchical_factor():
    """
    A factor whose prior has no closed form is fitted by the optimiser of the graph, next to
    one that has, an `AnalysisFactor` and a `HierarchicalFactor`.
    """
    u = af.UniformPrior(lower_limit=-10.0, upper_limit=10.0)
    theta = af.GaussianPrior(mean=0.0, sigma=2.0)
    hierarchical = g.HierarchicalFactor(
        af.GaussianPrior, mean=af.GaussianPrior(mean=0.0, sigma=1.0), sigma=1.0
    )
    hierarchical.add_drawn_variable(theta)
    graph = g.FactorGraphModel(
        g.AnalysisFactor(af.Collection(theta=theta), analysis=Measurement(1.0)),
        g.LinearGaussianFactor(u, y=theta, sigma=SCATTER),
        g.LinearGaussianFactor(theta, y=2.0, sigma=SCATTER),
        hierarchical,
    )
    mean_field = fit(graph).updated_ep_mean_field.mean_field

    # theta: the prior, the measurement, the closed form factor, and the population, whose
    # mean has a width of 1
    precision = 1 / 4 + 1 / NOISE ** 2 + 1 / SCATTER ** 2 + 1 / 2
    mean = (1 / NOISE ** 2 + 2 / SCATTER ** 2) / precision
    assert mean_field[theta].mean == pytest.approx(mean, rel=1e-2)
    assert mean_field[u].mean == pytest.approx(mean, rel=1e-2)
    assert mean_field[u].variance == pytest.approx(
        SCATTER ** 2 + 1 / precision, rel=2e-2
    )


def test__output_folder_is_the_same_in_the_next_run():
    script = (
        "import autofit as af; from autofit import graphical as g\n"
        "from test_autofit.graphical.test_declarative_exact import Linked, times\n"
        "x = af.GaussianPrior(mean=0.0, sigma=1.0)\n"
        "factor = g.Factor(Linked(times(2.0)), x, name='f', arg_names=['x'])\n"
        "print('identity', g.FactorGraphModel(factor).model_factors[0].identity)"
    )
    runs = [
        subprocess.run(
            [sys.executable, "-c", script],
            env={
                **os.environ,
                "PYTHONHASHSEED": seed,
                "PYTHONPATH": os.pathsep.join(map(os.path.abspath, filter(None, sys.path))),
            },
            capture_output=True,
            text=True,
            check=True,
        ).stdout.partition("identity")[2]
        for seed in ("1", "2")
    ]
    assert runs[0] and runs[0] == runs[1]


def test__density_that_is_not_defined_everywhere():
    """
    The closed form does not evaluate the density.
    """

    class LogDensity(Shifted):
        def __call__(self, x):
            if x <= 0.0:
                raise ValueError("math domain error")
            return super().__call__(x)

    class NoDensity(Shifted):
        def __call__(self, x):
            raise NotImplementedError

    for function in (LogDensity(2.0), NoDensity(2.0)):
        x = af.GaussianPrior(mean=0.0, sigma=1.0)
        graph = g.FactorGraphModel(g.Factor(function, x, name="f", arg_names=["x"]))
        assert fit(graph).updated_ep_mean_field.mean_field[x].mean == pytest.approx(1.0)
        assert graph.model_factors[0].identity


def test__output_folder_does_not_depend_on_rounding():
    """
    The mean of `c` is exactly zero, so its value depends on the linear algebra library.
    """
    priors = [af.GaussianPrior(mean=0.0, sigma=1.0) for _ in range(3)]
    k = np.linspace(-1.0, 1.0, 11)
    factor = g.LinearGaussianFactor(
        priors, y=1 + 2 * k, sigma=0.1, A=[np.ones(11), k, k ** 2 - 0.4], name="f"
    )
    (wrapped,) = g.FactorGraphModel(factor).model_factors
    values = wrapped._values_at_priors()
    assert not any("e-1" in value or value == "-0" for value in values)
    assert not set(values) & set(wrapped.identity)


def test__messages_a_closed_form_may_return():
    x, y = af.GaussianPrior(mean=0.0, sigma=1.0), af.LogGaussianPrior(mean=0.0, sigma=1.0)

    class OfSizeOne(Linked):
        def calc_exact_update(self, cavity):
            return (NormalMessage(np.array([1.0]), np.array([1.0])),)

    class Transformed(Linked):
        def has_exact_projection(self, cavity):
            return True

        def calc_exact_update(self, cavity):
            return (af.LogGaussianPrior(mean=1.0, sigma=1.0).message,)

    for function, prior in ((OfSizeOne, x), (Transformed, y)):
        factor = g.Factor(function(times(1.0)), prior, name="f", arg_names=["x"])
        assert g.FactorGraphModel(factor).model_factors[0].identity


def test__closed_form_that_is_never_used():
    """
    Without `has_exact_projection` EP does not use it, so it need not work for the prior.
    """

    class Unused:
        def __call__(self, x):
            return NormalMessage(1.0, 0.5)(x)

        def calc_exact_projection(self, cavity):
            return (NormalMessage(1.0, cavity.sigma),)

    x = af.UniformPrior(lower_limit=-10.0, upper_limit=10.0)
    graph = g.FactorGraphModel(g.Factor(Unused(), x, name="f", arg_names=["x"]))
    assert fit(graph).updated_ep_mean_field.mean_field[x].mean == pytest.approx(
        1.0, abs=1e-2
    )


def test__search_on_a_factor_without_a_closed_form(tmp_path):
    x = af.UniformPrior(lower_limit=-10.0, upper_limit=10.0)
    graph = g.FactorGraphModel(g.LinearGaussianFactor(x, y=1.0, sigma=0.5))
    result = graph.optimise(
        af.DynestyStatic(nlive=50, number_of_cores=1, seed=1),
        paths=af.DirectoryPaths(name="exact_search", path_prefix=str(tmp_path)),
        max_steps=1,
    )
    message = result.updated_ep_mean_field.mean_field[x]
    assert message.mean == pytest.approx(1.0, abs=0.15)
    assert message.variance ** 0.5 == pytest.approx(0.5, rel=0.25)


def test__no_warning_with_an_optimiser_of_its_own(caplog):
    u = af.UniformPrior(lower_limit=-10.0, upper_limit=10.0)
    graph = g.FactorGraphModel(g.LinearGaussianFactor(u, y=1.0, sigma=0.5))
    (factor,) = graph.model_factors
    factor.optimiser = laplace = g.LaplaceOptimiser()
    with caplog.at_level(logging.WARNING):
        optimiser = graph._make_ep_optimiser(g.LaplaceOptimiser(), paths=False)
    assert optimiser.factor_optimisers[factor] is laplace
    assert "no closed form update" not in caplog.text


def test__figure_counts_datasets_only():
    from autofit.graph_spec import graph_spec_from

    _, _, factors = regression(joint=True)
    graph = g.FactorGraphModel(*factors)
    assert graph_spec_from(graph.global_prior_model).counts["datasets"] == 4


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
    with pytest.raises(TypeError, match="which are scalars|returns arrays"):
        g.FactorGraphModel(NormalMessage(np.zeros(3), np.ones(3)).as_factor(x))
    with pytest.raises(TypeError, match="closed form update"):
        g.FactorGraphModel(
            g.LinearGaussianFactor(x, y=np.zeros(3), sigma=1.0, A=np.ones((3, 2)))
        )
    with pytest.raises(TypeError, match="one number"):
        g.FactorGraphModel(g.Factor(Vector(1.0), x, name="f", arg_names=["x"]))
    with pytest.raises(TypeError, match="give others with arg_names"):
        g.FactorGraphModel(g.Factor(Shifted(1.0), x, name="f", arg_names=["info"]))
