"""
An EP run compiles the JAX likelihood of each factor once, not once per sweep, and a reused
likelihood never carries over anything of an earlier step (``autofit.non_linear.compile_cache``).

Under ``jax.jit`` the Python body of a likelihood runs only while it is traced, so counting
its calls counts the traces. The JAX trace preflight and the search share one trace.
"""
import functools
import gc
import io
import logging
import pickle
import threading
import weakref

import numpy as np
import pytest

import autofit as af
import autofit.graphical as g
from autofit.graphical.expectation_propagation.identity import ep_identity_from
from autofit.graphical.expectation_propagation.optimiser import SimplerUpdater
from autofit.mapper.identifier import Identifier
from autofit.non_linear.compile_cache import (
    EP_COMPILE_CACHE_ENV,
    MAX_OBJECTIVES,
    CompiledObjectives,
    compiled_objectives_for,
    fingerprint_of,
    reuse_for_latents,
)
from autofit.non_linear.fitness import Fitness

jax = pytest.importorskip("jax")

pytestmark = [
    pytest.mark.filterwarnings("ignore::FutureWarning"),
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),
]

N_PIXELS = 20

traces = []


class CountingAnalysis(af.ex.Analysis):
    def log_likelihood_function(self, instance):
        traces.append(instance)
        return super().log_likelihood_function(instance=instance)


@pytest.fixture(autouse=True)
def reset_traces():
    traces.clear()


def make_analysis(level=1.0, cls=CountingAnalysis):
    return cls(
        data=np.full(N_PIXELS, level), noise_map=np.full(N_PIXELS, 0.5), use_jax=True
    )


def make_model(**kwargs):
    return af.Model(
        af.ex.Gaussian,
        **{
            "centre": af.GaussianPrior(mean=10.0, sigma=3.0),
            "normalization": af.GaussianPrior(mean=5.0, sigma=2.0),
            "sigma": af.GaussianPrior(mean=5.0, sigma=1.0),
            **kwargs,
        },
    )


def step_model(model, mean, sigma):
    """
    The model of an EP step, whose priors are the cavity distribution.
    """
    return model.mapper_from_prior_arguments(
        {
            prior: prior.with_message(af.GaussianPrior(mean=mean, sigma=sigma).message)
            for prior in model.priors
        }
    )


def fitness_from(model, analysis, compiled_objectives, **kwargs):
    return Fitness(
        model=model,
        analysis=analysis,
        compiled_objectives=compiled_objectives,
        **kwargs,
    )


VECTOR = np.array([9.0, 4.0, 5.5])


def searches():
    return [
        lambda: af.Nautilus(
            n_live=20, n_batch=10, n_like_max=60, n_networks=0, seed=1
        ),
        lambda: af.DynestyStatic(nlive=20, maxcall=60, number_of_cores=1, seed=1),
        lambda: af.Emcee(nwalkers=8, nsteps=12, number_of_cores=1, seed=1),
    ]


def ep_run(search, n_factors=2, max_steps=3, factor_cls=g.AnalysisFactor):
    centre = af.GaussianPrior(mean=10.0, sigma=3.0)
    factors = [
        factor_cls(make_model(centre=centre), make_analysis(level=1.0 + i))
        for i in range(n_factors)
    ]
    factor_graph = g.FactorGraphModel(*factors)
    result = factor_graph.optimise(search, max_steps=max_steps)
    mean_field = result.updated_ep_mean_field.mean_field
    variables = sorted(mean_field.all_variables, key=lambda variable: variable.id)
    return (
        [(float(mean_field[v].mean), float(mean_field[v].variance)) for v in variables],
        factors,
        result,
    )


@pytest.mark.parametrize("make_search", searches())
def test__one_compile_per_factor_and_the_same_result(make_search, monkeypatch):
    reused, factors, result = ep_run(make_search())
    n_reused = len(traces)

    traces.clear()
    monkeypatch.setenv(EP_COMPILE_CACHE_ENV, "0")
    compiled_again, _, _ = ep_run(make_search())

    steps = [len(result.ep_history[factor].history) for factor in factors]

    assert steps == [3, 3]
    assert n_reused == 2
    assert len(traces) == 6
    # Bit-identical, not close.
    assert reused == compiled_again


def test__log_likelihood_does_not_depend_on_the_cavity():
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()

    values = []
    for mean, sigma in ((10.0, 3.0), (2.0, 0.1)):
        step = step_model(model, mean, sigma)
        value = fitness_from(step, analysis, cache)(VECTOR)
        values.append((value, Fitness(model=step, analysis=make_analysis())(VECTOR)))

    # One trace for the cache and one for each of the two uncached references.
    assert len(traces) == 3
    assert values[0][0] == values[0][1]
    assert values[1][0] == values[1][1]


@pytest.mark.parametrize("kind", ["scalar", "batched"])
@pytest.mark.parametrize("convert_to_chi_squared", [False, True])
def test__log_posterior_uses_the_cavity_of_its_own_step(
    convert_to_chi_squared, kind
):
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()
    model.add_assertion(model.centre > model.sigma)
    kwargs = dict(
        fom_is_log_likelihood=False, convert_to_chi_squared=convert_to_chi_squared
    )
    # The last one violates the assertion
    vectors = np.array([VECTOR, [12.3, 6.1, 4.7], [3.0, 5.0, 4.0]])

    def evaluate(fitness):
        objective = fitness.objective(kind)
        if kind == "batched":
            return np.asarray(objective(vectors))
        return np.array([objective(vector) for vector in vectors])

    results = []
    for mean, sigma in ((10.0, 3.0), (2.0, 0.1), (7.0, 1.7)):
        step = step_model(model, mean, sigma)
        step._assertions = model.gathered_assertions()

        traces.clear()
        expected = evaluate(Fitness(model=step, analysis=analysis, **kwargs))
        n_uncached = len(traces)

        traces.clear()
        results.append(evaluate(fitness_from(step, analysis, cache, **kwargs)))
        # Compiled in the first step only
        assert len(traces) == (0 if len(results) > 1 else n_uncached)

        # Bit-identical, not close.
        np.testing.assert_array_equal(results[-1], expected)

    assert not np.array_equal(results[0], results[1])


class Point:
    def __init__(self, x=0.0, y=0.0, scale=1.0):
        self.x = x
        self.y = y
        self.scale = scale


class RadiusAnalysis(af.Analysis):
    """The likelihood of a radius around a point on both axes."""

    def __init__(self, origin, how="as it is"):
        super().__init__(use_jax=True)
        self.origin = origin
        self.how = how

    def log_likelihood_function(self, instance):
        traces.append(instance)
        origin = {
            "worked out": lambda: self._xp.asarray(self.origin * 2) / 2,
            "from an array": lambda: self._xp.asarray(np.full(200, self.origin))[3],
        }.get(self.how, lambda: self.origin)()
        x, y = instance.x - origin, instance.y - origin
        if self.how == "in one array":
            x, y = self._xp.array([instance.x, instance.y]) - np.full(2, self.origin)
        radius = self._xp.sqrt(x**2 + y**2)
        return -0.5 * ((radius - 0.4) / 0.05) ** 2 - 0.5 * (instance.scale - 1.0) ** 2


@pytest.mark.parametrize("kind", ["scalar", "batched"])
@pytest.mark.parametrize(
    "prior_cls", [af.GaussianPrior, af.TruncatedGaussianPrior, af.LogGaussianPrior]
)
@pytest.mark.parametrize(
    "origin, how",
    [
        (0.0, "as it is"),
        (1.3, "as it is"),
        (1.3, "worked out"),
        (1.3, "from an array"),
        (1.3, "in one array"),
    ],
)
def test__a_square_shared_by_a_prior_and_the_likelihood(origin, how, prior_cls, kind):
    """
    XLA works out `(x - origin) ** 2` once if it is in one function twice, which changes the
    last bit of some log posteriors: 27 of 500 here. Such a step has one function.
    """
    limits = {}
    if prior_cls is af.TruncatedGaussianPrior:
        limits = dict(lower_limit=-9.0, upper_limit=9.0)
    analysis, cache = RadiusAnalysis(origin, how), CompiledObjectives()
    vectors = np.exp(0.7 * np.random.default_rng(5).normal(size=(500, 3)))

    def evaluate(model, **kwargs):
        traces.clear()
        fitness = Fitness(
            model=model, analysis=analysis, fom_is_log_likelihood=False, **kwargs
        )
        objective = fitness.objective(kind)
        values = objective(vectors) if kind == "batched" else map(objective, vectors)
        return np.array([float(value) for value in values])

    model = af.Model(
        Point,
        x=prior_cls(mean=origin, sigma=1.0, **limits),
        y=prior_cls(mean=origin, sigma=0.5, **limits),
        scale=prior_cls(mean=1.1, sigma=0.5, **limits),
    )
    np.testing.assert_array_equal(
        evaluate(model, compiled_objectives=cache), evaluate(model)
    )

    # Any other mean, as that of a message in EP
    for n_traces, mean in enumerate((0.7123, 0.8431)):
        step = af.Model(Point, **{
            name: prior.with_message(
                prior_cls(mean=mean, sigma=0.5, **limits).message
            )
            for name, prior in model.prior_tuples
        })
        reused = evaluate(step, compiled_objectives=cache)
        if n_traces:
            assert len(traces) == 0
        np.testing.assert_array_equal(reused, evaluate(step))


@pytest.mark.parametrize("kind", ["value_and_grad", "batched_value_and_grad"])
def test__the_gradient_of_a_log_posterior_is_never_reused(kind):
    # Its last bit could differ from that of one compiled function
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()

    fitness = fitness_from(model, analysis, cache, fom_is_log_likelihood=False)
    fitness.objective(kind)

    assert len(cache) == 1


def test__a_log_posterior_inside_another_trace_is_that_of_one_function():
    # NUTS differentiates it in a loop of its own
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()
    kwargs = dict(fom_is_log_likelihood=False)

    gradients = [
        jax.jit(jax.grad(fitness.objective("scalar")))(VECTOR)
        for fitness in (
            fitness_from(model, analysis, cache, **kwargs),
            Fitness(model=model, analysis=analysis, **kwargs),
        )
    ]

    np.testing.assert_array_equal(*gradients)


def test__log_posterior_and_log_likelihood_share_a_compilation():
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()

    log_likelihood = fitness_from(model, analysis, cache)(VECTOR)
    log_posterior = fitness_from(model, analysis, cache, fom_is_log_likelihood=False)(
        VECTOR
    )

    assert len(traces) == 1
    assert log_posterior == pytest.approx(
        log_likelihood + sum(model.log_prior_list_from_vector(VECTOR))
    )


latent_traces = []


class WidthLatent(af.Latent):
    @staticmethod
    def keys(analysis):
        return ["width"]

    @staticmethod
    def variables(analysis, parameters, model):
        latent_traces.append(model)
        return (2.0 * model.instance_from_vector(parameters, xp=analysis._xp).sigma,)


class PriorLatent(af.Latent):
    """Reads the distribution of a prior, which is the cavity in an EP step."""

    @staticmethod
    def keys(analysis):
        return ["offset"]

    @staticmethod
    def variables(analysis, parameters, model):
        latent_traces.append(model)
        return (parameters[0] - model.priors_ordered_by_id[0].message.mean,)


class TolerantLatent(PriorLatent):
    """Hides any error, and keeps the model, which is as usable as any other."""

    kept = []

    @staticmethod
    def variables(analysis, parameters, model):
        latent_traces.append(model)
        prior = model.priors_ordered_by_id[0]
        TolerantLatent.kept.append(model)
        try:
            spread = prior.message.sigma
        except:  # noqa: E722
            spread = 0.0
        return (parameters[0] - getattr(prior, "mean", 0.0) + spread,)


def scaled_by(state):
    def variables(analysis, parameters, model):
        latent_traces.append(model)
        return (parameters[0] * state["scale"],)

    return variables


latent_state = {"scale": 1.0}


class ClosureLatent(PriorLatent):
    """Reads a value that is neither in the analysis nor in the model."""

    variables = staticmethod(scaled_by(latent_state))


@pytest.mark.parametrize("batch_mode", ["vmap", "jit"])
@pytest.mark.parametrize(
    "latent, n_traces",
    [(WidthLatent, 1), (PriorLatent, None), (TolerantLatent, None), (ClosureLatent, None)],
)
def test__latent_variables_are_compiled_once(latent, n_traces, batch_mode):
    class LatentAnalysis(CountingAnalysis):
        Latent = latent
        LATENT_BATCH_MODE = batch_mode

    latent_traces.clear()
    model, cache = make_model(), CompiledObjectives()
    analysis = make_analysis(cls=LatentAnalysis)

    for mean, sigma in ((10.0, 3.0), (2.0, 0.1), (5.0, 1.0)):
        step = step_model(model, mean, sigma)
        latent_state["scale"] = mean
        samples = af.Samples(
            model=step,
            sample_list=af.Sample.from_lists(
                model=step,
                parameter_lists=[list(VECTOR + i) for i in range(4)],
                log_likelihood_list=[1.0] * 4,
                log_prior_list=[0.0] * 4,
                weight_list=[0.25] * 4,
            ),
        )
        with reuse_for_latents(cache):
            result = analysis.compute_latent_samples(samples, batch_size=2)
        if n_traces is not None:
            assert len(latent_traces) == n_traces

        expected = analysis.compute_latent_samples(samples, batch_size=2)
        assert [s.kwargs for s in result.sample_list] == [
            s.kwargs for s in expected.sample_list
        ]
        latent_traces[:] = latent_traces[: n_traces or 0]

        for kept in TolerantLatent.kept:
            kept = pickle.loads(pickle.dumps(kept))
            assert {type(prior) for prior in kept.priors} == {af.GaussianPrior}
            assert {prior.mean for prior in kept.priors} == {mean}
        TolerantLatent.kept.clear()


def test__a_list_of_parameters():
    model, analysis = make_model(), make_analysis()
    kwargs = dict(fom_is_log_likelihood=False)
    objective = fitness_from(model, analysis, CompiledObjectives(), **kwargs).objective
    assert float(objective("scalar")(list(VECTOR))) == float(objective("scalar")(VECTOR))


def test__log_likelihood_and_chi_squared_are_kept_apart():
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()

    log_likelihood = fitness_from(model, analysis, cache)(VECTOR)
    chi_squared = fitness_from(model, analysis, cache, convert_to_chi_squared=True)(
        VECTOR
    )

    assert chi_squared == pytest.approx(-2.0 * log_likelihood)


def rebind_data(analysis):
    analysis.data = np.full(N_PIXELS, 3.0)


def change_data_in_place(analysis):
    analysis.data[3] = 7.0


def change_kwargs(analysis):
    # Not read by the likelihood, but that cannot be known.
    analysis.kwargs["key"] = {"nested": [1, 2]}


@pytest.mark.parametrize("change", [rebind_data, change_data_in_place, change_kwargs])
def test__a_changed_analysis_is_compiled_again(change):
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()

    before = fitness_from(model, analysis, cache)(VECTOR)
    change(analysis)
    after = fitness_from(model, analysis, cache)(VECTOR)

    assert len(traces) == 2
    assert after == Fitness(model=model, analysis=analysis)(VECTOR)
    assert (after != before) is (change is not change_kwargs)
    # The old objective is dropped, not kept beside the new one.
    assert len(cache) == 1


def test__another_analysis_is_compiled_again():
    model, cache = make_model(), CompiledObjectives()

    values = [
        fitness_from(model, make_analysis(level), cache)(VECTOR) for level in (1.0, 2.0)
    ]

    assert len(traces) == 2
    assert values[0] != values[1]


def test__an_equal_analysis_which_is_another_object_is_compiled_again():
    """
    The objective traces the analysis it was built with, again for every new batch length, so
    it may not serve another analysis: the first can change without the second changing.
    """
    model, cache = make_model(), CompiledObjectives()
    first, second = make_analysis(), make_analysis()

    fitness_from(model, first, cache, batched=True)(VECTOR)
    fitness = fitness_from(model, second, cache, batched=True)
    rebind_data(first)

    expected = Fitness(model=model, analysis=second)(VECTOR)
    np.testing.assert_allclose(fitness(np.array([VECTOR, VECTOR])), expected)


class ScaledAnalysis(CountingAnalysis):
    """
    A likelihood times what its ``scale`` holds.
    """

    def log_likelihood_function(self, instance):
        scale = self.scale
        scale = scale() if callable(scale) else getattr(scale, "value", scale)
        return super().log_likelihood_function(instance=instance) * scale


class DropsScale(ScaledAnalysis):
    def __getstate__(self):
        return {key: value for key, value in self.__dict__.items() if key != "scale"}


class Value:
    def __init__(self, value):
        self.value = value


class DropsValue(Value):
    def __getstate__(self):
        return {}


class ReducesToNothing(Value):
    def __reduce__(self):
        return ReducesToNothing, (None,)


class SlotValue:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __getstate__(self):
        return None


class ArrayValue(np.ndarray):
    """
    ``numpy`` leaves the attributes of a subclass out of its pickle.
    """


def array_value(value):
    array = np.ones(2).view(ArrayValue)
    array.value = value
    return array


def numpy_subclass_value(value):
    array = np.ones(2).view(np.recarray)
    array.value = value
    return array


def function_value(value):
    def scale():
        return scale.value

    scale.value = value
    return scale


def set_scale(analysis):
    analysis.scale = 2.0


def set_value(analysis):
    analysis.scale.value = 2.0


@pytest.mark.parametrize(
    "cls, make_scale, change",
    [
        (DropsScale, float, set_scale),
        (ScaledAnalysis, DropsValue, set_value),
        (ScaledAnalysis, ReducesToNothing, set_value),
        (ScaledAnalysis, SlotValue, set_value),
        (ScaledAnalysis, array_value, set_value),
        (ScaledAnalysis, numpy_subclass_value, set_value),
        (ScaledAnalysis, function_value, set_value),
    ],
)
def test__state_left_out_of_a_pickle_is_compiled_again(cls, make_scale, change):
    model, cache = make_model(), CompiledObjectives()
    analysis = make_analysis(cls=cls)
    analysis.scale = make_scale(1.0)

    before = [fitness_from(model, analysis, cache)(VECTOR) for _ in range(2)]
    assert len(traces) == 1

    change(analysis)
    after = fitness_from(model, analysis, cache)(VECTOR)

    assert after == Fitness(model=model, analysis=analysis)(VECTOR)
    assert after == pytest.approx(2.0 * before[0])


def test__ordinary_state_is_reused():
    import jax
    import jax.numpy as jnp

    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()
    analysis.state = {
        "numpy": np.arange(3.0),
        "jax": jnp.arange(3.0),
        "objects": [Value(np.float32(1.0)), SlotValue(2), DropsValue({1, 2})],
        "functions": (jax.jit(lambda x: x), len, np.add, Value(1).__eq__),
        "random": np.random.default_rng(1),
        "logger": logging.getLogger(__name__),
    }

    for _ in range(3):
        fitness_from(model, analysis, cache)(VECTOR)
    assert len(traces) == 1

    analysis.state["jax"] = analysis.state["jax"].at[0].set(1.0)
    fitness_from(model, analysis, cache)(VECTOR)
    assert len(traces) == 2


def test__state_in_a_compiled_extension_is_never_reused():
    class Stream(io.BytesIO):
        def __reduce__(self):
            return Stream, ()

    assert fingerprint_of(Stream(b"1")) is None


def fixed_model():
    return make_model(normalization=5.0)


def relational_model():
    model = make_model()
    model.sigma = 2.0 * model.centre + 1.0
    return model


def tuple_model():
    model = af.Collection(gaussian=make_model(sigma=1), extra=np.ones(2))
    model.offset = 3.0
    return model


@pytest.mark.parametrize("make", [fixed_model, relational_model, tuple_model])
def test__constants_and_relations_do_not_change_between_steps(make):
    model = make()

    first, second = (
        fingerprint_of(step_model(model, mean, 1.0), priors_by_id=True)
        for mean in (1.0, 2.0)
    )
    assert first is not None
    assert first == second


def test__a_model_with_a_constant_and_a_relation_is_compiled_once():
    model, analysis, cache = fixed_model(), make_analysis(), CompiledObjectives()
    model.sigma = 2.0 * model.centre + 1.0

    for mean in (10.0, 8.0, 6.0):
        step = step_model(model, mean, 1.0)
        value = fitness_from(step, analysis, cache)(VECTOR[:1])
    assert len(traces) == 1
    assert value == Fitness(model=step, analysis=analysis)(VECTOR[:1])

    model.sigma = 2.0 * model.centre + 2.0
    changed = fitness_from(model, analysis, cache)(VECTOR[:1])
    assert changed != value
    assert changed == Fitness(model=model, analysis=analysis)(VECTOR[:1])


class FallbackAnalysis(CountingAnalysis):
    """
    A likelihood that always fails and is rescued by another analysis.
    """

    new_each_time = False

    def log_likelihood_function(self, instance):
        return super().log_likelihood_function(instance=instance) * np.nan

    def fallback_analysis(self):
        if self.new_each_time:
            return make_analysis(self.level)
        return self.rescue


@pytest.mark.parametrize("new_each_time", [False, True])
def test__the_fallback_is_compiled_once(new_each_time):
    model, cache = make_model(), CompiledObjectives()
    analysis = make_analysis(cls=FallbackAnalysis)
    analysis.new_each_time = new_each_time
    analysis.level, analysis.rescue = 1.0, make_analysis(1.0)

    def rescued(mean):
        fitness = fitness_from(step_model(model, mean, 1.0), analysis, cache)
        value = fitness.call_wrap(VECTOR)
        assert fitness.fallback_counts["rescued"] == 1
        return value

    expected = Fitness(model=model, analysis=make_analysis(1.0))(VECTOR)
    traces.clear()
    assert [rescued(mean) for mean in (10.0, 8.0, 6.0)] == [expected] * 3
    # The primary and the fallback.
    assert len(traces) == 2

    analysis.level, analysis.rescue.data = 2.0, np.full(N_PIXELS, 2.0)
    changed = rescued(10.0)
    assert changed != expected
    assert changed == Fitness(model=model, analysis=make_analysis(2.0))(VECTOR)


def test__a_fallback_changed_since_it_was_compiled_is_not_reused():
    model, cache = make_model(), CompiledObjectives()
    first, second = make_analysis(), make_analysis()

    def objective(analysis):
        return cache.objective(
            "key", model, analysis, build=lambda trace: object(), same_analysis=False
        )

    kept = objective(first)
    assert objective(second) is kept
    rebind_data(first)
    assert objective(second) is not kept


class WideGaussian(af.ex.Gaussian):
    def model_data_from(self, xvalues, xp=np):
        return 2.0 * super().model_data_from(xvalues=xvalues, xp=xp)


def swap_priors(model):
    model.centre, model.sigma = model.sigma, model.centre


def change_constant(model):
    model.sigma = 2.0


def change_class(model):
    model.cls = WideGaussian


def add_assertion(model):
    model.add_assertion(model.centre > 100.0)


@pytest.mark.parametrize(
    "change", [swap_priors, change_constant, change_class, add_assertion]
)
def test__one_analysis_used_with_two_models(change):
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()
    if change is change_constant:
        model.sigma = 1.0

    vector = VECTOR[: model.prior_count]
    before = fitness_from(model, analysis, cache)(vector)
    change(model)
    after = fitness_from(model, analysis, cache)(vector)

    assert len(traces) == 2
    assert after != before
    assert after == Fitness(model=model, analysis=analysis)(vector)


def test__a_model_changed_after_its_step_does_not_reach_the_objective():
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()
    step = step_model(model, 10.0, 3.0)
    first = fitness_from(step, analysis, cache, batched=True)(VECTOR)

    step.cls = WideGaussian

    # Another batch length traces the objective again.
    second = fitness_from(step_model(model, 1.0, 1.0), analysis, cache, batched=True)(
        np.array([VECTOR, VECTOR])
    )
    assert len(cache) == 1
    assert list(second) == [first[0], first[0]]


class CachingAnalysis(CountingAnalysis):
    """
    An analysis which keeps something it computed during its first likelihood.
    """

    def log_likelihood_function(self, instance):
        self.weights = 1.0 / self.noise_map
        return super().log_likelihood_function(instance=instance)


def test__state_filled_while_tracing_is_still_reused():
    model, cache = make_model(), CompiledObjectives()
    analysis = make_analysis(cls=CachingAnalysis)

    for _ in range(3):
        fitness_from(model, analysis, cache)(VECTOR)

    assert len(traces) == 1


def test__an_analysis_changed_between_construction_and_trace():
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()
    original = analysis.data

    fitness = fitness_from(model, analysis, cache)
    rebind_data(analysis)
    fitness(VECTOR)
    analysis.data = original

    value = fitness_from(model, analysis, cache)(VECTOR)
    assert value == Fitness(model=model, analysis=analysis)(VECTOR)


def test__unpicklable_state_is_never_reused():
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()
    analysis.lock = threading.Lock()

    assert fingerprint_of(analysis) is None

    for _ in range(2):
        fitness_from(model, analysis, cache)(VECTOR)

    assert len(traces) == 2
    assert len(cache) == 0


def test__fingerprint_of_functions():
    def scaled(factor):
        return lambda value: factor * value

    values = [1.0]
    closure = scaled(values)

    before = fingerprint_of([closure])
    assert before == fingerprint_of([closure])
    values.append(2.0)
    assert before != fingerprint_of([closure])


def test__a_fingerprint_keeps_what_it_compares_by_identity():
    """
    Else a new function could be given the id of one that is gone, and pass for it.
    """

    def make():
        return lambda: None

    function = make()
    reference = weakref.ref(function)
    fingerprint = fingerprint_of([function])
    del function
    gc.collect()
    assert reference() is not None

    del fingerprint
    gc.collect()
    assert reference() is None


def test__fingerprint_of_a_recursive_function():
    def recursive():
        return recursive

    before = fingerprint_of(recursive)
    assert before is not None
    assert before == fingerprint_of(recursive)


class CavityAnalysis(CountingAnalysis):
    def log_likelihood_function(self, instance):
        cavity_mean = sum(m.mean for m in self._cavity_mean_field.values())
        return super().log_likelihood_function(instance=instance) - cavity_mean


def test__a_factor_that_reads_the_ep_state_is_never_reused():
    analysis = make_analysis(cls=CavityAnalysis)
    factor = g.EPAnalysisFactor(make_model(), analysis)

    assert compiled_objectives_for(factor) is None
    assert compiled_objectives_for(g.AnalysisFactor(make_model(), analysis)) is not None

    ep_run(searches()[1](), factor_cls=g.EPAnalysisFactor, max_steps=2)
    assert len(traces) == 4


def test__numpy_and_hierarchical_factors_have_no_cache():
    analysis = af.ex.Analysis(data=np.ones(3), noise_map=np.ones(3), use_jax=False)
    assert compiled_objectives_for(g.AnalysisFactor(make_model(), analysis)) is None

    hierarchical = g.HierarchicalFactor(
        af.GaussianPrior, mean=af.GaussianPrior(0.0, 1.0), sigma=af.UniformPrior(0.1, 1)
    )
    hierarchical.add_drawn_variable(af.GaussianPrior(0.0, 1.0))
    assert compiled_objectives_for(hierarchical.factors[0]) is None


@pytest.mark.parametrize("make_search", searches()[1:])
def test__no_fitness_or_sampler_is_kept(make_search, monkeypatch):
    references = []
    original_init = Fitness.__init__

    def recording_init(self, *args, **kwargs):
        references.append(weakref.ref(self))
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(Fitness, "__init__", recording_init)

    search = make_search()
    _, factors, result = ep_run(search, n_factors=1, max_steps=2)
    gc.collect()

    assert len(references) >= 2
    assert all(reference() is None for reference in references)
    # The likelihood and the latent variables
    assert len(factors[0].__dict__["_compiled_objectives"]) == 2
    # An ordinary fit with the same search afterwards does not see the factor's cache.
    assert search._compiled_objectives is None


def test__the_cache_is_bounded():
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()

    for resample_figure_of_merit in range(1, 3 * MAX_OBJECTIVES):
        fitness_from(
            model, analysis, cache, resample_figure_of_merit=-1.0 * resample_figure_of_merit
        )

    assert len(cache) == MAX_OBJECTIVES


def test__the_cache_is_not_pickled_and_not_part_of_an_identifier():
    search = searches()[1]()
    factor = g.AnalysisFactor(make_model(), make_analysis(), name="factor")

    def identity():
        return (
            Identifier([search, factor.prior_model]).hash_list,
            ep_identity_from([factor], {factor: search}, SimplerUpdater()),
        )

    before = identity()

    cache = compiled_objectives_for(factor)
    fitness = fitness_from(factor.prior_model, factor.analysis, cache)
    fitness(VECTOR)
    search._compiled_objectives = cache
    assert len(cache) == 1

    assert identity() == before
    assert len(pickle.loads(pickle.dumps(factor)).__dict__["_compiled_objectives"]) == 0
    assert pickle.loads(pickle.dumps(fitness))(VECTOR) == fitness(VECTOR)


class Weights:
    def weight(self, value):
        return value


class RobustWeights(Weights):
    def weight(self, value):
        return 10 * value


@pytest.mark.parametrize("wrap", [lambda f: f, lambda f: functools.partial(f)])
def test__bound_methods_of_one_name_are_told_apart(wrap):
    # Both pickle as `getattr(weights, "weight")`
    weights = RobustWeights()
    own, inherited = weights.weight, super(RobustWeights, weights).weight
    assert fingerprint_of(wrap(own)) == fingerprint_of(wrap(weights.weight))
    assert fingerprint_of(wrap(own)) != fingerprint_of(wrap(inherited))


@pytest.mark.parametrize("order", ["C", "F"])
def test__a_large_dataset_has_a_fingerprint(order):
    # An array of 64 KiB or more is written as one buffer
    data = np.asarray(np.arange(20000.0).reshape(100, 200), order=order)
    before = fingerprint_of(data)
    assert before is not None and before == fingerprint_of(data.copy(order="K"))
    data[50, 50] += 1.0
    assert fingerprint_of(data) != before


class TupleComponent:
    def __init__(self, centre=(0.0, 0.0), id=0.0):
        self.centre = centre
        self.id = id


def test__tuple_parameters_and_a_parameter_named_id():
    x, y = af.UniformPrior(0.0, 1.0), af.UniformPrior(0.0, 1.0)

    def model(id):
        component = af.Model(TupleComponent)
        component.centre.centre_0, component.centre.centre_1 = x, y
        component.id = id
        return component

    first, second = model(1.0), model(1.0)
    assert first.centre.id != second.centre.id
    before = fingerprint_of(first, priors_by_id=True)
    assert fingerprint_of(second, priors_by_id=True) == before
    assert fingerprint_of(model(3.0), priors_by_id=True) != before


def test__replaced_code_is_seen():
    def function(x):
        return x

    before = fingerprint_of(function)
    function.__code__ = (lambda x: 2 * x).__code__
    assert fingerprint_of(function) != before
