"""
An EP run compiles the JAX likelihood of each factor once, not once per sweep, and a reused
likelihood never carries over anything of an earlier step (``autofit.non_linear.compile_cache``).

Under ``jax.jit`` the Python body of a likelihood runs only while it is traced, so counting
its calls counts the traces. The JAX trace preflight and the search share one trace.
"""
import gc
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
)
from autofit.non_linear.fitness import Fitness

pytest.importorskip("jax")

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


@pytest.mark.parametrize("convert_to_chi_squared", [False, True])
def test__log_posterior_uses_the_cavity_of_its_own_step(convert_to_chi_squared):
    model, analysis, cache = make_model(), make_analysis(), CompiledObjectives()
    kwargs = dict(
        fom_is_log_likelihood=False, convert_to_chi_squared=convert_to_chi_squared
    )

    values = []
    for mean, sigma in ((10.0, 3.0), (2.0, 0.1)):
        step = step_model(model, mean, sigma)
        value = fitness_from(step, analysis, cache, **kwargs)(VECTOR)
        assert value == Fitness(model=step, analysis=analysis, **kwargs)(VECTOR)
        values.append(value)

    assert values[0] != values[1]
    assert len(cache) == 0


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


def test__no_fitness_or_sampler_is_kept(monkeypatch):
    references = []
    original_init = Fitness.__init__

    def recording_init(self, *args, **kwargs):
        references.append(weakref.ref(self))
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(Fitness, "__init__", recording_init)

    search = searches()[1]()
    _, factors, result = ep_run(search, n_factors=1, max_steps=2)
    gc.collect()

    assert len(references) >= 2
    assert all(reference() is None for reference in references)
    assert len(factors[0].__dict__["_compiled_objectives"]) == 1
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
