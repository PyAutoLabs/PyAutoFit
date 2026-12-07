"""
The fallback-analysis hook on a factor graph fitted as one analysis:
`FactorGraphModel.fallback_analysis` and `Fitness.call_wrap`'s rescue of a whole-graph row.

A graph offers a fallback when any of its factors does: a copy of the graph with those factors on
their fallback analyses. A row one factor fails closed on is re-scored through the whole copy. These
tests pin the swap (which factors change, nesting, `None` when nothing has a fallback), that the
original graph is never changed, and the rescue on numpy (in-process) and batched JAX (in a
subprocess: building a JAX `Fitness` registers pytrees that cannot be unregistered).
"""

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import autofit as af
from autofit.graphical.declarative.factor.analysis import FactorCallable
from autofit.non_linear.fitness import Fitness

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


class FailClosedAnalysis(af.Analysis):
    """
    log L = -centre ** 2 + offset, but NaN (a fail-closed primary) when `centre > fail_above`.

    `fallback` is the analysis `fallback_analysis` returns; `None` means no fallback.
    """

    def __init__(self, fail_above, fallback=None, offset=0.0, use_jax=False):
        super().__init__(use_jax=use_jax)
        self.fail_above = fail_above
        self.fallback = fallback
        self.offset = offset

    def log_likelihood_function(self, instance):
        xp = self._xp
        centre = instance.centre
        log_likelihood = -(centre**2) + self.offset
        return xp.where(centre > self.fail_above, xp.nan, log_likelihood)

    def fallback_analysis(self):
        return self.fallback


class SteadyAnalysis(af.Analysis):
    """
    log L = -0.5 * centre ** 2, never fails and offers no fallback.
    """

    def log_likelihood_function(self, instance):
        return -0.5 * instance.centre**2


def _model():
    model = af.Model(af.ex.Gaussian)
    model.centre = af.UniformPrior(lower_limit=-10.0, upper_limit=10.0)
    model.normalization = 1.0
    model.sigma = 1.0
    return model


def _graph(use_jax=False):
    """
    Two factors: `flaky` fails closed above 1 and its fallback (offset -1) above 3.5; `steady`
    never fails and has no fallback.
    """
    fallback = FailClosedAnalysis(fail_above=3.5, offset=-1.0, use_jax=use_jax)
    flaky = af.AnalysisFactor(
        prior_model=_model(),
        analysis=FailClosedAnalysis(fail_above=1.0, fallback=fallback, use_jax=use_jax),
        name="flaky",
    )
    if use_jax:
        steady_analysis = FailClosedAnalysis(fail_above=1.0e9, use_jax=True)
    else:
        steady_analysis = SteadyAnalysis()
    steady = af.AnalysisFactor(
        prior_model=_model(), analysis=steady_analysis, name="steady"
    )
    return af.FactorGraphModel(flaky, steady), fallback


def _rows(graph, centres):
    """
    Parameter vectors of the graph's `global_prior_model` for (flaky centre, steady centre) pairs.
    """
    model = graph.global_prior_model
    flaky_centre = graph._model_factors[0].prior_model.centre
    first = model.priors_ordered_by_id[0]
    if first is flaky_centre:
        return np.array(centres, dtype=float)
    return np.array(centres, dtype=float)[:, ::-1]


def _fitness(graph, batched=True, **kwargs):
    return Fitness(
        model=graph.global_prior_model,
        analysis=graph,
        resample_figure_of_merit=-1.0e99,
        batched=batched,
        **kwargs,
    )


#: (flaky, steady) centres: row 0 passes the primary; row 1 is rescued by flaky's fallback;
#: row 2 fails both.
CENTRES = [[0.5, 1.0], [2.0, 1.0], [4.0, 1.0]]


def test_fallback_swaps_only_factors_that_have_one():
    graph, fallback = _graph()
    flaky, steady = graph._model_factors

    copy = graph.fallback_analysis()

    assert isinstance(copy, af.FactorGraphModel)
    assert copy is not graph
    new_flaky, new_steady = copy._model_factors

    assert new_steady is steady
    assert new_flaky is not flaky
    assert new_flaky.analysis is fallback
    assert new_flaky._factor.analysis is fallback
    assert new_flaky.prior_model is flaky.prior_model
    assert new_flaky.name == flaky.name
    assert new_flaky.optimiser is flaky.optimiser


def test_original_graph_is_unchanged():
    graph, fallback = _graph()
    factors = graph._model_factors
    flaky, steady = factors
    primary = flaky.analysis
    flaky_callable = flaky._factor

    graph.fallback_analysis()

    assert graph._model_factors is factors
    assert graph._model_factors == [flaky, steady]
    assert flaky.analysis is primary
    assert isinstance(flaky_callable, FactorCallable)
    assert flaky._factor is flaky_callable
    assert flaky_callable.analysis is primary
    assert steady._factor.analysis is steady.analysis


def test_no_fallback_anywhere_returns_none():
    graph = af.FactorGraphModel(
        af.AnalysisFactor(prior_model=_model(), analysis=SteadyAnalysis()),
        af.AnalysisFactor(
            prior_model=_model(), analysis=FailClosedAnalysis(fail_above=1.0)
        ),
    )

    assert graph.fallback_analysis() is None

    fitness = _fitness(graph)
    fitness.call_wrap(np.array([[0.5, 2.0]]))
    assert fitness._fallback_fitness is None
    assert fitness.fallback_counts["evaluated"] == 0


def test_hierarchical_factor_is_kept():
    graph, _ = _graph()
    flaky, steady = graph._model_factors

    hierarchical = af.HierarchicalFactor(
        af.GaussianPrior,
        mean=af.GaussianPrior(mean=0.0, sigma=1.0),
        sigma=1.0,
    )
    hierarchical.add_drawn_variable(flaky.prior_model.centre)
    hierarchical.add_drawn_variable(steady.prior_model.centre)
    graph.add(hierarchical)

    copy = graph.fallback_analysis()

    assert copy._model_factors[2] is hierarchical
    assert copy._model_factors[1] is steady
    assert copy._model_factors[0].analysis is flaky.analysis.fallback


def test_nested_graph_falls_back():
    inner, fallback = _graph()
    outer_steady = af.AnalysisFactor(
        prior_model=_model(), analysis=SteadyAnalysis(), name="outer"
    )
    outer = af.FactorGraphModel(inner, outer_steady)

    copy = outer.fallback_analysis()

    new_inner, new_steady = copy._model_factors
    assert new_steady is outer_steady
    assert new_inner is not inner
    assert new_inner._model_factors[0].analysis is fallback
    assert inner._model_factors[0].analysis is not fallback

    # Evaluated on an instance: the copy scores the fallback, the original fails closed.
    instance = outer.global_prior_model.instance_from_prior_medians()
    instance[0][0].centre = 2.0
    instance[0][1].centre = 1.0
    instance[1].centre = 0.0
    assert np.isnan(outer.log_likelihood_function(instance))
    assert copy.log_likelihood_function(instance) == pytest.approx(-5.5, rel=1e-12)

    nothing_inner = af.FactorGraphModel(
        af.AnalysisFactor(prior_model=_model(), analysis=SteadyAnalysis())
    )
    assert af.FactorGraphModel(nothing_inner, outer_steady).fallback_analysis() is None


def test_call_wrap_rescues_the_graph_row():
    graph, _ = _graph()
    fitness = _fitness(graph, store_history=True)

    values = fitness.call_wrap(_rows(graph, CENTRES))

    # flaky primary -0.25, steady -0.5
    assert values[0] == pytest.approx(-0.75, rel=1e-12)
    # flaky fallback (-4 - 1), steady -0.5
    assert values[1] == pytest.approx(-5.5, rel=1e-12)
    assert values[2] == -1.0e99
    assert np.array_equal(fitness.log_likelihood_history_list[-1], values)
    assert fitness.fallback_counts == {
        "evaluated": 3,
        "sent": 2,
        "rescued": 1,
        "resampled": 1,
    }

    # The fitness's graph is still the primary one.
    assert fitness.analysis is graph
    assert graph._model_factors[0].analysis.fallback is not None


def test_scalar_call_wrap_rescues_the_graph_row():
    graph, _ = _graph()
    fitness = _fitness(graph, batched=False)
    rows = _rows(graph, CENTRES)

    assert fitness.call_wrap(rows[1]) == pytest.approx(-5.5, rel=1e-12)
    assert fitness.call_wrap(rows[2]) == -1.0e99


def test_graph_fitness_pickles():
    graph, _ = _graph()
    fitness = _fitness(graph)
    rows = _rows(graph, CENTRES)

    values = fitness.call_wrap(rows)
    assert fitness._fallback_fitness is not None

    restored = pickle.loads(pickle.dumps(fitness))

    assert restored._fallback_fitness is None
    assert restored.fallback_counts == fitness.fallback_counts
    assert np.allclose(restored.call_wrap(rows), values, rtol=1e-12)


# ------------------------------------------------------------------------------------- JAX


def _jax_check():
    """
    The JAX half, run in a fresh interpreter (`python <this file> jax`): a batched whole-graph fit
    rescues the row its JAX factor fails closed on.
    """
    import jax

    jax.config.update("jax_enable_x64", True)

    graph, _ = _graph(use_jax=True)
    assert graph.is_jax
    fitness = _fitness(graph, store_history=True)
    rows = _rows(graph, CENTRES)

    values = np.asarray(fitness.call_wrap(rows))
    # steady here is -centre ** 2 (a JAX FailClosedAnalysis that never fails): -1.
    assert np.allclose(values[:2], [-1.25, -6.0], rtol=1e-12), values
    assert values[2] == -1.0e99, values
    assert np.array_equal(fitness.log_likelihood_history_list[-1], values)
    assert fitness.fallback_counts == {
        "evaluated": 3,
        "sent": 2,
        "rescued": 1,
        "resampled": 1,
    }, fitness.fallback_counts

    plain, _ = _graph(use_jax=True)
    plain._model_factors[0].analysis.fallback = None
    plain_fitness = _fitness(plain)
    plain_values = np.asarray(plain_fitness.call_wrap(rows))
    assert plain_values[1] == -1.0e99, plain_values
    assert plain_fitness._fallback_fitness is None
    print("JAX_GRAPH_FALLBACK_OK")


def test_jax_graph_fallback_in_subprocess():
    pytest.importorskip("jax")

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2])] + sys.path
    )
    env.setdefault("JAX_PLATFORMS", "cpu")

    result = subprocess.run(
        [sys.executable, __file__, "jax"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert "JAX_GRAPH_FALLBACK_OK" in result.stdout, result.stdout + result.stderr


if __name__ == "__main__" and sys.argv[1:] == ["jax"]:
    _jax_check()
