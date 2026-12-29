"""
The search summary's likelihood timing never compiles the likelihood again (PyAutoFit#1852).

`SearchUpdater._profile_and_summarize` times one likelihood evaluation for `search.summary`.
It used to call `call_wrap` on a single vector, which a batched JAX `Fitness` promotes to a
batch of one: a new input shape for `jax.jit(jax.vmap(call))`, so a full retrace and XLA
compile of the likelihood, which then was timed as the "evaluation". On the Pandora cluster
tutorial that was ~275 s per cold run and a reported evaluation time of 86 s.

`Fitness.time_figure_of_merit` now reuses the batch width the search last called with. These
tests count traces with an analysis whose Python likelihood body runs only while tracing.
"""

import pickle
from unittest.mock import MagicMock

import numpy as np
import pytest

import autofit as af
from autofit.non_linear.fitness import Fitness
from autofit.non_linear.search.updater import SearchUpdater

jax = pytest.importorskip("jax")


class CountingAnalysis(af.ex.Analysis):
    """
    The example 1D Gaussian analysis, counting how often its likelihood body runs: under
    `jax.jit` that is a count of traces, not of evaluations.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_count = 0

    def log_likelihood_function(self, instance, **kwargs):
        self.trace_count += 1
        return super().log_likelihood_function(instance=instance, **kwargs)


def _make_fitness(use_jax=True, **kwargs):
    model = af.Model(af.ex.Gaussian)
    analysis = CountingAnalysis(
        data=np.ones(20),
        noise_map=np.ones(20) * 0.1,
        use_jax=use_jax,
    )
    return Fitness(model=model, analysis=analysis, **kwargs)


def _vector(fitness):
    return np.array(fitness.model.physical_values_from_prior_medians)


def _batch(fitness, rows):
    return np.tile(_vector(fitness), (rows, 1))


def test__batched__times_the_compiled_width_without_a_new_trace():
    fitness = _make_fitness(batched=True)

    fitness.call_wrap(_batch(fitness, 8))

    assert fitness.analysis.trace_count == 1
    assert fitness._call.__wrapped__._cache_size() == 1

    seconds = fitness.time_figure_of_merit(_vector(fitness))

    # No retrace, no second executable: the batch-of-8 program was reused.
    assert fitness.analysis.trace_count == 1
    assert fitness._call.__wrapped__._cache_size() == 1

    # A per-evaluation time of a compiled 20-pixel Gaussian, not a compile.
    assert 0.0 < seconds < 1.0


def test__batched__no_compiled_width_returns_none_and_compiles_nothing():
    fitness = _make_fitness(batched=True)

    assert fitness.time_figure_of_merit(_vector(fitness)) is None
    assert fitness.analysis.trace_count == 0


def test__batched__bookkeeping_runs_as_for_a_call_wrap(monkeypatch):
    fitness = _make_fitness(batched=True)
    fitness.call_wrap(_batch(fitness, 4))

    recorded = []
    monkeypatch.setattr(
        fitness,
        "_record",
        lambda parameters, figure_of_merit: recorded.append(
            (np.asarray(parameters), np.asarray(figure_of_merit))
        ),
    )

    fitness.time_figure_of_merit(_vector(fitness))

    (parameters, figure_of_merit), = recorded
    assert parameters.shape == (1, fitness.model.prior_count)
    assert np.array_equal(parameters[0], _vector(fitness))
    assert figure_of_merit.shape == (1,)
    assert figure_of_merit[0] == pytest.approx(
        float(np.asarray(fitness.call_wrap(_vector(fitness)))[0])
    )


def test__scalar__reuses_the_compiled_shape():
    fitness = _make_fitness(batched=False)

    assert fitness.time_figure_of_merit(_vector(fitness)) is None

    fitness.call_wrap(_vector(fitness))
    assert fitness.analysis.trace_count == 1

    seconds = fitness.time_figure_of_merit(_vector(fitness))

    assert fitness.analysis.trace_count == 1
    assert seconds > 0.0


def test__store_history__keeps_the_call_wrap_path():
    """
    A history-storing `Fitness` (LBFGS with `should_plot_start_point`) turns its history into
    samples, so the summary's call must still append to it exactly as before.
    """
    fitness = _make_fitness(batched=False, store_history=True)

    seconds = fitness.time_figure_of_merit(_vector(fitness))

    assert seconds > 0.0
    assert len(fitness.parameters_history_list) == 1


def test__numpy__times_one_call_wrap():
    fitness = _make_fitness(use_jax=False, batched=True)

    seconds = fitness.time_figure_of_merit(_vector(fitness))

    assert seconds > 0.0
    assert fitness.analysis.trace_count == 1


def test__compiled_width_is_not_pickled():
    fitness = _make_fitness(batched=True)
    fitness.call_wrap(_batch(fitness, 4))

    restored = pickle.loads(pickle.dumps(fitness))

    # The restored `Fitness` has no compiled objective, so it must not claim one.
    assert restored.time_figure_of_merit(_vector(restored)) is None


def _updater(paths) -> SearchUpdater:
    import logging

    return SearchUpdater(
        paths=paths,
        timer=MagicMock(),
        search_logger=logging.getLogger("test_fitness_summary_timing"),
        plot_results_func=MagicMock(),
        samples_from_func=MagicMock(),
        disable_output=False,
        iterations_per_full_update=1.0,
    )


def test__profile_and_summarize__no_trace_and_per_evaluation_time():
    fitness = _make_fitness(batched=True)
    fitness.call_wrap(_batch(fitness, 8))

    samples = MagicMock()
    samples.max_log_likelihood.return_value = list(_vector(fitness))
    paths = MagicMock()

    _updater(paths)._profile_and_summarize(
        samples=samples,
        analysis=fitness.analysis,
        fitness=fitness,
        instance=None,
        latent_samples=None,
        visualization_time=0.0,
    )

    assert fitness.analysis.trace_count == 1

    seconds = paths.save_summary.call_args.kwargs["log_likelihood_function_time"]
    assert 0.0 < seconds < 1.0


def test__profile_and_summarize__falls_back_to_sampler_time():
    fitness = _make_fitness(batched=True)

    samples = MagicMock()
    samples.max_log_likelihood.return_value = list(_vector(fitness))
    samples.time = 10.0
    samples.total_samples = 100
    paths = MagicMock()

    _updater(paths)._profile_and_summarize(
        samples=samples,
        analysis=fitness.analysis,
        fitness=fitness,
        instance=None,
        latent_samples=None,
        visualization_time=0.0,
    )

    assert fitness.analysis.trace_count == 0
    assert paths.save_summary.call_args.kwargs[
        "log_likelihood_function_time"
    ] == pytest.approx(0.1)


def test__summary_without_timing_omits_the_timing_lines(tmp_path):
    from autofit.text import text_util

    samples = MagicMock()
    samples.time = None
    samples.total_samples = 10
    samples.samples_info = {}

    filename = tmp_path / "search.summary"
    text_util.search_summary_to_file(
        samples=samples,
        log_likelihood_function_time=None,
        filename=filename,
    )

    assert "Evaluation Time" not in filename.read_text()


def test__nautilus_fit__summary_timing_adds_no_trace(monkeypatch, tmp_path):
    """
    End to end: a short JAX Nautilus fit, counting the likelihood traces made inside every
    `_profile_and_summarize` call. There are none.
    """
    pytest.importorskip("nautilus")
    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)

    model = af.Model(af.ex.Gaussian)
    analysis = CountingAnalysis(
        data=np.ones(20),
        noise_map=np.ones(20) * 0.1,
        use_jax=True,
    )

    traces_inside = []
    times = []
    original = SearchUpdater._profile_and_summarize

    def counting(self, *args, **kwargs):
        before = analysis.trace_count
        original(self, *args, **kwargs)
        traces_inside.append(analysis.trace_count - before)
        times.append(
            kwargs["fitness"].time_figure_of_merit(
                kwargs["samples"].max_log_likelihood(as_instance=False)
            )
        )

    monkeypatch.setattr(SearchUpdater, "_profile_and_summarize", counting)

    search = af.Nautilus(
        name="summary_timing",
        path_prefix=str(tmp_path),
        n_live=20,
        n_batch=10,
        n_like_max=100,
        # Training Nautilus's default four networks per bound took most of this test.
        n_networks=1,
    )
    search.fit(model=model, analysis=analysis)

    assert traces_inside and all(count == 0 for count in traces_inside)
    assert all(seconds is not None and seconds < 1.0 for seconds in times)
