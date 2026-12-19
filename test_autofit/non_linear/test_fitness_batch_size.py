"""
`Fitness` names its two batch widths apart (PyAutoFit#1884).

`lh_batch_size` is the likelihood batch width: how many model evaluations a search sends the
batched objective at once, which drives VRAM. `latent_batch_size` is how many samples
`compute_latent_samples` evaluates per call at the end of a fit. The single `batch_size` that
named both still works for one deprecation cycle.
"""

import logging
import pickle
import warnings
from unittest.mock import MagicMock

import numpy as np
import pytest

import autofit as af
from autofit import SamplesPDF
from autofit.non_linear.fitness import Fitness
from autofit.non_linear.search.updater import SearchUpdater
from autonerves import conf


class FwhmLatent(af.Latent):
    @staticmethod
    def keys(analysis):
        return ["fwhm"]

    @staticmethod
    def variables(analysis, parameters, model):
        instance = model.instance_from_vector(vector=parameters)
        return (instance.fwhm,)


class FwhmAnalysis(af.Analysis):
    Latent = FwhmLatent

    def log_likelihood_function(self, instance):
        return 1.0


def _fitness(**kwargs):
    return Fitness(
        model=af.Model(af.ex.Gaussian), analysis=af.ex.Analysis(data=np.ones(5), noise_map=np.ones(5)), **kwargs
    )


def test_the_two_widths_are_set_apart_and_batch_size_reads_the_likelihood_width():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        fitness = _fitness(lh_batch_size=7, latent_batch_size=3)

    assert fitness.lh_batch_size == 7
    assert fitness.latent_batch_size == 3
    assert fitness.batch_size == 7


def test_both_widths_default_to_none():
    fitness = _fitness()

    assert fitness.lh_batch_size is None
    assert fitness.latent_batch_size is None
    assert fitness.batch_size is None


def test_the_deprecated_batch_size_warns_and_sets_both_widths():
    with pytest.warns(DeprecationWarning, match="lh_batch_size"):
        fitness = _fitness(batch_size=5)

    assert fitness.latent_batch_size == 5
    assert fitness.lh_batch_size == 5
    assert fitness.batch_size == 5


def test_an_explicit_width_wins_over_the_deprecated_batch_size():
    with pytest.warns(DeprecationWarning):
        fitness = _fitness(batch_size=5, lh_batch_size=40)

    assert fitness.lh_batch_size == 40
    assert fitness.latent_batch_size == 5

    with pytest.warns(DeprecationWarning):
        fitness = _fitness(batch_size=5, latent_batch_size=2)

    assert fitness.lh_batch_size == 5
    assert fitness.latent_batch_size == 2


def test_a_fitness_pickled_before_the_split_restores_both_widths():
    fitness = _fitness(lh_batch_size=7, latent_batch_size=3)
    state = fitness.__getstate__()
    state.pop("lh_batch_size")
    state.pop("latent_batch_size")
    state["batch_size"] = 6

    restored = Fitness.__new__(Fitness)
    restored.__setstate__(state)

    assert restored.lh_batch_size == 6
    assert restored.latent_batch_size == 6
    assert restored.batch_size == 6
    assert "batch_size" not in restored.__dict__


def test_the_widths_survive_a_pickle_round_trip():
    restored = pickle.loads(pickle.dumps(_fitness(lh_batch_size=7, latent_batch_size=3)))

    assert restored.lh_batch_size == 7
    assert restored.latent_batch_size == 3


def test_nautilus_sets_both_widths_to_n_batch():
    pytest.importorskip("jax")
    search = af.Nautilus(n_batch=40)
    analysis = af.ex.Analysis(data=np.ones(5), noise_map=np.ones(5), use_jax=True)

    overrides = search.fitness_overrides(analysis)

    assert overrides["lh_batch_size"] == 40
    assert overrides["latent_batch_size"] == 40
    assert "batch_size" not in overrides


def test_nautilus_force_x1_cpu_sets_both_widths_to_n_batch():
    search = af.Nautilus(n_batch=40, force_x1_cpu=True)
    analysis = af.ex.Analysis(data=np.ones(5), noise_map=np.ones(5))

    overrides = search.fitness_overrides(analysis)

    assert overrides["lh_batch_size"] == 40
    assert overrides["latent_batch_size"] == 40
    assert overrides["batched"] is False
    assert "batch_size" not in overrides


def _samples(n):
    sample_list = [
        af.Sample(
            log_likelihood=1.0,
            log_prior=0.0,
            weight=1.0,
            kwargs={"centre": 1.0, "normalization": 2.0, "sigma": 1.0 + 0.1 * i},
        )
        for i in range(n)
    ]
    return SamplesPDF(model=af.Model(af.ex.Gaussian), sample_list=sample_list)


def _latent_kwargs(fitness, samples, monkeypatch):
    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
    monkeypatch.delenv("PYAUTO_SKIP_LATENTS", raising=False)
    output = conf.instance["output"]
    originals = {
        key: output[key] for key in ("latent_after_fit", "latent_draw_via_pdf")
    }
    output["latent_after_fit"] = True
    output["latent_draw_via_pdf"] = False
    try:
        latent = SearchUpdater(
            paths=MagicMock(),
            timer=MagicMock(),
            search_logger=logging.getLogger("test_fitness_batch_size"),
            plot_results_func=MagicMock(),
            samples_from_func=MagicMock(),
            disable_output=False,
            iterations_per_full_update=1.0,
        )._compute_latent_samples(
            samples=samples,
            samples_save=samples,
            analysis=FwhmAnalysis(),
            fitness=fitness,
            during_analysis=False,
        )
    finally:
        for key, value in originals.items():
            output[key] = value
    return [sample.kwargs for sample in latent.sample_list]


def test_the_updater_chunks_latent_samples_at_latent_batch_size(monkeypatch):
    analysis = MagicMock()
    analysis.compute_latent_samples.return_value = None
    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
    monkeypatch.delenv("PYAUTO_SKIP_LATENTS", raising=False)
    output = conf.instance["output"]
    originals = {
        key: output[key] for key in ("latent_after_fit", "latent_draw_via_pdf")
    }
    output["latent_after_fit"] = True
    output["latent_draw_via_pdf"] = False
    try:
        SearchUpdater(
            paths=MagicMock(),
            timer=MagicMock(),
            search_logger=logging.getLogger("test_fitness_batch_size"),
            plot_results_func=MagicMock(),
            samples_from_func=MagicMock(),
            disable_output=False,
            iterations_per_full_update=1.0,
        )._compute_latent_samples(
            samples=MagicMock(),
            samples_save=MagicMock(),
            analysis=analysis,
            fitness=_fitness(lh_batch_size=40, latent_batch_size=3),
            during_analysis=False,
        )
    finally:
        for key, value in originals.items():
            output[key] = value

    assert analysis.compute_latent_samples.call_args.kwargs["batch_size"] == 3


def test_latent_samples_at_latent_batch_size_match_the_deprecated_batch_size(
    monkeypatch,
):
    """
    The witness: with `latent_batch_size` equal to the old `batch_size`, the latent samples are
    bit-identical, over a sample count the width does not divide (a ragged last chunk).
    """
    samples = _samples(11)

    with pytest.warns(DeprecationWarning):
        legacy = _fitness(batch_size=4)

    via_legacy = _latent_kwargs(legacy, samples, monkeypatch)
    via_split = _latent_kwargs(
        _fitness(lh_batch_size=40, latent_batch_size=4), samples, monkeypatch
    )

    assert len(via_split) == 11
    assert via_split == via_legacy
