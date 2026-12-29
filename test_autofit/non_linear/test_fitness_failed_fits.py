"""
Fits which fail with an error on NumPy are resampled, unless no fit of the search ever succeeds.
"""
import logging
import pickle
from multiprocessing import get_context

import numpy as np
import pytest

import autofit as af
from autofit.non_linear import fitness as fitness_module
from autofit.non_linear.fitness import Fitness

RESAMPLE = -1.0e99


class Analysis(af.Analysis):
    """
    A fit fails for a normalization above `limit`.
    """

    def __init__(self, limit):
        super().__init__(use_jax=False)
        self.limit = limit

    def log_likelihood_function(self, instance):
        if instance.normalization > self.limit:
            try:
                raise ValueError("this setting is not supported")
            except ValueError as e:
                raise af.exc.FitException from e
        return -((instance.centre - 0.5) ** 2) - instance.sigma


def _model():
    return af.Model(
        af.ex.Gaussian,
        centre=af.UniformPrior(0.0, 1.0),
        normalization=af.UniformPrior(0.0, 1.0),
        sigma=af.UniformPrior(0.0, 1.0),
    )


GOOD = [0.5, 0.1, 0.5]
BAD = [0.5, 0.9, 0.5]


def _fitness(limit=0.5):
    return Fitness(
        model=_model(), analysis=Analysis(limit), resample_figure_of_merit=RESAMPLE
    )


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.setattr(fitness_module, "FAILED_FITS_BEFORE_RAISE", 20)
    monkeypatch.setattr(fitness_module, "_failed_fit_warning_emitted", False)


def test__no_fit_succeeds__original_error_is_raised():
    fitness = _fitness()

    for _ in range(19):
        assert fitness(BAD) == RESAMPLE

    with pytest.raises(ValueError, match="this setting is not supported"):
        fitness(BAD)

    # The fits of another search are counted on their own.
    assert _fitness()(BAD) == RESAMPLE


def test__one_fit_succeeded__always_resampled():
    fitness = _fitness()

    fitness(BAD)
    fitness(GOOD)

    assert all(fitness(BAD) == RESAMPLE for _ in range(50))

    # Also when the search is resumed in another process, which has no record of it.
    state = pickle.dumps(fitness)
    fitness_module._fit_records.clear()
    fitness = pickle.loads(state)

    assert all(fitness(BAD) == RESAMPLE for _ in range(50))


def test__counted_across_copies_which_are_unpickled_for_every_fit():
    state = pickle.dumps(_fitness())

    for _ in range(19):
        assert pickle.loads(state)(BAD) == RESAMPLE

    with pytest.raises(ValueError):
        pickle.loads(state)(BAD)


def test__worker_pool__original_error_is_raised():
    with get_context("fork").Pool(2) as pool:
        with pytest.raises(ValueError, match="this setting is not supported"):
            pool.map(_fitness(), [BAD] * 60)


def test__broken_assertions_are_not_counted():
    model = _model()
    model.add_assertion(model.centre > model.sigma)
    fitness = Fitness(
        model=model, analysis=Analysis(0.5), resample_figure_of_merit=RESAMPLE
    )

    assert all(fitness([0.1, 0.1, 0.5]) == RESAMPLE for _ in range(50))


def test__first_error_is_logged_once(caplog):
    with caplog.at_level(logging.WARNING, logger=fitness_module.logger.name):
        for fitness in (_fitness(), _fitness()):
            fitness(BAD)
            fitness(BAD)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert "ValueError: this setting is not supported" in messages[0]


def test__search__stops_or_finishes(output_directory):
    def fit(name, limit):
        return af.DynestyStatic(
            name=name, nlive=30, maxcall=300, number_of_cores=1
        ).fit(model=_model(), analysis=Analysis(limit))

    with pytest.raises(ValueError, match="this setting is not supported"):
        fit("failed_fits_all", limit=-1.0)

    result = fit("failed_fits_some", limit=0.5)

    assert np.isfinite(result.log_likelihood)
    assert result.instance.normalization <= 0.5
