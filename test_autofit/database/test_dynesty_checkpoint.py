"""
Dynesty's checkpoint holds the paths of the fit which made it, without their database session.
"""

from pathlib import Path

import numpy as np
import pytest

import autofit as af
from autofit.non_linear.fitness import Fitness
from autofit.non_linear.paths.database import DatabasePaths
from autofit.non_linear.paths.directory import DirectoryPaths

SEARCHES = [
    (af.DynestyStatic, dict(nlive=30)),
    (af.DynestyDynamic, dict(nlive_init=30, nlive_batch=30, n_effective=300)),
]


class Analysis(af.ex.Analysis):
    stops_after = None

    def __init__(self):
        x = np.arange(50.0)
        super().__init__(
            data=10.0 * np.exp(-0.5 * ((x - 25.0) / 5.0) ** 2),
            noise_map=np.ones(50),
            use_jax=False,
        )

    def log_likelihood_function(self, instance, xp=np):
        if Analysis.stops_after is not None and Path(Analysis.stops_after()).exists():
            raise KeyboardInterrupt
        return super().log_likelihood_function(instance)


def _fit(cls, settings, session=None, is_stopped=False):
    search = cls(
        name="checkpoint",
        session=session,
        number_of_cores=1,
        iterations_per_full_update=200,
        **settings,
    )
    if is_stopped:
        # As soon as there is a checkpoint.
        Analysis.stops_after = lambda: search.checkpoint_file
    model = af.Model(
        af.ex.Gaussian,
        centre=af.UniformPrior(0.0, 50.0),
        normalization=af.UniformPrior(0.0, 50.0),
        sigma=af.UniformPrior(1.0, 20.0),
    )
    try:
        return search, search.fit(model=model, analysis=Analysis())
    except KeyboardInterrupt:
        return search, None
    finally:
        Analysis.stops_after = None


@pytest.mark.parametrize("cls, settings", SEARCHES)
def test_a_database_fit_with_several_updates_finishes(session, cls, settings):
    _, result = _fit(cls, settings, session=session)

    assert result.log_likelihood > -200.0


@pytest.mark.parametrize("cls, settings", SEARCHES)
@pytest.mark.parametrize("first_uses_database", [True, False])
@pytest.mark.parametrize("second_uses_database", [True, False])
def test_a_fit_which_follows_a_stopped_one_finishes(
    session, cls, settings, first_uses_database, second_uses_database, monkeypatch
):
    """
    It resumes from the checkpoint.
    """
    # Drawing takes much of the time, and the test above does it. Dynesty's checkpoint holds the
    # method by its name.
    def plot_results(self, samples):
        pass

    monkeypatch.setattr(cls, "plot_results", plot_results)

    search, result = _fit(
        cls,
        settings,
        session=session if first_uses_database else None,
        is_stopped=True,
    )
    assert result is None
    assert Path(search.checkpoint_file).exists()

    # The restored fitness must write where this fit does, not where the first one did.
    paths = []
    call = Fitness.__call__

    def recording_call(self, *args, **kwargs):
        paths.append(self.paths)
        return call(self, *args, **kwargs)

    monkeypatch.setattr(Fitness, "__call__", recording_call)

    search, result = _fit(
        cls, settings, session=session if second_uses_database else None
    )

    assert result.log_likelihood > -200.0
    assert paths
    assert {type(p) for p in paths} == {
        DatabasePaths if second_uses_database else DirectoryPaths
    }
    assert all(p is search.paths for p in paths)
