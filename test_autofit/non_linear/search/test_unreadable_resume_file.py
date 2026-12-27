"""
A rerun of an interrupted fit continues from the state the fit left on disk. If that file is
damaged, it is moved aside and the fit starts fresh, instead of failing on it at every rerun. If it
could not be read for another reason, it may be sound, so it is left alone and the error is raised.
"""
import errno
import importlib.util
import os
import pickle

import numpy as np
import pytest

import autofit as af
from autonerves import conf
from autofit.non_linear import checkpoint
from autofit.non_linear.checkpoint import (
    DillCheckpointer,
    resume_state_usable,
)
from autofit.non_linear.search.fit_context import FitContext
from autofit.non_linear.search.nest.nss import search as nss


def requires(*modules):
    return pytest.mark.skipif(
        any(importlib.util.find_spec(module) is None for module in modules),
        reason=f"requires {' and '.join(modules)} (the [optional] extras)",
    )


CHAIN = dict(nwalkers=8, nsteps=20, iterations_per_full_update=10)
NO_CONVERGENCE = af.AutoCorrelationsSettings(check_for_convergence=False)

SEARCHES = [
    pytest.param(
        af.Emcee, dict(CHAIN, auto_correlation_settings=NO_CONVERGENCE), id="Emcee"
    ),
    pytest.param(
        af.Zeus,
        dict(CHAIN, auto_correlation_settings=NO_CONVERGENCE),
        id="Zeus",
        marks=requires("zeus"),
    ),
    pytest.param(
        af.BFGS, dict(maxiter=6, iterations_per_full_update=2), id="BFGS"
    ),
    pytest.param(
        af.LBFGS, dict(maxiter=6, iterations_per_full_update=2), id="LBFGS"
    ),
    pytest.param(
        af.MultiStartAdam,
        dict(n_starts=2, n_steps=4, iterations_per_full_update=2),
        id="MultiStartAdam",
        marks=requires("jax", "optax"),
    ),
]


class Interrupted(Exception):
    pass


class QuadraticAnalysis(af.Analysis):
    def log_likelihood_function(self, instance, xp=np):
        return -0.5 * ((instance.x - 2.0) ** 2 + 10.0 * (instance.y + 1.0) ** 2)


def _fit(search_cls, settings):
    model = af.Collection(
        x=af.GaussianPrior(mean=0.0, sigma=10.0),
        y=af.GaussianPrior(mean=0.0, sigma=10.0),
    )
    np.random.seed(1)
    search = search_cls(name="unreadable", seed=1, **settings)
    use_jax = search_cls is af.MultiStartAdam
    return search, lambda: search.fit(
        model=model, analysis=QuadraticAnalysis(use_jax=use_jax)
    )


@pytest.fixture(autouse=True)
def output_to_tmp_path(monkeypatch, tmp_path):
    monkeypatch.setattr(conf.instance, "output_path", str(tmp_path))


@pytest.fixture(name="interrupted")
def make_interrupted(monkeypatch):
    """
    Interrupt a fit at its first update, returning the state file it left. The next fit of the
    same settings is a rerun of it.
    """
    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)

    def interrupt(search_cls, settings):
        # Drawing the plots would take most of the run time, and none is looked at here.
        monkeypatch.setattr(search_cls, "plot_results", lambda self, samples: None)

        def perform_update(*args, **kwargs):
            raise Interrupted()

        search, fit = _fit(search_cls, settings)
        with monkeypatch.context() as patch:
            patch.setattr(search_cls, "perform_update", perform_update)
            with pytest.raises(Interrupted):
                fit()

        path = search.checkpointer.path(search.paths)
        assert path.is_file()
        return path

    return interrupt


@pytest.fixture(name="fresh_starts")
def make_fresh_starts(monkeypatch):
    """
    Records each time a search draws the points of a new run.
    """
    starts = []

    def record(cls, name):
        function = getattr(cls, name)

        def recorded(*args, **kwargs):
            starts.append(name)
            return function(*args, **kwargs)

        monkeypatch.setattr(cls, name, recorded)

    record(FitContext, "start_points")
    record(af.MultiStartAdam, "_fresh_state")
    return starts


@pytest.fixture(name="warnings")
def make_warnings(monkeypatch):
    # Not `caplog`: Zeus removes the root logger's handlers.
    messages = []
    monkeypatch.setattr(checkpoint.logger, "warning", messages.append)
    return messages


@pytest.mark.parametrize("search_cls, settings", SEARCHES)
def test_a_damaged_file_is_moved_aside_and_the_fit_finishes(
    search_cls, settings, interrupted, fresh_starts, warnings, monkeypatch
):
    path = interrupted(search_cls, settings)
    truncated = path.read_bytes()[: path.stat().st_size // 2]
    path.write_bytes(truncated)

    moved = []

    def output(self, *args, **kwargs):
        moved[:] = [
            file.read_bytes()
            for file in path.parent.parent.glob(f"search_internal.failed_*/{path.name}")
        ]
        return perform_update(self, *args, **kwargs)

    perform_update = search_cls.perform_update
    monkeypatch.setattr(search_cls, "perform_update", output)

    fresh_starts.clear()
    _, fit = _fit(search_cls, settings)
    result = fit()

    assert moved == [truncated]
    assert np.isfinite(result.samples.max_log_likelihood_sample.log_likelihood)
    assert len(fresh_starts) == 1
    assert len(warnings) == 1
    assert "could not be used" in warnings[0]


@pytest.mark.parametrize("search_cls, settings", SEARCHES)
def test_a_readable_file_still_resumes(
    search_cls, settings, interrupted, fresh_starts, warnings
):
    interrupted(search_cls, settings)

    fresh_starts.clear()
    _, fit = _fit(search_cls, settings)
    fit()

    assert fresh_starts == []
    assert warnings == []


@requires("jax")
def test_nss_starts_fresh_from_a_damaged_checkpoint(monkeypatch):
    """
    NSS resumes from `ctx.resume`, which is `None` when its checkpoint cannot be read. Nothing is
    sampled, so blackjax is not needed.
    """
    monkeypatch.setattr(nss, "_HAS_NSS", True)
    search = af.NSS(name="unreadable")
    search.paths.model = af.Model(af.ex.Gaussian)
    path = search.resume_state.path(search.paths)
    path.write_bytes(b"\x80\x04truncated")

    ctx = FitContext(
        search=search,
        model=search.paths.model,
        analysis=None,
        fitness=None,
        pool=None,
        test_mode_level=0,
    )

    assert ctx.resume is None
    assert not path.exists()
    (moved,) = path.parent.parent.glob(f"search_internal.failed_*/{path.name}")
    assert moved.read_bytes() == b"\x80\x04truncated"


class _Failing(DillCheckpointer):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def _load(self, path):
        raise self.error


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.EACCES, os.strerror(errno.EACCES)),
        # An HDF5 file locked by another process, which may be writing to it.
        OSError(errno.EAGAIN, os.strerror(errno.EAGAIN)),
        # A network filesystem that did not answer.
        OSError(errno.ESTALE, os.strerror(errno.ESTALE)),
        OSError(errno.EIO, os.strerror(errno.EIO)),
        ModuleNotFoundError("No module named 'my_analysis'"),
        AttributeError("Can't get attribute 'MyAnalysis'"),
    ],
    ids=repr,
)
def test_an_error_which_does_not_show_damage_moves_nothing(error, tmp_path, warnings):
    paths = af.DirectoryPaths(name="unavailable", path_prefix=str(tmp_path))
    checkpointer = _Failing(error)
    path = checkpointer.path(paths)
    path.write_bytes(b"state")

    with pytest.raises(type(error)) as raised:
        resume_state_usable(paths, checkpointer)

    assert raised.value is error
    assert str(path) in error.__notes__[0]
    assert path.read_bytes() == b"state"
    assert warnings == []


@pytest.mark.parametrize(
    "error",
    [OSError("truncated file"), pickle.UnpicklingError(), EOFError(), MemoryError()],
    ids=repr,
)
def test_an_error_which_shows_damage_moves_the_file(error, tmp_path, warnings):
    """
    A damaged pickle can ask for any amount of memory, so a `MemoryError` counts as damage.
    """
    paths = af.DirectoryPaths(name="damaged", path_prefix=str(tmp_path))
    checkpointer = _Failing(error)
    path = checkpointer.path(paths)
    path.write_bytes(b"state")

    assert resume_state_usable(paths, checkpointer) is False

    (moved,) = path.parent.parent.glob(f"search_internal.failed_*/{path.name}")
    assert moved.read_bytes() == b"state"
    assert len(warnings) == 1
