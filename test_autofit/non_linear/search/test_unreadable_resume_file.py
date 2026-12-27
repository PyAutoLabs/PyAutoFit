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
    quarantine_search_internal,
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


@pytest.fixture(autouse=True)
def no_wait_between_probes(monkeypatch):
    monkeypatch.setattr(checkpoint, "PROBE_INTERVAL", 0.0, raising=False)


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


@requires("jax")
def test_nss_keeps_its_checkpoint_when_jax_cannot_hold_it(monkeypatch):
    """
    e.g. a device that is out of memory, or absent on this node. The checkpoint is sound.
    """
    import jax.numpy as jnp

    monkeypatch.setattr(nss, "_HAS_NSS", True)
    search = af.NSS(name="no_device")
    search.paths.model = af.Model(af.ex.Gaussian)
    path = search.resume_state.path(search.paths)
    nss._save_checkpoint(path, {"x": np.zeros(3)}, [], np.array([0, 1]), 7)
    content = path.read_bytes()

    def asarray(*_, **__):
        raise ValueError("RESOURCE_EXHAUSTED: Out of memory")

    monkeypatch.setattr(jnp, "asarray", asarray)

    assert resume_state_usable(search.paths, search.resume_state) is True
    assert path.read_bytes() == content


def _raising(error):
    def raise_error(*_, **__):
        raise error

    return raise_error


@pytest.mark.parametrize(
    "search_cls, settings, owner, name, error",
    [
        pytest.param(
            *SEARCHES[1].values,
            af.Zeus,
            "samples_from",
            AttributeError("no attribute"),
            marks=requires("zeus"),
            id="Zeus",
        ),
        pytest.param(
            *SEARCHES[4].values,
            af.MultiStartAdam,
            "_restored_state",
            ValueError("RESOURCE_EXHAUSTED: Out of memory"),
            marks=requires("jax", "optax"),
            id="MultiStartAdam",
        ),
    ],
)
def test_a_file_that_is_read_but_not_resumed_from_is_not_overwritten(
    search_cls, settings, owner, name, error, interrupted, fresh_starts, monkeypatch
):
    path = interrupted(search_cls, settings)
    content = path.read_bytes()
    fresh_starts.clear()
    monkeypatch.setattr(owner, name, _raising(error))

    _, fit = _fit(search_cls, settings)
    with pytest.raises(type(error)) as raised:
        fit()

    assert raised.value is error
    assert str(path) in error.__notes__[0]
    assert fresh_starts == []
    assert path.read_bytes() == content


def test_bfgs_does_not_overwrite_an_archive_it_cannot_resume_from(
    interrupted, fresh_starts
):
    path = interrupted(*SEARCHES[2].values)
    content = pickle.dumps(["not", "a", "result"])
    path.write_bytes(content)
    fresh_starts.clear()

    _, fit = _fit(*SEARCHES[2].values)
    with pytest.raises(TypeError):
        fit()

    assert fresh_starts == []
    assert path.read_bytes() == content


@pytest.mark.parametrize("failing_read", range(4))
def test_emcee_does_not_delete_the_chain_when_one_read_fails(
    failing_read, interrupted, monkeypatch
):
    """
    emcee takes a file it cannot open for one that holds no chain, and then deletes the chain. The
    reads which fail here are those after the file was found sound.
    """
    import h5py

    path = interrupted(*SEARCHES[0].values)
    with h5py.File(path, "r") as f:
        chain = f["mcmc"]["chain"][:]

    original, reads = h5py.File, []

    def file(name, mode="r", *args, **kwargs):
        if mode == "r" and str(name) == str(path):
            reads.append(name)
            if len(reads) == failing_read + 1:
                raise OSError(errno.ESTALE, os.strerror(errno.ESTALE))
        return original(name, mode, *args, **kwargs)

    create = FitContext.__init__

    def created(self, *args, **kwargs):
        create(self, *args, **kwargs)
        monkeypatch.setattr(h5py, "File", file)

    monkeypatch.setattr(FitContext, "__init__", created)

    _, fit = _fit(*SEARCHES[0].values)
    with pytest.raises(OSError, match="Stale"):
        fit()

    with original(path, "r") as f:
        np.testing.assert_array_equal(f["mcmc"]["chain"][:], chain)


class _Failing(DillCheckpointer):
    """
    A checkpointer whose reads of the file raise, or do, what `reads` says, in turn, the last one
    being repeated.
    """

    def __init__(self, *reads):
        super().__init__()
        self.reads = list(reads)

    def _load(self, path):
        read = self.reads.pop(0) if len(self.reads) > 1 else self.reads[0]
        if isinstance(read, Exception):
            raise read
        return read(path)


def _state(tmp_path, *reads):
    paths = af.DirectoryPaths(name="state", path_prefix=str(tmp_path))
    checkpointer = _Failing(*reads)
    path = checkpointer.path(paths)
    path.write_bytes(b"state")
    return paths, checkpointer, path


def _moved(path):
    return list(path.parent.parent.glob("search_internal.failed_*"))


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.EACCES, os.strerror(errno.EACCES)),
        # A network filesystem that did not answer.
        OSError(errno.ESTALE, os.strerror(errno.ESTALE)),
        ModuleNotFoundError("No module named 'my_analysis'"),
        AttributeError("Can't get attribute 'MyAnalysis'"),
        MemoryError(),
        # JAX with no device to put an array on, or none with room for it.
        AssertionError("no device"),
        ValueError("RESOURCE_EXHAUSTED: Out of memory"),
        # A `__setstate__` of the user's.
        RuntimeError("raised by __setstate__"),
    ],
    ids=repr,
)
def test_an_error_which_does_not_show_damage_moves_nothing(error, tmp_path, warnings):
    paths, checkpointer, path = _state(tmp_path, error)

    with pytest.raises(type(error)) as raised:
        resume_state_usable(paths, checkpointer)

    assert raised.value is error
    assert str(path) in error.__notes__[0]
    assert path.read_bytes() == b"state"
    assert warnings == []


@pytest.mark.parametrize("error", [pickle.UnpicklingError(), EOFError()], ids=repr)
def test_an_error_which_shows_damage_moves_the_file(error, tmp_path, warnings):
    paths, checkpointer, path = _state(tmp_path, error)

    assert resume_state_usable(paths, checkpointer) is False

    (moved,) = _moved(path)
    assert os.listdir(moved) == [path.name]
    assert (moved / path.name).read_bytes() == b"state"
    assert len(warnings) == 1


@pytest.mark.parametrize("search_cls", [af.Emcee, af.Nautilus])
@pytest.mark.parametrize(
    "error, damaged",
    [
        (OSError("truncated file: eof = 10, stored_eof = 20"), True),
        (RuntimeError("wrong fractal heap header signature"), True),
        (KeyError("bad object header version number"), True),
        # An HDF5 file locked by another process, which may be writing to it.
        (OSError(errno.EAGAIN, "unable to lock file"), False),
        # A failed read once the file is open: `h5py` gives its errno only in the text.
        (RuntimeError("file read failed: filename = 'a', errno = 5, error"), False),
        (KeyError("file read failed: filename = 'a', errno = 116, error"), False),
        (AttributeError("not about the file"), False),
        (MemoryError(), False),
    ],
    ids=repr,
)
def test_which_hdf5_errors_show_damage(search_cls, error, damaged):
    assert search_cls.resume_state.shows_damage(error) is damaged


def test_a_file_which_another_process_is_writing_is_not_damaged(tmp_path, warnings):
    """
    It can look damaged for a moment, and has changed by the next look.
    """

    def writing(path):
        path.write_bytes(path.read_bytes() + b"more")
        raise EOFError()

    paths, checkpointer, path = _state(tmp_path, writing, lambda path: "sound")

    assert resume_state_usable(paths, checkpointer) is True
    assert _moved(path) == []

    # One that never looks sound, and never stops changing, is left alone too.
    checkpointer.reads = [writing]
    with pytest.raises(EOFError) as raised:
        resume_state_usable(paths, checkpointer)

    assert "another process" in raised.value.__notes__[0]
    assert path.is_file()
    assert _moved(path) == []
    assert warnings == []


@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("earlier_reads", [0, 1])
def test_another_job_has_moved_the_damaged_file(
    restarted, earlier_reads, tmp_path, warnings
):
    """
    Two jobs rerun the same damaged fit. One moves the file aside, and may have saved the state of
    its new run, while the other is looking at the file.
    """

    def moved_by_another_job(path):
        os.rename(path.parent, path.parent.with_name("moved_by_the_other_job"))
        if restarted:
            path.parent.mkdir()
            path.write_bytes(b"the new run")
        raise EOFError()

    paths, checkpointer, path = _state(
        tmp_path,
        *[EOFError()] * earlier_reads,
        moved_by_another_job,
        lambda path: "sound",
    )

    assert resume_state_usable(paths, checkpointer) is restarted

    assert _moved(path) == []
    assert path.is_file() is restarted
    assert warnings == []


def test_only_one_job_can_move_a_damaged_folder(tmp_path, warnings, monkeypatch):
    """
    Another job has claimed the folder and moves it before this one looks again.
    """
    paths, checkpointer, path = _state(tmp_path, EOFError())
    (path.parent / checkpoint.CLAIM_FILENAME).touch()
    looks = []

    def sleep(_):
        looks.append(path.is_file())
        if len(looks) == 2:
            os.rename(path.parent, path.parent.with_name("moved_by_the_other_job"))

    monkeypatch.setattr(checkpoint.time, "sleep", sleep)

    assert resume_state_usable(paths, checkpointer) is False
    assert looks == [True, True]
    assert _moved(path) == []
    assert warnings == []


def test_a_folder_that_changed_before_it_was_claimed_is_not_moved(tmp_path):
    paths, _, path = _state(tmp_path, EOFError())

    assert quarantine_search_internal(paths, confirm=lambda: False) is None
    assert os.listdir(path.parent) == [path.name]


def test_a_folder_moved_at_the_last_moment_counts_as_moved(tmp_path, monkeypatch):
    paths, _, path = _state(tmp_path, EOFError())
    replace = os.replace

    def lost_the_race(source, target):
        replace(source, path.parent.with_name("moved_by_the_other_job"))
        replace(source, target)

    monkeypatch.setattr(checkpoint.os, "replace", lost_the_race)

    assert quarantine_search_internal(paths) is None


def test_the_claim_of_a_job_that_was_killed_is_named(tmp_path, warnings):
    """
    A job that is killed between claiming a damaged folder and moving it leaves the claim, which stops
    every later rerun. The error must say which file to delete.
    """
    paths, checkpointer, path = _state(tmp_path, EOFError())
    claim = path.parent / checkpoint.CLAIM_FILENAME
    claim.touch()

    with pytest.raises(EOFError) as raised:
        resume_state_usable(paths, checkpointer)

    note = raised.value.__notes__[0]
    assert f"delete {claim}" in note
    assert "another process" not in note

    assert path.is_file()
    assert _moved(path) == []
    assert warnings == []
