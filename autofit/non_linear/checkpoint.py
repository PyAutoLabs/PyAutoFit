"""
Where a non-linear search keeps its internal state on disk, and for how long.

A search has two kinds of internal state (decision D5 of the search-extensibility
epic, ``docs/design/checkpointing.md``):

- ``result_internal``, the **archive**: the backend's final state, written when a
  fit completes and read back by ``Result.search_internal`` and by
  ``samples_via_internal_from`` on a completed output folder (the emcee HDF file,
  the NUTS and SMC dicts, the dill of every other search);
- ``resume_state``: the file an *interrupted* run resumes from (dynesty's
  ``savestate.save``, nautilus's ``checkpoint.hdf5``, NSS's ``nss_checkpoint.pkl``,
  MultiStart's dill). Only searches that genuinely resume have one.

Each search chooses its strategies with two class attributes,
``NonLinearSearch.checkpointer`` (the archive, ``DillCheckpointer()`` by default) and
``NonLinearSearch.resume_state`` (``None`` by default). Three strategies cover every
search:

- ``DillCheckpointer``: ``search_internal.dill`` (the default);
- ``PickleCheckpointer``: ``search_internal.pickle``, plain ``pickle`` of NumPy data
  (BlackJAX NUTS and SMC);
- ``NativeFileCheckpointer(filename, loader)``: a file the backend writes itself and
  only autofit reads (emcee's HDF backend, dynesty's savestate, nautilus's hdf5
  checkpoint, NSS's pickle).

Every strategy offers ``save``, ``load``, ``exists`` and ``finalize`` and declares
``retain_after_completion``: whether its file survives the end of a fit when the
``output.search_internal`` config is off. Strategies are stateless: they take the
search's ``paths`` on every call, so one class-level instance serves every copy of a
search (``copy_with_paths``) and is never serialised with it.

A resume state is probed before a search resumes from it (``resume_state_usable``,
called by ``FitContext`` for every search with a ``resume_state``, and by Zeus and BFGS
for the archive they continue from): a damaged file (a truncated HDF5, a poisoned dill)
has its whole ``search_internal/`` folder moved aside to
``search_internal.failed_<utc>/`` and the search starts fresh, instead of failing on the
same file at every rerun. Only an error that shows damage does this
(``pickle_shows_damage``, ``hdf5_shows_damage``). For any other the file may be sound, so
it is left where it is and the error is raised.

Only ``DirectoryPaths`` stores what autofit writes. ``NullPaths`` (no output) and
``DatabasePaths`` (results live in the database) make ``save`` a no-op and ``load``
return ``None``, as their ``save_search_internal`` / ``load_search_internal`` always
have. A file which the backend writes itself is in the output folder of a
``DatabasePaths`` fit too, so that the fit can resume.
"""
import datetime as dt
import logging
import os
import pickle
import re
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

DILL_FILENAME = "search_internal.dill"
PICKLE_FILENAME = "search_internal.pickle"
EMCEE_FILENAME = "search_internal.hdf"

# A file is only called damaged if it cannot be read twice, this many seconds apart, and did
# not change in between: a file that another process is writing can look damaged.
PROBE_INTERVAL = 1.0

# Created in a damaged folder by the one job that may move it aside.
CLAIM_FILENAME = ".moving_aside"

# How many times a file that keeps changing is probed before the search gives up.
PROBE_ATTEMPTS = 5


def _directory(paths, stored_if: str = "stores_search_internal") -> Optional[Path]:
    """
    The ``search_internal`` folder of ``paths``, or ``None`` when ``paths`` does not store
    this kind of internal state there (``Checkpointer.stored_if``).
    """
    if paths is None or not getattr(paths, stored_if, True):
        return None
    try:
        directory = getattr(paths, "search_internal_path", None)
    except TypeError:
        return None
    except FileExistsError:
        # The folder was moved aside by another job while it was being looked for.
        directory = paths.search_internal_path
    if directory is None:
        return None
    return Path(directory)


def _atomic_dump(path: Path, obj, dump: Callable):
    from autofit.tools.util import open_atomic

    with open_atomic(path, "wb") as f:
        dump(obj, f)


def load_emcee_backend(path: Path):
    """
    Open an emcee ``HDFBackend`` file (the emcee archive and resume state).
    """
    from autofit.non_linear.search.mcmc.emcee.backend import ResumableHDFBackend

    return ResumableHDFBackend(filename=str(path))


def _load_dill(path: Path):
    import dill

    with open(path, "rb") as f:
        return dill.load(f)


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_legacy_search_internal(directory) -> Any:
    """
    Load whatever internal state a ``search_internal`` folder holds, detecting its
    format from the files present.

    This is the format-aware detection ``DirectoryPaths.load_search_internal`` used
    to do inline (it probed for emcee's ``search_internal.hdf`` first), kept for
    callers that do not know which search wrote the folder and as the fallback for
    a folder written before its search chose a strategy. In order:

    - ``search_internal.hdf``, opened as an emcee ``HDFBackend`` (when emcee is
      installed);
    - ``search_internal.pickle`` (BlackJAX NUTS / SMC);
    - ``search_internal.dill`` (every other search).

    Raises
    ------
    FileNotFoundError
        If the folder holds none of them.
    """
    directory = Path(directory)

    hdf = directory / EMCEE_FILENAME
    if hdf.is_file():
        try:
            return load_emcee_backend(hdf)
        except ImportError:
            pass

    pickled = directory / PICKLE_FILENAME
    if pickled.is_file():
        return _load_pickle(pickled)

    return _load_dill(directory / DILL_FILENAME)


HDF5_PROBE_ERRORS = (OSError, ValueError, RuntimeError, KeyError)
"""
What ``h5py`` raises on a truncated or otherwise unreadable file.
"""


def probe_hdf5(path: Path):
    """
    Open the HDF5 file at ``path`` read-only and visit every object in it, raising
    (one of ``HDF5_PROBE_ERRORS``) if it is truncated or corrupt. Used for files only
    their backend can load (nautilus's ``checkpoint.hdf5``), where a cheap structural
    check stands in for loading.
    """
    import h5py

    with h5py.File(path, "r") as f:
        f.visit(lambda name: f[name])


def probe_emcee_backend(path: Path):
    """
    Raise if emcee cannot continue the chain in the ``HDFBackend`` file at ``path``.
    Opening the backend reads nothing, so the file is checked as HDF5 and then its last
    sample is read. A file without samples yet is sound: the search starts afresh in it.
    """
    probe_hdf5(path)

    backend = load_emcee_backend(path)
    if backend.initialized and backend.iteration > 0:
        backend.get_last_sample()


def pickle_shows_damage(error: Exception) -> bool:
    """
    Whether an error raised by unpickling a file (``pickle`` or ``dill``) says that its
    contents are damaged, as those of a file cut short are.

    Any other error may have a cause outside the file, which may be sound: the operating
    system could not read it, a package is not installed, a pickled class has moved or
    raises as it is restored, there is not enough memory, or JAX has no device to put an
    array on.
    """
    return isinstance(error, (EOFError, pickle.UnpicklingError))


def hdf5_shows_damage(error: Exception) -> bool:
    """
    Whether an error raised by reading a file with ``h5py`` says that its contents are
    damaged.

    An error of the operating system (e.g. a lock held by another process, or a network
    filesystem that did not answer) says nothing about them. ``h5py`` sets the ``errno`` of
    one that is met while the file is opened, but raises a later one as a ``RuntimeError``
    or ``KeyError`` which only names it in its text.
    """
    return (
        isinstance(error, HDF5_PROBE_ERRORS)
        and getattr(error, "errno", None) is None
        and re.search(r"errno = [1-9]", str(error)) is None
    )


def _note_left_alone(error: Exception, path: Path):
    error.add_note(
        f"The search was about to resume from {path}. This error does not show that the "
        f"file is damaged, so it was left where it is: rerun once the cause is fixed to "
        f"resume, or move {path.parent} elsewhere to start the fit from scratch."
    )


@contextmanager
def leaving_alone(path: Optional[Path]):
    """
    Restore a search from the file at ``path``, adding a note to any exception which says
    that the file was left where it is. ``path`` is ``None`` when nothing is stored.
    """
    try:
        yield
    except Exception as e:
        if path is not None:
            _note_left_alone(e, path)
        raise


def _claim(directory: Path) -> bool:
    """
    Claim the folder ``directory`` for this job to move aside. ``False`` if another job has
    claimed it, or has moved it already.

    The claim is a file in the folder which only one job can create. It moves with the
    folder, so a folder that replaces it is unclaimed.
    """
    try:
        os.close(os.open(directory / CLAIM_FILENAME, os.O_CREAT | os.O_EXCL))
    except (FileExistsError, FileNotFoundError):
        return False
    except OSError:
        # e.g. a full disk, on which the folder can still be moved.
        pass
    return True


def _release(directory: Path):
    try:
        os.remove(directory / CLAIM_FILENAME)
    except OSError:
        pass


def quarantine_search_internal(
    paths,
    reason=None,
    confirm: Optional[Callable[[], bool]] = None,
    stored_if: str = "stores_search_internal",
) -> Optional[Path]:
    """
    Move the ``search_internal/`` folder of ``paths`` aside to
    ``search_internal.failed_<utc>/`` (next to it, under ``files/``), so the search
    starts fresh while the state it could not resume from is kept for inspection.

    Returns the folder it was moved to, or ``None`` when there was nothing to move,
    e.g. because another job rerunning the same fit has just moved it. Logs one warning
    naming ``reason``.

    If ``confirm`` is given, the folder is first claimed, so that no other job can move or
    replace it, and is only moved if ``confirm()`` is then still true.

    ``stored_if`` is that of the damaged file's strategy (``Checkpointer.stored_if``).
    """
    directory = _directory(paths, stored_if=stored_if)
    if directory is None or not directory.exists():
        return None

    if confirm is not None:
        if not _claim(directory):
            return None
        if not confirm():
            _release(directory)
            return None

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    failed = directory.with_name(f"{directory.name}.failed_{stamp}")
    suffix = 1
    while True:
        if not failed.exists():
            try:
                os.replace(directory, failed)
                break
            except FileNotFoundError:
                return None
            except OSError:
                # Another job took this name since it was looked for.
                if not failed.exists():
                    raise
        failed = directory.with_name(f"{directory.name}.failed_{stamp}_{suffix}")
        suffix += 1

    _release(failed)

    logger.warning(
        f"The search's resume state in {directory} could not be used ({reason!r}). "
        f"It has been moved to {failed} and the search is starting fresh."
    )

    return failed


def resume_state_usable(
    paths,
    resume_state: "Checkpointer",
    check: Optional[Callable[[], Optional[Exception]]] = None,
) -> bool:
    """
    Whether the search can resume from ``resume_state``: the file exists and passes
    ``resume_state.probe``. A file that fails the probe has its ``search_internal/``
    folder quarantined (``quarantine_search_internal``) and ``False`` is returned, so
    the caller starts fresh. An error which does not show that the file is damaged is
    raised, and nothing is moved.

    Another job may be using the same output. So the file must fail twice,
    ``PROBE_INTERVAL`` seconds apart, without having changed since the first time: that
    tells damage from a file which is being written, and this file from the new one of a
    job that has already moved the damaged one aside.

    ``check`` is called when the file passes the probe, and returns an error if it is not to
    be resumed from for another reason, e.g. because it is of other data.
    """
    if resume_state is None:
        return False

    failed = None
    for _ in range(PROBE_ATTEMPTS):
        version = resume_state.version(paths)
        if version is None:
            return False

        error = resume_state.probe(paths)
        if error is None and check is not None and resume_state.exists(paths):
            error = check()
        if error is None:
            return resume_state.exists(paths)

        if version == failed and quarantine_search_internal(
            paths,
            reason=error,
            confirm=lambda: resume_state.version(paths) == version,
            stored_if=resume_state.stored_if,
        ):
            return False

        failed = version
        time.sleep(PROBE_INTERVAL)

    path = resume_state.path(paths)
    claim = path.with_name(CLAIM_FILENAME)
    if claim.exists():
        error.add_note(
            f"{path} is damaged, and another job has claimed its folder to move it aside but "
            f"has not done so. That job was probably killed. If no other fit is using this "
            f"output, delete {claim} and rerun: the damaged file is then moved aside and the "
            f"fit starts from scratch."
        )
    else:
        error.add_note(
            f"{path} could not be read, but another process is probably writing to it or "
            f"moving it aside, so it was left where it is. If no other fit is using this "
            f"output, move its folder elsewhere to start the fit from scratch."
        )
    raise error


class Checkpointer:
    """
    A strategy for one internal-state file of a search (see the module docstring).

    Parameters
    ----------
    filename
        The file's name inside the search's ``search_internal`` folder.
    retain_after_completion
        Whether the file is kept when a fit completes even though the
        ``output.search_internal`` config is off. For an archive this replaces the
        old practice of a search forcing that config on in its ``__init__``; for a
        resume state it says the file is also the archive.
    """

    kind = "abstract"

    # The attribute of ``paths`` which says whether the file is stored under them.
    stored_if = "stores_search_internal"

    # Whether an error raised by the probe says that the file is damaged.
    shows_damage = staticmethod(pickle_shows_damage)

    def __init__(self, filename: str, retain_after_completion: bool = False):
        self.filename = filename
        self.retain_after_completion = retain_after_completion

    def path(self, paths) -> Optional[Path]:
        """
        The file's full path, or ``None`` when ``paths`` stores no internal state.
        """
        directory = _directory(paths, stored_if=self.stored_if)
        if directory is None:
            return None
        return directory / self.filename

    def version(self, paths) -> Optional[tuple]:
        """
        What changes when the file is written or replaced, or ``None`` when there is no
        file. An error of the operating system is raised, never taken for an absent file.
        """
        path = self.path(paths)
        if path is None:
            return None
        try:
            status = os.stat(path)
        except (FileNotFoundError, NotADirectoryError):
            return None
        if not stat.S_ISREG(status.st_mode):
            return None
        return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns

    def exists(self, paths) -> bool:
        return self.version(paths) is not None

    def save(self, paths, obj):
        """
        Write ``obj`` atomically (a sibling temporary file renamed into place), so an
        interrupted write leaves the previous file whole. A no-op when ``paths``
        stores nothing.
        """
        raise NotImplementedError

    def _load(self, path: Path):
        raise NotImplementedError

    def load(self, paths):
        """
        Read the file back.

        Returns ``None`` when ``paths`` stores nothing. When this strategy's own file
        is absent the folder is probed by ``load_legacy_search_internal``, so an
        output written before the search chose this strategy still loads.

        Raises
        ------
        FileNotFoundError
            If the folder holds no internal state at all.
        """
        path = self.path(paths)
        if path is None:
            return None
        if path.is_file():
            return self._load(path)
        return load_legacy_search_internal(path.parent)

    def probe(self, paths) -> Optional[Exception]:
        """
        Check that this strategy's file can be read back.

        Returns ``None`` when the file is absent or loads, and the exception when it
        is damaged. The default probe is a full ``load``. Used by
        ``resume_state_usable`` before a search resumes.

        An error which does not show damage (``shows_damage``) is raised, so that a
        sound file is not set aside, with a note saying that the file was left alone.
        """
        path = self.path(paths)
        if not self.exists(paths):
            return None
        try:
            self._probe(path)
        except Exception as e:
            if self.shows_damage(e):
                return e
            if isinstance(e, FileNotFoundError) and not self.exists(paths):
                # Another job moved it aside since it was looked for.
                return None
            _note_left_alone(e, path)
            raise
        return None

    def _probe(self, path: Path):
        self._load(path)

    def finalize(self, paths, obj=None):
        """
        Write the final state when a fit completes. For an archive strategy that is
        ``save(obj)``; a strategy whose file the backend writes itself has nothing
        to add.
        """
        if obj is not None:
            self.save(paths, obj)

    def discard(self, paths):
        """
        Delete the file (a resume state, once the fit it would resume has completed).
        """
        path = self.path(paths)
        if path is None:
            return
        try:
            os.remove(path)
        except FileNotFoundError:
            pass

    def __repr__(self):
        return (
            f"{type(self).__name__}({self.filename!r}, "
            f"retain_after_completion={self.retain_after_completion})"
        )

    def __eq__(self, other):
        return (
            type(self) is type(other)
            and self.filename == other.filename
            and self.retain_after_completion == other.retain_after_completion
        )

    def __hash__(self):
        return hash((type(self), self.filename, self.retain_after_completion))


class DillCheckpointer(Checkpointer):
    """
    ``search_internal.dill``: the backend object serialised with ``dill`` (the
    default for every search).

    Parameters
    ----------
    strip_attributes
        Attributes set to ``None`` for the duration of the dump and restored
        afterwards, for members that cannot be serialised (nautilus's
        multiprocessing pools ``pool_l`` / ``pool_s``).
    """

    kind = "dill"

    def __init__(
        self,
        filename: str = DILL_FILENAME,
        retain_after_completion: bool = False,
        strip_attributes=(),
    ):
        super().__init__(
            filename=filename, retain_after_completion=retain_after_completion
        )
        self.strip_attributes = tuple(strip_attributes)

    def save(self, paths, obj):
        path = self.path(paths)
        if path is None:
            return

        import dill

        stripped = {}
        for name in self.strip_attributes:
            if hasattr(obj, name):
                stripped[name] = getattr(obj, name)
                setattr(obj, name, None)
        try:
            _atomic_dump(path, obj, dill.dump)
        finally:
            for name, value in stripped.items():
                setattr(obj, name, value)

    def _load(self, path: Path):
        return _load_dill(path)


class PickleCheckpointer(Checkpointer):
    """
    ``search_internal.pickle``: plain ``pickle`` of already-NumPy data (BlackJAX NUTS
    and SMC, whose dicts ``dill`` does not need and which then load without it).
    """

    kind = "pickle"

    def __init__(
        self, filename: str = PICKLE_FILENAME, retain_after_completion: bool = True
    ):
        super().__init__(
            filename=filename, retain_after_completion=retain_after_completion
        )

    def save(self, paths, obj):
        path = self.path(paths)
        if path is None:
            return
        _atomic_dump(path, obj, pickle.dump)

    def _load(self, path: Path):
        return _load_pickle(path)


class NativeFileCheckpointer(Checkpointer):
    """
    A file in the backend's own format, which the backend writes itself (emcee's HDF
    backend, dynesty's ``savestate.save``, nautilus's ``checkpoint.hdf5``, NSS's
    ``nss_checkpoint.pkl``): autofit only locates, loads and (for a resume state)
    deletes it.

    Parameters
    ----------
    filename
        The file's name inside ``search_internal``.
    loader
        ``loader(path)`` opens the file (for example ``load_emcee_backend``).
    retain_after_completion
        See ``Checkpointer``.
    probe
        ``probe(path)`` raises if the file cannot be resumed from; defaults to
        ``loader``. Given when the file can only be loaded by the backend mid-run
        (nautilus: ``probe_hdf5``), or when loading does more than read it (NSS).
    shows_damage
        Whether an error the probe raises says that the file is damaged; defaults to
        ``pickle_shows_damage``. Given as ``hdf5_shows_damage`` for an HDF5 file.
    stored_if
        See ``Checkpointer.stored_if``. Given when autofit writes the file (NSS).
    """

    kind = "native"

    def __init__(
        self,
        filename: str,
        loader: Callable[[Path], Any],
        retain_after_completion: bool = False,
        probe: Optional[Callable[[Path], Any]] = None,
        shows_damage: Callable[[Exception], bool] = pickle_shows_damage,
        stored_if: str = "supports_checkpointing",
    ):
        super().__init__(
            filename=filename, retain_after_completion=retain_after_completion
        )
        self.loader = loader
        self.prober = probe
        self.shows_damage = shows_damage
        # The backend writes its file wherever it can checkpoint, e.g. with a database.
        self.stored_if = stored_if

    def _probe(self, path: Path):
        if self.prober is not None:
            self.prober(path)
        else:
            self.loader(path)

    def save(self, paths, obj):
        """
        A no-op: the backend writes this file itself, during the run.
        """

    def finalize(self, paths, obj=None):
        """
        A no-op: the backend has already written the final state.
        """

    def load(self, paths):
        """
        Open the file with ``loader``. A native file is the backend's own format, so
        there is no format probing; ``FileNotFoundError`` if it is absent, except
        that an absent archive falls back to the legacy probe like every strategy.
        """
        path = self.path(paths)
        if path is None:
            return None
        if path.is_file():
            return self.loader(path)
        if self.retain_after_completion:
            return load_legacy_search_internal(path.parent)
        raise FileNotFoundError(f"No {self.filename} exists at {path.parent}")

    def __eq__(self, other):
        return super().__eq__(other) and self.loader is other.loader

    def __hash__(self):
        return super().__hash__()


def checkpointer_kind(checkpointer: Optional[Checkpointer]) -> Optional[str]:
    """
    The manifest spelling of a strategy: ``"dill"``, ``"pickle"``,
    ``"native:<filename>"``, or ``None``.
    """
    if checkpointer is None:
        return None
    if checkpointer.kind == "native":
        return f"native:{checkpointer.filename}"
    return checkpointer.kind
