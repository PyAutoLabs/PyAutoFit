import inspect
import json
import logging
import os
import re
import shutil
import stat
import struct
import sys
import zipfile
import zlib
from contextlib import contextmanager, suppress
from functools import wraps
from pathlib import Path
from typing import Optional, Union

import numpy as np

from autonerves import conf

logger = logging.getLogger(__name__)

DAMAGED_ZIP_ERRORS = (
    zipfile.BadZipFile,
    EOFError,
    zlib.error,
    struct.error,
    # Wrong bytes can name a compression method, a version or a flag that ``zipfile``
    # does not support, mark a member as encrypted, or make its name undecodable or empty.
    # Python 3.14 raises ``BadZipFile`` for some of these.
    NotImplementedError,
    RuntimeError,
    ValueError,
)
"""
What reading a damaged zip can raise. As ``ValueError`` is among them, keep parsing and
any other work on what was read out of the ``try``.

An ``OSError`` is not among them: the zip may be missing, or healthy on a filesystem that
failed for a moment. So the ``OSError`` ("Invalid data stream") of a member whose damaged
method says bz2 is raised too, as nothing but its text tells it from the others.
"""


class NumpyEncoder(json.JSONEncoder):
    """
    A ``json`` encoder that can serialise NumPy scalars and arrays.

    ``json`` serialises ``np.float64`` without help, because it subclasses
    Python's ``float``. **``np.float32`` does not subclass anything ``json``
    knows**, so a single ``float32`` anywhere in an otherwise ordinary dict
    raises ``TypeError: Object of type float32 is not JSON serializable``. The
    same is true of ``np.int32``/``np.int64`` (not a Python ``int`` on every
    platform) and ``np.bool_``.

    That asymmetry is why this failed so rarely and so late: a run in float64
    is fine, and a run in float32 is fine right up until the moment it writes
    its results. It surfaces at the *end of a successful fit*, discarding the
    whole computation at the output step.

    Coercion belongs here rather than at each producer. The producers are
    search-specific and new ones keep appearing -- every new diagnostic counter
    or summary field is another chance to reintroduce this -- so the encoder is
    the one place that closes the class rather than one instance of it.
    """

    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            # ``.item()`` returns the nearest Python scalar: float32/float64 ->
            # float, any int width -> int, bool_ -> bool. Precision is not lost
            # on the way out, because a Python float IS a double.
            return o.item()
        return super().default(o)


def split_paths(func):
    """
    Split string paths if they are passed.

    e.g. "lens.mass.centre" -> ["lens", "mass", "centre"]
    """

    @wraps(func)
    def wrapper(self, paths):
        paths = [path.split(".") if isinstance(path, str) else path for path in paths]
        return func(self, paths)

    return wrapper


class IntervalCounter:
    def __init__(self, interval):
        self.count = 0
        self.interval = interval

    def __call__(self):
        if self.interval == -1:
            return False
        self.count += 1
        return self.count % self.interval == 0


STORED_SUFFIXES = frozenset({".png", ".fits", ".hdf", ".hdf5", ".h5"})
"""
Suffixes of files that are already compressed (``.png``) or are large binary
blobs that deflate barely shrinks (``.fits``, HDF5). They are archived
``ZIP_STORED`` so a reader can seek straight into the member instead of
inflating it, and so zipping a result does not spend CPU re-compressing them.
"""


def compress_type_for(file_path) -> int:
    """
    The ``zipfile`` compression a file is archived with: ``ZIP_STORED`` for the
    ``STORED_SUFFIXES``, ``ZIP_DEFLATED`` (text: json, csv, logs) otherwise.
    """
    if Path(file_path).suffix.lower() in STORED_SUFFIXES:
        return zipfile.ZIP_STORED
    return zipfile.ZIP_DEFLATED


LEFTOVER_AGE_S = 24 * 60 * 60
"""
How long the temporary file of a zip must have been untouched to count as left over.
"""


def _remove_leftovers(zip_path: Path):
    """
    Remove the temporary files (``<zip>.<pid>.tmp``) that writers of ``zip_path`` left
    because they were killed. Each is as large as the zip. Called by a writer that has
    just put its own zip in place.

    The pid in the name says nothing, as the writer may run on another machine that
    shares the disk. A live writer writes all the time, so a file that has not changed
    for ``LEFTOVER_AGE_S`` has none. The age is measured against the new zip and not the
    clock of this machine, because the filesystem dates both. A writer suspended for
    longer than that cannot rename its file when it continues: its write fails and the
    zip stays as it is.
    """
    pattern = re.compile(rf"{re.escape(zip_path.name)}\.\d+\.tmp")
    try:
        now = zip_path.stat().st_mtime
        with os.scandir(zip_path.parent) as entries:
            leftovers = [
                entry.path
                for entry in entries
                if pattern.fullmatch(entry.name)
                and now - entry.stat().st_mtime > LEFTOVER_AGE_S
            ]
        for path in leftovers:
            os.unlink(path)
    except OSError as e:
        logger.debug(f"Could not remove the leftovers of {zip_path}: {e}")


def zip_directory(source_directory, output=None):
    """
    Archive ``source_directory`` into ``output`` (default ``<source>.zip``).

    The archive is written to a temporary file beside ``output`` and
    ``os.replace``-d into place only once it is complete, so a zip at ``output``
    is always whole: a process killed mid-write leaves the previous zip (or no
    zip) rather than a truncated one, which every later resume would otherwise
    fail to open. See ``open_atomic`` for why the temporary file lives in the
    same directory.
    """
    output = Path(output or f"{source_directory}.zip")

    tmp = output.with_name(f"{output.name}.{os.getpid()}.tmp")

    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as f:
            for root, dirs, files in os.walk(source_directory):
                for file in files:
                    f.write(
                        Path(root) / file,
                        Path(root[len(str(source_directory)):]) / file,
                        compress_type=compress_type_for(file),
                    )
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    os.replace(tmp, output)
    _remove_leftovers(output)


def write_zip_member(
    zip_path,
    arcname: str,
    data: Optional[bytes] = None,
    file_path=None,
    compress_type: Optional[int] = None,
):
    """
    Add the member ``arcname`` to the zip at ``zip_path``, or replace it if the zip
    already holds one, from ``data`` or from the file at ``file_path``.

    ``zipfile`` can neither overwrite a member in place nor append without risk: a
    process killed during an append leaves a zip whose central directory is gone,
    which no later read can open, and two that append at once can lose every other
    member. So the other members are copied into a new
    archive written next to the original (same directory, so the final
    ``os.replace`` is atomic on one filesystem), and the new archive is only swapped
    in once complete. Every other member keeps its name, compression and content, and
    the zip its group and permissions; a failure part-way leaves the original zip untouched.

    Parameters
    ----------
    compress_type
        How the member is stored; by default the replaced member's compression, or
        for a new member ``compress_type_for(arcname)``.
    """
    if (data is None) == (file_path is None):
        raise ValueError("Pass exactly one of data or file_path.")

    zip_path = Path(zip_path)
    tmp = zip_path.with_name(f"{zip_path.name}.{os.getpid()}.tmp")

    try:
        # One open file throughout, as another process may replace the zip meanwhile.
        with open(zip_path, "rb") as original, zipfile.ZipFile(original) as source:
            replaces = arcname in source.NameToInfo

            if compress_type is None:
                compress_type = (
                    source.getinfo(arcname).compress_type
                    if replaces
                    else compress_type_for(arcname)
                )

            if not replaces:
                # Nothing to leave out, so the members need not be compressed again.
                original.seek(0)
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(original, f, 1024 * 1024)

            with zipfile.ZipFile(tmp, "w" if replaces else "a") as destination:
                for info in source.infolist() if replaces else ():
                    if info.filename == arcname:
                        continue

                    with source.open(info) as member:
                        with destination.open(info, "w") as target:
                            shutil.copyfileobj(member, target)

                if file_path is not None:
                    destination.write(file_path, arcname, compress_type=compress_type)
                else:
                    destination.writestr(arcname, data, compress_type=compress_type)

            # Another member of a project's group may have made the zip. Some shared filesystems do not let the group or
            # the permissions be changed.
            status = os.fstat(original.fileno())
            if hasattr(os, "chown"):
                with suppress(OSError):
                    os.chown(tmp, -1, status.st_gid)
            with suppress(OSError):
                os.chmod(tmp, stat.S_IMODE(status.st_mode))

        os.replace(tmp, zip_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    _remove_leftovers(zip_path)


def open_(filename, *flags):
    directory = Path(filename)
    os.makedirs(directory.parent, exist_ok=True)
    return open(filename, *flags)


@contextmanager
def open_atomic(filename, mode: str = "w+"):
    """
    Write ``filename`` so that it is either fully replaced or left untouched.

    A plain ``open(path, "w+")`` **truncates first and writes second**. If the
    write then fails partway -- a serialisation ``TypeError``, a full disk, a
    killed process -- what is left on disk is a half-written file where a valid
    one used to be. That truncated file is not inert: the next run of the same
    search reads it while resuming and fails on it, so one crash propagates
    into every subsequent run of that search until the output directory is
    deleted by hand.

    Writing to a temporary file in the *same directory* and then ``os.replace``
    -ing it into place removes the window. ``os.replace`` is atomic on POSIX
    and on Windows, and staying in one directory keeps it a rename within a
    single filesystem, which is where that guarantee holds. On failure the
    temporary file is removed and the original is still whole.
    """
    path = Path(filename)
    os.makedirs(path.parent, exist_ok=True)

    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")

    try:
        with open(tmp, mode) as f:
            yield f
        os.replace(tmp, path)
    except BaseException:
        # BaseException, not Exception: a KeyboardInterrupt mid-write leaves
        # exactly the same debris and must not leak a .tmp file either.
        tmp.unlink(missing_ok=True)
        raise


@contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


def numpy_array_to_json(
    array: np.ndarray, file_path: Union[Path, str], overwrite: bool = False
):
    """
    Write a NumPy array to a json file.

    Parameters
    ----------
    array
        The array that is written to json.
    file_path
        The full path of the file that is output, including the file name and `.json` extension.
    overwrite
        If `True` and a file already exists with the input file_path the .json file is overwritten. If
        `False`, an error will be raised.

    Returns
    -------
    None

    Examples
    --------
    array_2d = np.ones((5,5))
    numpy_array_to_json(array_2d=array_2d, file_path='/path/to/file/filename.json', overwrite=True)
    """

    file_dir = Path(file_path).parent

    if not file_dir.exists():
        os.makedirs(file_dir)

    if overwrite and Path(file_path).exists():
        os.remove(file_path)

    with open(file_path, "w+") as f:
        json.dump(array.tolist(), f)


def numpy_array_from_json(file_path: Union[Path, str]):
    """
    Read a 1D NumPy array from a .json file.

    After loading the NumPy array, the array is flipped upside-down using np.flipud. This is so that the structures
    appear the same orientation as .json files loaded in DS9.

    Parameters
    ----------
    file_path
        The full path of the file that is loaded, including the file name and ``.json`` extension.

    Returns
    -------
    ndarray
        The NumPy array that is loaded from the .json file.

    Examples
    --------
    array_2d = numpy_array_from_json(file_path='/path/to/file/filename.json')
    """
    with open(file_path, "r") as f:
        return np.asarray(json.load(f))


def info_whitespace():
    return conf.instance["general"]["output"]["info_whitespace_length"]
