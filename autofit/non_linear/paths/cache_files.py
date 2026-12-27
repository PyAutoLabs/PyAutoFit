"""
Files cached from a finished result, e.g. the images and positions a downstream library
computes from a fit and passes to the next search.

``CacheFiles`` is the place one result keeps them. It is worked out once, when the result
is made (``Result.cache_files``), because a paths object is the search's own and moves to
another folder as soon as the search fits another model.
"""
import logging
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Callable, Optional

from autonerves import conf

from autofit.tools.util import open_atomic, write_zip_member

logger = logging.getLogger(__name__)

UNREADABLE_ZIP_ERRORS = (
    OSError,
    EOFError,
    zipfile.BadZipFile,
    zlib.error,
    struct.error,
    # A damaged directory can name a compression method, a version or a flag that
    # ``zipfile`` does not support, or an encrypted member, or hold undecodable names.
    NotImplementedError,
    RuntimeError,
    ValueError,
)
"""What reading a damaged zip, or one another process is replacing, can raise."""


def read_zip_member(zip_path, arcname: str) -> Optional[bytes]:
    """
    The member ``arcname`` of the zip at ``zip_path``, or ``None`` when there is no zip,
    it does not hold the member, or it cannot be read.
    """
    try:
        with zipfile.ZipFile(zip_path, "r") as f:
            return f.read(arcname)
    except (KeyError, *UNREADABLE_ZIP_ERRORS):
        return None


def remove_loose_copy(file_path: Path, output_path: Path):
    """
    Delete a file that has just been written into the zip of ``output_path``, and any
    directory between it and ``output_path``, inclusive, that the deletion emptied.

    Called only under ``remove_files``, where the zip is the search's only store; see
    ``AbstractPaths.preserve_in_zip``.
    """
    try:
        file_path.unlink()
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError as e:
        logger.debug(f"Could not remove the preserved copy at {file_path}: {e}")
        return

    directory = file_path.parent
    while True:
        try:
            directory.relative_to(output_path)
        except ValueError:
            # Walked above the search's own output directory.
            return
        try:
            directory.rmdir()
        except OSError:
            # Not empty, or gone already — nothing further to prune.
            return
        if directory == output_path:
            return
        directory = directory.parent


class CacheFiles:
    def __init__(
        self,
        output_path,
        remove_files: bool = False,
        relative_path: Optional[Path] = None,
        analysis_name: Optional[str] = None,
    ):
        """
        The cache files of one result: ``files/`` in the output of its fit, or for one
        analysis of a graph (``FactorGraphModel``) that analysis' own
        ``<analysis_name>/files``. The results of a graph's analyses share one paths
        object, so a cache in the fit's own ``files/`` would hand the first dataset's
        values to every other dataset.

        The location does not change when the search that made the fit is used again.
        If the output folder was moved, it is looked for at the same place under the
        current ``conf.instance.output_path``; if it is in neither place nothing is read
        or written. Making this object, and reading, creates nothing on disk.

        The identifier in the output path does not include the data, so another dataset
        may have been fitted in the same folder. Whoever caches a value must store with it
        what it depends on, and compare that when it is read.

        Parameters
        ----------
        output_path
            The output folder of the fit, beside which its ``.zip`` is.
        remove_files
            Whether a finished fit is kept only as its zip.
        relative_path
            ``output_path`` relative to the output root, where a moved folder is looked
            for, or ``None`` if it is not under that root.
        analysis_name
            The analysis of a graph the files belong to (``Result.sub_analysis_name``).
        """
        self.output_path = Path(output_path)
        self.remove_files = remove_files
        self.relative_path = relative_path
        self.analysis_name = analysis_name

    @classmethod
    def from_paths(cls, paths) -> "CacheFiles":
        """
        The cache files of the fit that ``paths`` is the output of now.
        """
        output_path = Path(paths.output_path)
        try:
            relative_path = output_path.relative_to(conf.instance.output_path)
        except ValueError:
            relative_path = None

        return cls(
            output_path=output_path,
            remove_files=bool(paths.remove_files),
            relative_path=relative_path,
        )

    def for_analysis(self, analysis_name: Optional[str]) -> "CacheFiles":
        """
        The cache files of one analysis of this fit.
        """
        return CacheFiles(
            output_path=self.output_path,
            remove_files=self.remove_files,
            relative_path=self.relative_path,
            analysis_name=analysis_name,
        )

    @staticmethod
    def _holds_output(output_path: Path) -> bool:
        return output_path.is_dir() or Path(f"{output_path}.zip").is_file()

    @property
    def current_output_path(self) -> Optional[Path]:
        """
        Where the fit's output is now, or ``None`` when it is gone. The folder itself may
        not exist, when only its zip is there.
        """
        if self._holds_output(self.output_path):
            return self.output_path

        if self.relative_path is not None:
            moved = Path(conf.instance.output_path) / self.relative_path
            if self._holds_output(moved):
                return moved

        return None

    @property
    def _folder(self) -> Path:
        return Path(self.analysis_name or "") / "files"

    @property
    def path(self) -> Path:
        """
        The folder of the files, which may not exist yet. Under ``remove_files`` the files
        are members of the zip with the same names relative to the output folder.
        """
        return (self.current_output_path or self.output_path) / self._folder

    def read(self, name: str) -> Optional[bytes]:
        """
        The contents of the cache file ``name``, from disk when it is there, else from
        the fit's zip, else ``None``. A file that cannot be read counts as absent, so the
        caller computes its value again.
        """
        output_path = self.current_output_path
        if output_path is None:
            return None

        try:
            return (output_path / self._folder / name).read_bytes()
        except OSError:
            pass

        return read_zip_member(
            f"{output_path}.zip", (self._folder / name).as_posix()
        )

    def write(self, name: str, data: bytes):
        """
        Keep ``data`` as the cache file ``name``: on disk, and in the fit's zip when there
        is one, which is its only home under ``remove_files``.

        Both are written to a temporary file which is then renamed, so another process
        reads the whole old file or the whole new one, and the zip never loses its other
        members. Two processes that write to one zip at the same moment may lose one of
        the two cache files, which is then computed once more.

        A cache is a convenience, so failing to write it is logged and not raised.
        """
        output_path = self.current_output_path
        if output_path is None:
            return

        file_path = output_path / self._folder / name
        zip_path = Path(f"{output_path}.zip")
        zipped = zip_path.is_file()

        try:
            if not (self.remove_files and zipped):
                with open_atomic(file_path, "wb") as f:
                    f.write(data)
            if zipped:
                arcname = (self._folder / name).as_posix()
                if read_zip_member(zip_path, arcname) != data:
                    write_zip_member(zip_path, arcname, data=data)
                if self.remove_files:
                    remove_loose_copy(file_path, output_path)
        except UNREADABLE_ZIP_ERRORS as e:
            logger.warning(f"Could not cache {file_path}: {e}")


class FolderCacheFiles:
    def __init__(self, path, preserve: Optional[Callable] = None):
        """
        Cache files in a given folder, for a result whose paths object is not one of this
        package's: ``read`` and ``write`` as for ``CacheFiles``, with no zip to look in.

        Parameters
        ----------
        path
            The folder.
        preserve
            Called with the path of every file written, e.g. ``paths.preserve_in_zip``.
        """
        self.path = Path(path)
        self.preserve = preserve

    def read(self, name: str) -> Optional[bytes]:
        try:
            return (self.path / name).read_bytes()
        except OSError:
            return None

    def write(self, name: str, data: bytes):
        with open_atomic(self.path / name, "wb") as f:
            f.write(data)
        if self.preserve is not None:
            self.preserve(self.path / name)


def cache_files_from(paths):
    """
    The cache files of a result with these ``paths``, or ``None`` when it has nowhere to
    keep them (no paths, or a fit without output).
    """
    from autofit.non_linear.paths.abstract import AbstractPaths

    if isinstance(paths, AbstractPaths):
        return paths.cache_files()

    files_path = getattr(paths, "_files_path", None)
    if files_path is None:
        return None
    return FolderCacheFiles(files_path, getattr(paths, "preserve_in_zip", None))
