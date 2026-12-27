import datetime as dt
import logging
import os
import json
import re
import shutil
import zipfile
import zlib
from abc import ABC, abstractmethod
from configparser import NoSectionError
from pathlib import Path
from typing import Optional

import numpy as np

from autonerves import conf
from autonerves.test_mode import is_test_mode
from autofit.mapper.identifier import (
    CUSTOM_IDENTIFIER_FILE,
    Identifier,
    IdentifierField,
)
from autofit.non_linear.samples.summary import SamplesSummary

from autofit.text import text_util
from autofit.tools.util import (
    compress_type_for,
    open_,
    write_zip_member,
    zip_directory,
)

logger = logging.getLogger(__name__)

pattern = re.compile(r"(?<!^)(?=[A-Z])")


def _test_mode_segment() -> Optional[str]:
    """
    Returns ``"test_mode"`` when ``PYAUTO_TEST_MODE`` has an active
    test-mode level, else ``None``.

    Inserted into the output-path composition so that smoke runs land
    under ``output/test_mode/...`` instead of sharing a directory with
    real runs. Without this, a cached test-mode result short-circuits
    a later real run at the same paths ("Fit Already Completed").
    """
    return "test_mode" if is_test_mode() else None


def _matches_archived(info: zipfile.ZipInfo, file_path) -> bool:
    """
    Returns whether the archived member described by ``info`` has the same
    content as the file at ``file_path``.

    Compared via the size and CRC already held in the zip's central directory,
    so the archived bytes are never decompressed and the file on disk is read
    once in chunks — a cache artifact can be a large ``.fits`` image.
    """
    if info.file_size != os.path.getsize(file_path):
        return False

    crc = 0
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            crc = zlib.crc32(chunk, crc)

    return crc == info.CRC


def _replace_zip_member(zip_path, arcname: str, file_path):
    """
    Replace the member ``arcname`` of the zip at ``zip_path`` with the file at
    ``file_path``, atomically (``write_zip_member``), keeping its compression.

    Rebuilding the archive from the output directory instead (as the search
    itself does at completion) is not an option here, because with
    ``remove_files`` the directory holds only the file just written.
    """
    write_zip_member(zip_path, arcname, file_path=file_path)


_zip_complete_cache = {}
"""
``zip_is_complete`` results keyed by zip path, each stored with the ``(size,
mtime)`` it was computed for so a rewritten zip is checked again.
"""


def zip_is_complete(zip_path) -> bool:
    """
    Whether the zip at ``zip_path`` holds a completed result: it has a
    ``.completed`` member and every member passes its CRC check
    (``ZipFile.testzip``).

    ``testzip`` reads the whole archive, so the answer is cached per path and
    reused while the zip's size and modification time are unchanged.
    """
    zip_path = str(zip_path)

    try:
        stat = os.stat(zip_path)
    except OSError:
        return False

    key = (stat.st_size, stat.st_mtime_ns)

    cached = _zip_complete_cache.get(zip_path)
    if cached is not None and cached[0] == key:
        return cached[1]

    try:
        with zipfile.ZipFile(zip_path, "r") as f:
            complete = ".completed" in f.namelist() and f.testzip() is None
    except (zipfile.BadZipFile, OSError):
        complete = False

    _zip_complete_cache[zip_path] = (key, complete)

    return complete


NOT_RECORDED = object()
"""
``AbstractPaths.recorded_analysis_tag`` when the output holds no analysis tag record.
"""

ANALYSIS_TAG_FILE = "analysis_tag"
"""
The name of the analysis tag record, ``files/analysis_tag.json``.
"""


class AbstractPaths(ABC):
    stores_search_internal = True
    """
    Whether the search's internal state (``autofit.non_linear.checkpoint``) is
    stored on disk under ``search_internal/``. ``NullPaths`` (no output) and
    ``DatabasePaths`` (results live in the database) store none.
    """

    has_timer = True
    """
    Whether the search times itself into ``files/`` (``Timer``, ``timer_path``).
    ``NullPaths`` and ``DatabasePaths`` do not.
    """

    supports_checkpointing = True
    """
    Whether a backend may write and resume from its own checkpoint file under these
    paths (Dynesty, Nautilus). ``NullPaths`` (no output) does not.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        path_prefix: Optional[os.PathLike] = None,
        is_identifier_in_paths=True,
        parent: Optional["AbstractPaths"] = None,
        unique_tag: Optional[str] = None,
        identifier: str = None,
        image_path_suffix: str = "",
    ):
        """
        Manages the path structure for `NonLinearSearch` output, for analyses both not using and using the search
        API. Use via non-linear searches requires manual input of paths, whereas the search API manages this using the
        search attributes.

        The output path within which the *Paths* objects path structure is contained is set via PyAutoNerves, using the
        command:

        from autonerves import conf
        conf.instance = conf.Config(output_path="path/to/output")

        If we assume all the input strings above are used with the following example names:

        name = "name"
        path_prefix = "folder_0/folder_1"

        The output path of the `NonLinearSearch` results will be:

        /path/to/output/folder_0/folder_1/name

        If ``PYAUTO_TEST_MODE`` has an active level greater than zero, a
        ``test_mode`` segment is inserted directly after the output root:

        /path/to/output/test_mode/folder_0/folder_1/name

        This keeps smoke-test artefacts in a sibling tree so they
        cannot be picked up by a later real run with the same paths.

        Parameters
        ----------
        name
            The name of the non-linear search, which is used as a folder name after the ``path_prefix``. For searchs
            this name is the ``name``.
        path_prefix
            A prefixed path that appears after the output_path but before the name variable.
        is_identifier_in_paths
            If True output path and symlink path terminate with an identifier generated from the
            search and model
        parent
            The parent paths object of this paths object.
        unique_tag
            A unique tag for the search, used to differentiate between searches with the same name.
        identifier
            A custom identifier for the search, if this is not None it will be used instead of the automatically
            generated identifier
        image_path_suffix
            A suffix which is appended to the image path. This is used to differentiate between different
            image outputs, for example the image of the starting point of an MLE.
        """

        self.name = name or ""
        self.path_prefix = path_prefix or ""

        self.unique_tag = unique_tag

        self._non_linear_name = None
        self.__custom_identifier = identifier
        self.__identifier = None

        self.is_identifier_in_paths = is_identifier_in_paths

        self._parent = None
        self.parent = parent

        try:
            self.remove_files = conf.instance["general"]["output"]["remove_files"]

            if conf.instance["general"]["hpc"]["hpc_mode"]:
                self.remove_files = True
        except NoSectionError as e:
            logger.exception(e)

        self.image_path_suffix = image_path_suffix

    @property
    @abstractmethod
    def samples(self):
        pass

    def save_parent_identifier(self):
        pass

    def save_unique_tag(self, is_grid_search=False):
        pass

    def save_analysis_tag(self):
        """
        Record ``analysis_tag`` in the output (``files/analysis_tag.json``) when it is
        set, so a later fit at the same output can be checked against it
        (``check_analysis_tag``). Paths without output record nothing.
        """

    def recorded_analysis_tag(self):
        """
        The analysis tag recorded in this output, or ``NOT_RECORDED`` when the output
        holds no record (an untagged fit, or output written before the tag existed).
        """
        return NOT_RECORDED

    def recorded_analysis_tag_in_archive(self):
        """
        The analysis tag recorded in this output's ``.zip`` (its
        ``files/analysis_tag.json`` member), or ``NOT_RECORDED`` when there is no zip,
        it holds no record or it cannot be read (``restore`` quarantines an unreadable
        zip). Reads the archive only: nothing is extracted or written.
        """
        zip_path = Path(self._zip_path)
        if not zip_path.exists():
            return NOT_RECORDED
        try:
            with zipfile.ZipFile(zip_path, "r") as f:
                try:
                    data = f.read(f"files/{ANALYSIS_TAG_FILE}.json")
                except KeyError:
                    return NOT_RECORDED
        except (zipfile.BadZipFile, OSError):
            return NOT_RECORDED
        return json.loads(data)["analysis_tag"]

    def holds_prior_fit(self) -> bool:
        """
        Whether this output already holds a fit (samples, a search's internal state
        or a completed marker), as opposed to being absent, empty or holding only the
        metadata a fit writes before its search starts. Paths without output hold
        none.
        """
        return False

    def holds_prior_fit_in_archive(self) -> bool:
        """
        Whether this output's ``.zip`` exists: a zip is only written once a fit has
        run, so it always holds one.
        """
        return Path(self._zip_path).exists()

    def check_analysis_tag(
        self, analysis_tag: Optional[str] = NOT_RECORDED, archive: bool = False
    ):
        """
        Raise ``AnalysisTagMismatch`` (a ``SearchException``) when this output records
        an analysis tag that differs from ``analysis_tag`` (by default this paths'
        ``analysis_tag``), the tag of the analysis about to resume or reload it.

        With ``archive`` the output's ``.zip`` is checked too
        (``recorded_analysis_tag_in_archive``). The search does this before
        ``restore``, which may replace an incomplete output directory with the zip's
        contents or delete the zip, and checks the restored output again afterwards,
        all before any pre-fit output is written, so a refused resume leaves the
        output (directory and zip) exactly as it was. The identifier already separates
        tagged fits, but a custom ``identifier=`` or ``is_identifier_in_paths=False``
        bypasses it, so this check is what protects those.

        An output with no record was untagged, or predates the tag. An untagged
        analysis resumes it as before; a tagged analysis is refused when it already
        holds a fit (``holds_prior_fit``), because the fit continued would mix an
        untagged and a tagged fit in one output labelled tagged. An absent, empty or
        metadata-only output is not a fit, so a tagged analysis may start in it.
        """
        if analysis_tag is NOT_RECORDED:
            analysis_tag = self.analysis_tag

        stores = [(self.output_path, self.recorded_analysis_tag, self.holds_prior_fit)]
        if archive:
            stores.append(
                (
                    self._zip_path,
                    self.recorded_analysis_tag_in_archive,
                    self.holds_prior_fit_in_archive,
                )
            )

        for where, recorded_of, holds_fit_of in stores:
            recorded = recorded_of()
            if recorded is NOT_RECORDED:
                if analysis_tag is None or not holds_fit_of():
                    continue
                recorded = None
            elif recorded == analysis_tag:
                continue

            from autofit import exc

            raise exc.AnalysisTagMismatch(
                f"The output at {where} was written by a fit whose analysis "
                f"tag (Analysis.identifier_tag) is {recorded!r}, but the analysis now "
                f"resuming or reloading it has tag {analysis_tag!r}. Resuming would "
                f"mix two kinds of fit in one output, so it is refused and nothing "
                f"was written. Fit with an analysis whose tag matches, or use another "
                f"output path."
            )

    def __str__(self):
        return str(self.output_path)

    def __repr__(self):
        return f"<{self.__class__.__name__} {self}>"

    @property
    def parent(self) -> "AbstractPaths":
        """
        The search performed before this search. For example, a search
        that is then compared to searches during a grid search.
        """
        return self._parent

    @parent.setter
    @abstractmethod
    def parent(self, parent: "AbstractPaths"):
        pass

    @property
    @abstractmethod
    def is_grid_search(self) -> bool:
        pass

    def for_sub_analysis(self, analysis_name: str):
        return self.create_child(name=analysis_name)

    @abstractmethod
    def create_child(
        self,
        name: Optional[str] = None,
        path_prefix: Optional[str] = None,
        is_identifier_in_paths: Optional[bool] = None,
        identifier: Optional[str] = None,
    ) -> "AbstractPaths":
        """
        Create a paths object which is the child of some parent
        paths object. This is done during a GridSearch so that
        results can be stored in the correct directory.

        Parameters
        ----------
        name
        path_prefix
        is_identifier_in_paths
            If False then this path's identifier will not be
            added to its output path.
        identifier

        Returns
        -------
        A new paths object
        """

    search = IdentifierField()
    model = IdentifierField()
    unique_tag = IdentifierField()
    analysis_tag = IdentifierField()
    """
    The opaque tag the fitted ``Analysis`` contributes to the identifier
    (``Analysis.identifier_tag``). ``None`` (the default) adds nothing, so the
    identifier is exactly what it was before the tag existed.
    """

    @property
    def non_linear_name(self):
        if self._non_linear_name is None:
            if self.search is not None:
                self._non_linear_name = pattern.sub(
                    "_", type(self.search).__name__
                ).lower()
        return self._non_linear_name

    @property
    def _identifier(self):
        if self.__custom_identifier is not None:
            return self.__custom_identifier
        if self.__identifier is None:
            if None in (self.model, self.search):
                logger.debug(
                    "Generating identifier without both model and search having been set."
                )

            identifier_list = [self.search, self.model]

            if self.unique_tag is not None:
                identifier_list.append(self.unique_tag)
            # Not in the ``hash_list``: a tag switches the identifier to its own
            # encoding (``Identifier``), so it never hashes like any ``unique_tag``.
            self.__identifier = Identifier(
                identifier_list, analysis_tag=self.analysis_tag
            )

        return self.__identifier

    @_identifier.setter
    def _identifier(self, identifier):
        self.__identifier = identifier

    @property
    def identifier(self):
        return str(self._identifier)

    def save_identifier(self):
        """
        Write ``.identifier``, the description the identifier is the md5 of, so the
        aggregator can recover it (``SearchOutput.persisted_identifier``).

        A custom ``identifier=`` string has no description: the literal string is
        written to ``.custom_identifier`` instead, and readers prefer it, so two
        outputs with different custom identifiers but the same search, model and
        tags keep distinct ids when scraped.

        Only the file of the current mode is kept: a run in an output (e.g. an
        identifier-free one) that an earlier run of the other mode wrote removes that
        run's marker, so a stale custom identifier cannot outrank the new description
        (or a stale description sit beside a custom identifier).
        """
        custom_path = self.output_path / CUSTOM_IDENTIFIER_FILE
        description_path = self.output_path / ".identifier"
        if self.__custom_identifier is not None:
            with open_(custom_path, "w+") as f:
                f.write(str(self.__custom_identifier))
            description_path.unlink(missing_ok=True)
            return
        if not isinstance(self._identifier, Identifier):
            return
        with open_(description_path, "w+") as f:
            f.write(self._identifier.description)
        custom_path.unlink(missing_ok=True)

    @property
    def search_internal_path(self) -> Path:
        """
        The path to the samples folder.
        """

        os.makedirs(self._files_path / "search_internal", exist_ok=True)

        return self._files_path / "search_internal"

    @property
    def image_path(self) -> Path:
        """
        The path to the image folder.
        """

        if not (self.output_path / f"image{self.image_path_suffix}").exists():
            os.makedirs(self.output_path / f"image{self.image_path_suffix}")

        return self.output_path / f"image{self.image_path_suffix}"

    @property
    def profile_path(self) -> Path:
        """
        The path to the profile folder.
        """
        return self.output_path / "profile"

    @property
    def output_path(self) -> Path:
        """
        The path to the output information for a search.
        """

        strings = list(
            filter(
                None,
                [
                    str(conf.instance.output_path),
                    _test_mode_segment(),
                    str(self.path_prefix),
                    self.unique_tag,
                    str(self.name),
                ],
            )
        )

        if self.is_identifier_in_paths:
            strings.append(self.identifier)

        return Path(*strings) if strings else Path("")

    @property
    def timer_path(self) -> Path:
        """
        The folder the search's ``Timer`` writes ``.start_time`` / ``.time`` to:
        ``files/``, outside ``search_internal/`` so the timing survives that folder
        being removed at completion or quarantined on a corrupt checkpoint.
        """
        return self._files_path

    @property
    def _files_path(self) -> Path:
        """
        This is private for a reason, use the save_json etc. methods to save and load json
        """
        files_path = self.output_path / "files"
        try:
            os.makedirs(files_path, exist_ok=True)
        except FileExistsError:
            pass
        return files_path

    def cache_files_path(self, analysis_name: Optional[str] = None) -> Optional[Path]:
        """
        The folder that caches derived from this fit's finished result are kept in (e.g.
        the images and positions a downstream library passes to the next search), or
        ``None`` when the fit has no output to keep them in (``NullPaths``).

        It is the fit's own ``files/``, or for one analysis of a graph
        (``FactorGraphModel``) that analysis' own ``<analysis_name>/files``, the folder
        ``for_sub_analysis`` gives it. The analyses of a graph share one paths object, so
        a cache in the fit's own ``files/`` would hand the first dataset's values to
        every other dataset.

        This creates nothing, unlike ``_files_path``, so looking for a
        cache leaves no empty folder beside a ``remove_files`` zip. A writer makes the
        folder.

        Parameters
        ----------
        analysis_name
            The graph analysis the cache belongs to (``Result.sub_analysis_name``), or
            ``None`` for a fit of one analysis.
        """
        output_path = Path(self.output_path)
        if analysis_name is not None:
            output_path = output_path / analysis_name
        return output_path / "files"

    def zip_remove(self):
        """
        Copy files from the sym linked search folder then remove the sym linked folder.
        """

        self._zip()

    def _zip(self):
        try:
            zip_directory(self.output_path, self._zip_path)

            if self.remove_files:
                shutil.rmtree(
                    self.output_path,
                    ignore_errors=True,
                )

        except FileNotFoundError:
            pass

    def preserve_in_zip(self, file_path):
        """
        Add a file (already inside this search's output directory) to the
        search's ``.zip`` archive so it survives the resume cycle.

        Under ``remove_files`` the zip is what the next resume extracts
        (``restore()``), and at completion the output directory is re-archived
        and removed, so any file written into e.g. ``files/`` *after* a search
        completed — such as a cache artifact derived from the finished result —
        would be lost unless it is also a member of the zip.

        No-op when the zip does not exist (e.g. the search is still running,
        so the file will be zipped with everything else at completion) and
        when the archived member is already byte-identical to the file on
        disk. When the member exists but its content has changed — a cache
        that was invalidated and recomputed — it is replaced, otherwise the
        stale copy would come back at the next ``restore()``.

        Under ``remove_files`` the zip is the **only** store for a search:
        the output directory is deleted once the search is archived, so a
        loose copy left beside the zip is not a second home for the file but
        a directory that should not exist. It shadows the zip for
        ``Aggregator.from_directory``, which then sees a search output with
        no ``.completed`` file. The loose copy is therefore deleted once the
        member is in the archive, along with any parent directory that
        emptied as a result, and ``read_preserved`` reads the member the next
        time the cache is asked for. With ``remove_files`` unset the output
        directory is the primary store and the loose copy stays.

        Parameters
        ----------
        file_path
            Absolute path of the file to preserve; must live under
            ``output_path``, from which its archive name is derived.
        """
        if not Path(self._zip_path).exists():
            return

        file_path = Path(file_path)
        arcname = str(file_path.relative_to(self.output_path))

        replace = False

        with zipfile.ZipFile(self._zip_path, "a") as f:
            try:
                info = f.getinfo(arcname)
            except KeyError:
                f.write(file_path, arcname, compress_type=compress_type_for(file_path))
                info = None

            if info is not None and not _matches_archived(info, file_path):
                replace = True

        if replace:
            _replace_zip_member(
                zip_path=self._zip_path,
                arcname=arcname,
                file_path=file_path,
            )

        if self.remove_files:
            self._remove_preserved_copy(file_path)

    def read_preserved(self, file_path) -> Optional[bytes]:
        """
        The contents of a file ``preserve_in_zip`` keeps: from disk when it is there, else
        from the search's ``.zip``, else ``None``.

        Under ``remove_files`` the zip is the only store of a completed search, so its
        caches have no copy on disk. Nothing is extracted, created or deleted. A zip that
        cannot be read, or that another process removes meanwhile, counts as not holding
        the file, so the caller computes the value again.

        Parameters
        ----------
        file_path
            The path of the file; must be under ``output_path``, from which its name in
            the zip is derived.
        """
        file_path = Path(file_path)

        try:
            return file_path.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            pass

        arcname = file_path.relative_to(self.output_path).as_posix()

        try:
            with zipfile.ZipFile(self._zip_path, "r") as f:
                return f.read(arcname)
        except (KeyError, OSError, zipfile.BadZipFile, zlib.error):
            return None

    def _remove_preserved_copy(self, file_path: Path):
        """
        Delete a file that has just been written into the search's zip, and any
        directory between it and ``output_path`` that the deletion emptied.

        Called only under ``remove_files``, where the zip is the search's only
        store; see ``preserve_in_zip``.

        Parameters
        ----------
        file_path
            Absolute path of the loose file, which lives under ``output_path``.
        """
        output_path = Path(self.output_path)

        try:
            file_path.unlink()
        except FileNotFoundError:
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

    def restore(self):
        """
        Make a zipped result readable from ``output_path`` again, so a resumed fit
        (``result_via_completed_fit``) can read its extracted files.

        Non-destructive:

        - an output directory that is already complete (``.completed``) is the
          search's primary store and is left untouched;
        - otherwise the zip is extracted into a temporary sibling directory which
          is then renamed into place, so a reader never sees a half-extracted
          folder and two processes restoring the same zip both end with a whole
          one (whichever rename lands second finds the first's complete copy);
        - the zip is deleted only when the caller owns it (``_owns_zip``):
          ``remove_files`` is on, so the zip is rebuilt at the end of the fit,
          and the output path is keyed by this search's identifier. Readers that
          do not own the result use ``open_result``, which writes nothing.

        A zip that cannot be read (``BadZipFile``, e.g. truncated by a crash
        before archives were written atomically) is renamed to
        ``<hash>.zip.corrupt_<utc>`` and logged, and the search continues as not
        complete, so one corrupt archive no longer fails every rerun.
        """
        zip_path = Path(self._zip_path)

        if not zip_path.exists():
            return

        output_path = Path(self.output_path)

        if not (output_path / ".completed").exists():
            try:
                self._extract_zip(zip_path=zip_path, output_path=output_path)
            except zipfile.BadZipFile as e:
                self._quarantine_zip(zip_path=zip_path, error=e)
                return
            except FileNotFoundError:
                # Another process restored the same zip and removed it first.
                if not (output_path / ".completed").exists():
                    raise
                return

        if self._owns_zip:
            try:
                os.remove(zip_path)
            except FileNotFoundError:
                pass
            except OSError as e:
                # A concurrent reader holds it open (Windows); it is rebuilt at the
                # end of the fit regardless.
                logger.debug(f"Could not remove the restored zip {zip_path}: {e}")

    @property
    def _owns_zip(self) -> bool:
        """
        Whether ``restore`` may delete the zip after extracting it: ``remove_files``
        is on (the search re-archives its output at completion, so the zip is
        rebuilt) and the output path ends in this search's identifier, so the zip
        is this search's own rather than one shared by every search written to an
        identifier-free path.
        """
        return bool(self.remove_files) and self.is_identifier_in_paths

    @staticmethod
    def _extract_zip(zip_path: Path, output_path: Path):
        """
        Extract ``zip_path`` into ``output_path`` via a temporary sibling directory
        and a rename, so ``output_path`` is either the previous directory or the
        whole extracted archive, never a partial extraction.

        An existing incomplete ``output_path`` (no ``.completed``) is replaced; a
        complete one that another process renamed into place meanwhile is kept and
        this process's copy discarded.
        """
        pid = os.getpid()
        tmp = output_path.with_name(f"{output_path.name}.restore.{pid}.tmp")
        aside = output_path.with_name(f"{output_path.name}.restore.{pid}.old")

        shutil.rmtree(tmp, ignore_errors=True)

        try:
            with zipfile.ZipFile(zip_path, "r") as f:
                f.extractall(tmp)

            if output_path.exists() and not (output_path / ".completed").exists():
                os.replace(output_path, aside)

            try:
                os.rename(tmp, output_path)
            except OSError:
                # Another process put a directory in place first.
                if not (output_path / ".completed").exists():
                    raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(aside, ignore_errors=True)

    @staticmethod
    def _quarantine_zip(zip_path: Path, error: Exception):
        """
        Rename an unreadable zip to ``<name>.corrupt_<utc>`` so it is kept for
        inspection but no longer read, and log why.
        """
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        corrupt = zip_path.with_name(f"{zip_path.name}.corrupt_{stamp}")

        try:
            os.replace(zip_path, corrupt)
        except FileNotFoundError:
            return

        logger.warning(
            f"The result zip {zip_path} could not be read ({error}). It has been moved "
            f"to {corrupt} and the search will run as not complete."
        )

    def open_result(self):
        """
        A read-only view of this search's completed result, for downstream stages
        that read a result they do not own.

        Returns the output directory (a ``Path``) when it holds a completed result,
        otherwise a ``zipfile.Path`` into the result zip when that is complete, and
        ``None`` when neither is. Both support ``/``, ``exists``, ``open`` and
        ``read_text``. Unlike ``restore``, nothing is extracted, moved or deleted.
        """
        output_path = Path(self.output_path)

        if (output_path / ".completed").exists():
            return output_path

        if zip_is_complete(self._zip_path):
            return zipfile.Path(self._zip_path)

        return None

    def __eq__(self, other):
        return isinstance(other, AbstractPaths) and all(
            [
                self.path_prefix == other.path_prefix,
                self.name == other.name,
                self.non_linear_name == other.non_linear_name,
            ]
        )

    @property
    def _zip_path(self) -> str:
        return f"{self.output_path}.zip"

    @abstractmethod
    def save_json(self, name, object_dict: dict, prefix: str = ""):
        pass

    @abstractmethod
    def load_json(self, name, prefix: str = "") -> dict:
        pass

    @abstractmethod
    def save_array(self, name, array: np.ndarray):
        pass

    @abstractmethod
    def load_array(self, name) -> np.ndarray:
        pass

    @abstractmethod
    def save_fits(self, name: str, fits, prefix: str = ""):
        pass

    @abstractmethod
    def load_fits(self, name: str, prefix: str = ""):
        pass

    @abstractmethod
    def save_object(self, name: str, obj: object, prefix: str = ""):
        pass

    @abstractmethod
    def load_object(self, name: str, prefix: str = ""):
        pass

    @abstractmethod
    def remove_object(self, name: str):
        pass

    @abstractmethod
    def is_object(self, name: str) -> bool:
        pass

    def save_search_internal(self, obj):
        raise NotImplementedError

    def load_search_internal(self):
        raise NotImplementedError

    def remove_search_internal(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def is_complete(self) -> bool:
        pass

    @abstractmethod
    def completed(self):
        pass

    @abstractmethod
    def save_all(self, search_config_dict=None, info=None):
        pass

    @abstractmethod
    def load_samples(self):
        """
        Load samples from the database
        """

    @abstractmethod
    def save_samples(self, samples):
        """
        Save samples to the database
        """

    def save_samples_summary(
        self,
        samples_summary: SamplesSummary,
        name: str = "",
    ):
        """
        Save samples summary to the database.
        """

    def load_samples_summary(self) -> SamplesSummary:
        """
        Load samples summary from the database.
        """

    @abstractmethod
    def save_latent_samples(self, latent_samples):
        """
        Save latent variables. These are values computed from an instance and output
        during analysis.
        """

    @abstractmethod
    def load_samples_info(self):
        pass

    def save_summary(
        self,
        samples,
        latent_samples,
        log_likelihood_function_time,
        visualization_time = None,
    ):
        result_info = text_util.result_info_from(
            samples=samples,
        )
        self.output_model_results(result_info=result_info)

        if latent_samples:
            result_info = text_util.result_info_from(
                samples=latent_samples,
            )
            filename = self.output_path / "latent.results"
            with open_(filename, "w") as f:
                f.write(result_info)

        search = getattr(self, "search", None)
        search_capabilities = None
        if search is not None and getattr(type(search), "objective_target", None):
            from autofit.non_linear.search.capabilities import (
                capability_summary_from,
                run_summary_from,
            )

            search_capabilities = capability_summary_from(search) + run_summary_from(
                search
            )

        text_util.search_summary_to_file(
            samples=samples,
            log_likelihood_function_time=log_likelihood_function_time,
            visualization_time=visualization_time,
            filename=self.output_path / "search.summary",
            search_capabilities=search_capabilities,
        )

    @property
    def _samples_file(self) -> Path:
        return self._files_path / "samples.csv"

    @property
    def _latent_variables_file(self) -> Path:
        return self._files_path / "latent.csv"

    @property
    def _covariance_file(self) -> Path:
        return self._files_path / "covariance.csv"

    @property
    def _info_file(self) -> Path:
        return self._files_path / "samples_info.json"

    def output_model_results(self, result_info):

        filename = self.output_path / "model.results"

        with open_(filename, "w") as f:
            f.write(result_info)
