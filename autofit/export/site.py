"""
``site``: a static, self-contained HTML site of the results in a results index, to
browse finished fits project → object → pipeline stage → search without opening the
``output/`` tree.

``site(index_dir, dist)`` reads an existing index (``autofit.results.ResultsIndex``;
it is never updated here) and writes to ``dist``::

    dist/
        index.html                  the project: the timeline (findings and build
                                    notes, newest first), state counts, objects,
                                    completeness gaps (with a library), new since the
                                    last build
        findings/<finding>.html     one finding: claim, status, body, evidence links
        findings/<finding>/*.png    the finding's copied figures
        objects/<object>/index.html one object: its stages in order, hook sections
        objects/<object>/<stage>.html  that object's results of the stage, newest first
        stages/<stage>.html         the stage's fit gallery: every object's fit image
                                    beside its median and 3σ parameter table
        results/<id>/index.html     one search: images, model.results, samples summary,
                                    status record
        results/<id>/...            the result's copied allow-list
        assets/site.css
        site.json                   the versioned manifest

Only an allow-list is copied per result — ``image/*.png``, ``model.results``,
``files/samples_summary.json`` (as ``samples_summary.json``) and the status record
``<output_path>.status.json`` (as ``status.json``) — from the result folder, or read in
place from ``<output_path>.zip`` when the folder does not hold it. Pages never link
into ``output/``, so the site survives the results moving.

**Rebuilds are incremental.** Each result has a fingerprint (the aggregate-CSV row
fingerprint, the status record's and ``model.results``' size and modification time,
the ``image/`` listing, its state and where it sits on the site); a result whose
fingerprint matches ``site.json`` keeps its ``results/<id>/`` tree untouched. Every
file is written atomically and only when its bytes differ from what is on disk, so a
listing page that did not change keeps its modification time. Results no longer in
the index, and pages of objects and stages that no longer exist, are removed.

**Findings and the dated feed** (``autofit.export.findings``). With ``findings=`` (a
project's ``wiki/project/findings/``), the project page opens with a timeline: each
finding newest first (on one date, confirmed before draft, then by file name) —
confirmed ones plainly, drafts marked, an agent's draft as "agent draft — not
confirmed", retracted ones struck through — interleaved with the build notes of the
feed ``<site>.feed.jsonl`` beside the site, which every build appends to when a result
is new or changed state. Malformed finding files are listed in a small note, never
rendered. A finding's evidence links to its result pages and stage contact sheets;
evidence that does not resolve is shown as text marked "not found".

A finding's ``figure:`` evidence is the one widening of the allow-list above: a
``.png`` that resolves (after following links) inside ``project_root``, at most 5 MB,
is copied to ``findings/<finding>/``; anything else is shown as "not allowed" text.
``project_root`` defaults to the folder holding the ``wiki/`` the findings sit in.

How results map onto objects and stages is a ``SiteHook``: the defaults read the
search's ``unique_tag`` / ``name``; a library built on PyAutoFit (e.g. a pipeline with
a fixed stage order, or extra per-object pages) passes its own.
"""
import dataclasses
import hashlib
import importlib
import json
import logging
import os
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from autofit.aggregator.summary.aggregate_csv.cache import row_fingerprint
from autofit.aggregator.zip_member import ZipMember
from autofit.export import site_html as h
from autofit.export.findings import (
    Finding,
    append_feed,
    default_project_root,
    feed_entry,
    load_findings,
    read_feed,
)
from autofit.export.package import _autofit_version, index_hash
from autofit.non_linear.status.states import Product, ResultState
from autofit.results.index import DEFAULT_LATEST_KEY, ResultsIndex
from autofit.results.record import ResultRecord
from autofit.tools.util import DAMAGED_ZIP_ERRORS, open_atomic

logger = logging.getLogger(__name__)

SCHEMA = 1
SITE_JSON = "site.json"
CSS_PATH = "assets/site.css"
FIGURE_MAX_BYTES = 5 * 1024**2
FEED_SHOWN = 100
"""The newest build notes shown on the timeline; the feed file keeps them all."""

PathLike = Union[str, os.PathLike]

_FINISHED = (str(ResultState.COMPLETED), str(ResultState.SUPERSEDED))


class SiteException(Exception):
    pass


@dataclass
class SiteReport:
    dist: Path
    written: List[str] = field(default_factory=list)
    """Results whose files were (re)written by this build."""
    kept: List[str] = field(default_factory=list)
    """Results left untouched because their fingerprint did not change."""
    removed: List[str] = field(default_factory=list)
    """Results no longer in the index, whose trees were deleted."""
    pages_written: int = 0
    pages_unchanged: int = 0
    bytes: int = 0
    """The size of the whole site after the build."""
    findings: int = 0
    """Findings shown (drafts included)."""
    drafts: int = 0
    """Of those, drafts."""
    problems: List[Tuple[str, str]] = field(default_factory=list)
    """Finding files not shown, as ``(file name, reason)``."""
    feed_entry: Optional[Dict] = None
    """The entry this build appended to the feed (``None`` when nothing changed)."""

    def __str__(self):
        line = (
            f"site {self.dist}: {len(self.written) + len(self.kept)} results (wrote "
            f"{len(self.written)}, kept {len(self.kept)}, removed {len(self.removed)}); "
            f"{self.pages_written} pages written, {self.pages_unchanged} unchanged; "
            f"{self.bytes / 1024**2:.1f} MB"
        )
        if self.findings or self.problems:
            line += (
                f"; {self.findings} findings ({self.drafts} drafts), "
                f"{len(self.problems)} not shown"
            )
        return line


class SiteHook:
    """
    How results map onto the site. Override any method; the defaults need nothing
    beyond what the results index records.
    """

    contact_preference: Tuple[str, ...] = ("fit.png", "subplot_fit.png")
    gallery_max_parameters: int = 30
    """Above this many free parameters a stage's fit gallery links to the result page
    instead of showing the parameter table."""

    def object_of(self, record: ResultRecord) -> str:
        """
        The object (dataset, lens, galaxy) a result is a fit of.
        """
        for value in (record.unique_tag, record.object_id, record.path_prefix):
            if value:
                return str(value)
        # A fit that failed before writing ``files/search.json``: where it sits,
        # ``<root>/<object path>/<name>/<identifier>``.
        try:
            relative = PurePosixPath(
                Path(record.output_path).relative_to(record.root).as_posix()
            )
        except ValueError:
            relative = PurePosixPath()
        if len(relative.parts) > 2:
            return str(relative.parent.parent)
        return "(none)"

    def stage_of(self, record: ResultRecord) -> str:
        """
        The pipeline stage a result belongs to: by default the first ``/`` segment of
        the search's ``name``, so the cells of a grid search (named
        ``<grid>/<grid id>/<cell>``) sit at their grid's stage.
        """
        if record.name:
            return record.name.split("/")[0] or record.name
        return Path(record.output_path).parent.name

    def variant_of(self, record: ResultRecord) -> str:
        """
        What tells apart fits of one stage of one object: by default the
        ``path_prefix`` without the object's own segment, then the rest of a nested
        ``name`` (a grid search's cell).
        """
        obj = self.object_of(record)
        if record.path_prefix == obj:
            parts = []
        else:
            parts = [
                part
                for part in PurePosixPath(record.path_prefix or "").parts
                if part != obj
            ]
        if record.name and "/" in record.name:
            parts += record.name.split("/")[1:]
        return "/".join(part for part in parts if part)

    def stage_order(self, stages: Sequence[str]) -> List[str]:
        """
        The order stages are listed in, on every page and as the columns of the
        project's stage grid. ``stages`` arrive in run order (each stage's earliest
        result date, then name), which the default keeps; a pipeline whose stages
        do not run one after another reorders them here.
        """
        return list(stages)

    def contact_image(self, stage: str, names: Sequence[str]) -> Optional[str]:
        """
        The image (a name in the result's ``image/``) that stands for a result on
        a stage's contact sheet.
        """
        for name in self.contact_preference:
            if name in names:
                return name
        return sorted(names)[0] if names else None

    def object_sections(
        self, obj: str, records: Sequence[ResultRecord]
    ) -> List[Tuple[str, str]]:
        """
        Extra ``(title, html)`` blocks for an object's page. The HTML is inserted as
        it is: escape what you put in it.
        """
        return []


def load_hook(spec: Union[None, str, SiteHook]) -> SiteHook:
    """
    A hook from ``"package.module:attribute"`` (a class is instantiated), or the
    default ``SiteHook``.
    """
    if spec is None:
        return SiteHook()
    if not isinstance(spec, str):
        return spec
    module_name, _, attribute = spec.partition(":")
    if not module_name or not attribute:
        raise SiteException(f"A hook is 'package.module:attribute', not {spec!r}.")
    hook = getattr(importlib.import_module(module_name), attribute)
    if isinstance(hook, type):
        hook = hook()
    return hook


_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def slug(name: str) -> str:
    """
    A file-name- and URL-safe form of ``name``: unchanged when it already is one,
    otherwise cleaned and suffixed with a short hash, so two names never share a slug.
    """
    name = str(name)
    cleaned = _SAFE.sub("_", name).strip("._") or "_"
    if cleaned == name and name.lower() != "index":
        return name
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:6]
    return f"{cleaned}-{digest}"


def write_if_changed(path: Path, data: Union[bytes, str]) -> bool:
    """
    Write ``data`` to ``path`` atomically unless the file already holds exactly those
    bytes. Returns whether it was written.
    """
    if isinstance(data, str):
        data = data.encode("utf-8")
    path = Path(path)
    try:
        if path.stat().st_size == len(data) and path.read_bytes() == data:
            return False
    except OSError:
        pass
    with open_atomic(path, "wb") as f:
        f.write(data)
    return True


def _natural(name: str) -> List:
    """
    A sort key ordering names alphanumerically, so ``obj2`` comes before ``obj10``.
    """
    return [
        (0, int(part), "") if part.isdigit() else (1, 0, part.lower())
        for part in re.split(r"(\d+)", str(name))
        if part
    ]


def _date(record: ResultRecord) -> Optional[str]:
    return (record.status or {}).get("updated") or record.completed_at


def _stat(path: Path) -> Optional[List[int]]:
    try:
        stat = path.stat()
    except OSError:
        return None
    return [stat.st_size, stat.st_mtime_ns]


def _fingerprint(record: ResultRecord, placement: Sequence) -> str:
    output_path = Path(record.output_path)
    images = []
    if (output_path / "image").is_dir():
        for path in sorted((output_path / "image").glob("*.png")):
            images.append([path.name, *(_stat(path) or [])])
    parts = [
        row_fingerprint(output_path),
        _stat(Path(f"{output_path}{Product.STATUS}")),
        _stat(output_path / "model.results"),
        images,
        record.state,
        record.reason,
        list(placement),
    ]
    return hashlib.sha1(json.dumps(parts, default=str).encode("utf-8")).hexdigest()


def _image_name(name: str) -> str:
    stem = name[: -len(".png")] if name.endswith(".png") else name
    return f"{slug(stem)}.png"


_SCRUBBED = 2
"""The path-scrubbing version a kept result must have been written with (2: paths
inside free text, such as a superseded result's reason, are scrubbed too)."""


def _read(path: Union[Path, ZipMember]) -> bytes:
    """
    The bytes of a result's file; an ``OSError`` if it is in a zip that is damaged.
    """
    try:
        return path.read_bytes()
    except DAMAGED_ZIP_ERRORS as exception:
        raise OSError(f"{type(exception).__name__}: {exception}") from exception


def _sources(record: ResultRecord) -> Dict[str, Callable[[], bytes]]:
    """
    The allow-list of a result: site file name → a reader of its bytes. The folder
    wins; what it does not hold is read in place from the zip.
    """
    output_path = Path(record.output_path)
    sources = {}
    folder = output_path if output_path.is_dir() else None
    zip_path = Path(f"{output_path}{Product.ZIP}")
    zip_root = ZipMember(zip_path) if zip_path.is_file() else None

    for root in (folder, zip_root):
        if root is None:
            continue
        try:
            images = sorted(
                (path for path in (root / "image").glob("*.png") if path.is_file()),
                key=lambda path: path.name,
            )
            members = [
                (name, root / member)
                for member, name in (
                    ("model.results", "model.results"),
                    ("files/samples_summary.json", "samples_summary.json"),
                )
                if (root / member).is_file()
            ]
        except (OSError, *DAMAGED_ZIP_ERRORS) as exception:
            logger.warning(
                f"site: cannot list {root}: {type(exception).__name__}: {exception}"
            )
            continue
        for path in images:
            sources.setdefault(f"image/{_image_name(path.name)}", partial(_read, path))
        for name, path in members:
            sources.setdefault(name, partial(_read, path))

    status = Path(f"{output_path}{Product.STATUS}")
    if status.is_file():
        sources["status.json"] = lambda: _scrubbed_status(status, record)
    return sources


_WINDOWS_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")


def _is_absolute_path(value: str) -> bool:
    """
    Whether ``value`` is an absolute POSIX or Windows path (not a URL, not a
    relative path that merely holds a slash).
    """
    return PurePosixPath(value).is_absolute() or bool(_WINDOWS_PATH.match(value))


def _shown(path, root) -> str:
    """
    ``path`` as the site shows it: relative to ``root`` under the root folder's
    name, else its last four parts. Never an absolute path.
    """
    try:
        relative = Path(path).relative_to(root)
        root = Path(root)
        name = root.name or root.resolve().name
        return PurePosixPath(name, relative.as_posix()).as_posix()
    except (TypeError, ValueError):
        pure = (
            PureWindowsPath(path) if _WINDOWS_PATH.match(str(path)) else PurePosixPath(path)
        )
        parts = [part for part in pure.parts if part != pure.anchor]
        return PurePosixPath(*parts[-4:]).as_posix() if parts else ""


def _scrub_paths(value, record: ResultRecord):
    """
    ``value`` (parsed JSON) with every absolute path string, at any depth, shown the
    way ``shown_path`` shows a result's folder.
    """
    if isinstance(value, dict):
        return {key: _scrub_paths(item, record) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_paths(item, record) for item in value]
    if isinstance(value, str) and _is_absolute_path(value):
        return _shown(value, record.root)
    return value


_TEXT_PATH = re.compile(
    r"""(?:^|(?<=[\s('":]))(?:/[^\s/]|[A-Za-z]:[\\/])\S*"""
)
"""An absolute path inside free text: a POSIX path (``/`` then neither ``/`` nor
whitespace, so a URL's ``//`` never matches) or a Windows drive path, at the start or
after whitespace, ``(``, a quote or ``:``."""

_TRAILING = ".,;:!?)'\""
"""Punctuation that ends a sentence, not a path: kept, but not shortened."""


def _scrub_text(text: Optional[str], root) -> Optional[str]:
    """
    ``text`` with every absolute path inside it shown as ``_shown`` shows it (relative
    to ``root``, else its last parts). URLs and relative paths are left alone, and
    trailing punctuation stays outside the shortened path.
    """
    if not text:
        return text

    def shorten(match) -> str:
        token = match.group(0)
        path = token.rstrip(_TRAILING)
        if not _is_absolute_path(path):
            return token
        shown = _shown(path, root)
        return f"{shown}{token[len(path):]}" if shown else token

    return _TEXT_PATH.sub(shorten, text)


def _for_site(record: ResultRecord) -> ResultRecord:
    """
    A copy of ``record`` as the site shows it: its free text scrubbed of absolute
    paths. The index's own record is never changed.
    """
    reason = _scrub_text(record.reason, record.root)
    if reason == record.reason:
        return record
    return dataclasses.replace(record, reason=reason)


def _scrubbed_status(status: Path, record: ResultRecord) -> bytes:
    """
    The status record as the site carries it: parsed, every absolute path scrubbed,
    re-serialised. An unparseable record is not copied (it may hold a path).
    """
    try:
        parsed = json.loads(status.read_bytes())
    except ValueError as exception:
        raise OSError(f"unparseable status record, not copied: {exception}")
    return json.dumps(
        _scrub_paths(parsed, record), indent=1, ensure_ascii=False
    ).encode("utf-8")


class _Builder:
    def __init__(self, dist: Path, report: SiteReport):
        self.dist = dist
        self.report = report
        self.pages = set()

    def page(self, relative: str, text: str):
        path = self.dist / relative
        self.pages.add(path)
        if write_if_changed(path, text):
            self.report.pages_written += 1
        else:
            self.report.pages_unchanged += 1


@dataclass
class _Entry:
    id: str
    record: ResultRecord
    object: str
    stage: str
    variant: str
    date: Optional[str]
    files: List[str]

    @property
    def images(self) -> List[str]:
        return [name[len("image/") :] for name in self.files if name.startswith("image/")]


def shown_path(record: ResultRecord) -> str:
    """
    Where a result sits, as the site shows it: its output folder relative to its
    root, under the root folder's name (``output/slacs/stage_1/<id>``), so no laptop
    or HPC path reaches the site. A folder outside its root keeps its last parts.
    """
    return _shown(record.output_path, record.root)


def _result_ids(records: Sequence[ResultRecord]) -> Dict[str, str]:
    """
    Each record's site id: its identifier, or its index key when the identifier is
    missing or shared with another result.
    """
    counts = Counter(record.identifier for record in records if record.identifier)
    return {
        record.output_path: (
            record.identifier
            if record.identifier
            and counts[record.identifier] == 1
            and slug(record.identifier) == record.identifier
            else record.key
        )
        for record in records
    }


def _read_previous(dist: Path) -> Optional[Dict]:
    try:
        document = json.loads((dist / SITE_JSON).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        return None
    return document


def _load_index(index_dir: Path) -> ResultsIndex:
    manifest_path = index_dir / "index.json"
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exception:
        raise SiteException(
            f"{index_dir} is not a results index (no readable index.json): {exception}"
        )
    roots = manifest.get("roots")
    if not roots:
        raise SiteException(f"{manifest_path} names no roots.")
    return ResultsIndex(
        roots,
        index_dir=index_dir,
        latest_key=tuple(manifest.get("latest_key") or DEFAULT_LATEST_KEY),
    )


def _run_order(entries) -> List[str]:
    """
    Every stage in the order it ran: by the earliest date among its results (stages
    with no date last), then by name.
    """
    first = {}
    for entry in entries:
        date = entry.date or "~"
        if entry.stage not in first or date < first[entry.stage]:
            first[entry.stage] = date
    return sorted(first, key=lambda stage: (first[stage], stage))


def _newest_first(entries):
    return sorted(entries, key=lambda e: (e.date or "", e.id), reverse=True)


def _status_summary(entries) -> str:
    counts = Counter(entry.record.state for entry in entries)
    order = [str(state) for state in ResultState]
    return ", ".join(
        f"{count} {h.state(state)}"
        for state, count in sorted(
            counts.items(), key=lambda item: order.index(item[0]) if item[0] in order else 99
        )
    )


def _latest_finished(entries) -> Optional[_Entry]:
    finished = [entry for entry in entries if entry.record.state in _FINISHED]
    pool = finished or list(entries)
    if not pool:
        return None
    return max(
        pool,
        key=lambda e: (e.record.state == str(ResultState.COMPLETED), e.date or "", e.id),
    )


def _render_result(entry: _Entry, data: Dict[str, bytes]) -> str:
    record = entry.record
    obj_href = f"../../objects/{slug(entry.object)}/"
    body = []
    body.append(
        h.fields(
            [
                ("state", h.state(record.state, record.reason)),
                ("object", h.link(f"{obj_href}index.html", entry.object)),
                ("stage", h.link(f"{obj_href}{slug(entry.stage)}.html", entry.stage)),
                ("variant", h.escape(entry.variant) or '<span class="muted">-</span>'),
                ("date", h.escape(entry.date)),
                ("search", h.escape(record.search)),
                ("identifier", f"<code>{h.escape(record.identifier)}</code>"),
                ("output_path", f"<code>{h.escape(shown_path(record))}</code>"),
            ]
        )
    )
    if entry.images:
        body.append("<h2>Images</h2>")
        body.append(
            h.figure_grid(
                (f"image/{name}", h.escape(name), f"image/{name}") for name in entry.images
            )
        )
    if "model.results" in data:
        body.append("<h2>model.results</h2>")
        text = data["model.results"].decode("utf-8", errors="replace")
        body.append(f"<pre>{h.escape(text)}</pre>")
    if "samples_summary.json" in data:
        body.append("<h2>Samples summary</h2>")
        body.append(
            h.samples_summary(data["samples_summary.json"].decode("utf-8", errors="replace"))
        )
    if "status.json" in data:
        body.append("<h2>Status record</h2>")
        try:
            status = json.loads(data["status.json"])
        except ValueError:
            status = None
        if isinstance(status, dict):
            body.append(
                h.fields(
                    (
                        key,
                        h.escape(
                            value
                            if isinstance(value, (str, int, float)) or value is None
                            else json.dumps(value)
                        ),
                    )
                    for key, value in status.items()
                )
            )
        body.append('<p><a href="status.json">status.json</a></p>')
    return h.page(
        f"{entry.object} · {entry.stage}",
        "".join(body),
        depth=2,
        crumbs=[
            ("../../index.html", "project"),
            (f"{obj_href}index.html", entry.object),
            (f"{obj_href}{slug(entry.stage)}.html", entry.stage),
        ],
    )


def _write_result(dist: Path, entry: _Entry) -> List[str]:
    """
    Copy a result's allow-list into ``results/<id>/`` and render its page; drop any
    file there that is no longer part of it. Returns the copied files.
    """
    directory = dist / "results" / entry.id
    data = {}
    for name, read in _sources(entry.record).items():
        try:
            data[name] = read()
        except (OSError, KeyError) as exception:
            logger.warning(f"site: cannot read {name} of {entry.record.output_path}: {exception}")
    entry.files = sorted(data)
    for name, content in data.items():
        write_if_changed(directory / name, content)
    write_if_changed(directory / "index.html", _render_result(entry, data))
    keep = {directory / name for name in entry.files} | {directory / "index.html"}
    for path in sorted(directory.rglob("*"), reverse=True):
        if path.is_file() and path not in keep:
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return entry.files


def site(
    index_dir: PathLike,
    dist: PathLike,
    library=None,
    title: Optional[str] = None,
    hook: Union[None, str, SiteHook] = None,
    force: bool = False,
    findings: Optional[PathLike] = None,
    project_root: Optional[PathLike] = None,
) -> SiteReport:
    """
    Build the static results site of the index at ``index_dir`` into ``dist`` (see the
    module docstring). The index is read, never updated: run ``python -m
    autofit.results index`` first. Every build may append one line to the feed
    ``<site>.feed.jsonl`` beside ``dist``.

    Parameters
    ----------
    library
        A ``ResultsLibrary`` or the path of its ``library.yaml``: the project page
        then shows its completeness and every gap with its reason.
    title
        The project page's heading (default: the previous build's, else the
        library's name, else the index folder's parent's name).
    hook
        A ``SiteHook`` or ``"package.module:attribute"`` naming one.
    force
        Rewrite every result's files, even those whose fingerprint is unchanged.
    findings
        A folder of finding files (``wiki/project/findings/``) shown on the timeline.
    project_root
        The folder a finding's ``figure:`` paths resolve against, and that no copied
        figure may lie outside (default: the folder holding the findings' ``wiki/``).
    """
    index_dir = Path(index_dir)
    dist = Path(dist)
    index = _load_index(index_dir)
    hook = load_hook(hook)
    # Every page, site.json and the completeness check read these copies, so no
    # absolute path inside a record's text (a superseded result's reason names the
    # result that replaced it) reaches the site.
    records = [_for_site(record) for record in index.records()]

    completeness = None
    if library is not None:
        from autofit.results.completeness import check
        from autofit.results.library import ResultsLibrary

        if isinstance(library, (str, os.PathLike)):
            library = ResultsLibrary.from_yaml(library)
        completeness = check(library, records)

    dist.mkdir(parents=True, exist_ok=True)
    previous = _read_previous(dist)
    previous_results = (previous or {}).get("results") or {}
    title = (
        title
        or (previous or {}).get("title")
        or (completeness.name if completeness is not None else None)
        or index_dir.resolve().parent.name
    )
    report = SiteReport(dist=dist)
    builder = _Builder(dist, report)

    ids = _result_ids(records)
    entries: List[_Entry] = []
    documents = {}
    for record in records:
        entry = _Entry(
            id=ids[record.output_path],
            record=record,
            object=hook.object_of(record),
            stage=hook.stage_of(record),
            variant=hook.variant_of(record),
            date=_date(record),
            files=[],
        )
        fingerprint = _fingerprint(
            record, (entry.object, entry.stage, entry.variant, entry.date)
        )
        old = previous_results.get(entry.id)
        directory = dist / "results" / entry.id
        shown = shown_path(record)
        # An older site.json recorded the absolute path, or copied the status record
        # unscrubbed: its page shows those paths too, so that result is rewritten
        # once rather than kept.
        if (
            not force
            and old is not None
            and old.get("fingerprint") == fingerprint
            and old.get("output_path") == shown
            and old.get("scrubbed") == _SCRUBBED
            and all((directory / name).is_file() for name in [*old.get("files", []), "index.html"])
        ):
            entry.files = list(old.get("files", []))
            report.kept.append(entry.id)
        else:
            _write_result(dist, entry)
            report.written.append(entry.id)
        entries.append(entry)
        documents[entry.id] = {
            "output_path": shown,
            "object": entry.object,
            "stage": entry.stage,
            "variant": entry.variant,
            "state": record.state,
            "reason": record.reason,
            "date": entry.date,
            "fingerprint": fingerprint,
            "files": entry.files,
            "scrubbed": _SCRUBBED,
        }

    current = set(documents)
    results_dir = dist / "results"
    if results_dir.is_dir():
        for path in sorted(results_dir.iterdir()):
            if path.name not in current:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                report.removed.append(path.name)

    write_if_changed(dist / CSS_PATH, h.CSS)

    by_object = defaultdict(list)
    for entry in entries:
        by_object[entry.object].append(entry)
    stages_all = list(hook.stage_order(_run_order(entries)))

    for obj, obj_entries in by_object.items():
        _object_pages(builder, hook, obj, obj_entries, stages_all)
    for stage in stages_all:
        _contact_sheet(builder, hook, stage, by_object)

    built = datetime.now(timezone.utc).isoformat(timespec="seconds")
    new = None
    if previous is not None:
        new = _newest_first(e for e in entries if e.id not in previous_results)
    digest = index_hash(index)

    shown: List[Finding] = []
    if findings is not None:
        shown, report.problems = load_findings(findings)
        root = Path(project_root) if project_root is not None else default_project_root(findings)
        for finding in shown:
            _finding_page(builder, finding, entries, stages_all, root.absolute())
    report.findings = len(shown)
    report.drafts = sum(finding.is_draft for finding in shown)

    document = {
        "schema": SCHEMA,
        "title": title,
        "built": built,
        "autofit_version": _autofit_version(),
        # Only the folder name: an absolute laptop or HPC path must not reach the site.
        "index_dir": index_dir.resolve().name,
        "index_hash": digest,
        "library": completeness.name if completeness is not None else None,
        "results": documents,
    }

    report.feed_entry = feed_entry(previous, document, built, completeness)
    if report.feed_entry is not None:
        append_feed(dist, report.feed_entry)
    timeline = _timeline(shown, read_feed(dist), report.problems)
    _project_page(
        builder, title, index, digest, records, entries, by_object, stages_all,
        completeness, new, built, timeline,
    )
    for folder in ("objects", "stages", "findings"):
        _prune_pages(dist / folder, builder.pages)

    write_if_changed(dist / SITE_JSON, json.dumps(document, indent=1))

    report.bytes = sum(path.stat().st_size for path in dist.rglob("*") if path.is_file())
    logger.info(str(report))
    return report


def _prune_pages(folder: Path, pages: set):
    if not folder.is_dir():
        return
    for path in sorted(folder.rglob("*"), reverse=True):
        if path.is_file() and path not in pages:
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def _result_row(entry: _Entry, href_root: str, with_object: bool = False) -> List[str]:
    record = entry.record
    row = []
    if with_object:
        row.append(h.link(f"{href_root}objects/{slug(entry.object)}/index.html", entry.object))
        row.append(
            h.link(
                f"{href_root}objects/{slug(entry.object)}/{slug(entry.stage)}.html", entry.stage
            )
        )
    row += [
        h.state(record.state, record.reason),
        h.escape(entry.variant),
        h.escape(entry.date),
        h.escape(record.search),
        h.link(f"{href_root}results/{entry.id}/index.html", (record.identifier or entry.id)[:12]),
    ]
    return row


_RESULT_HEADERS = ["state", "variant", "date", "search", "result"]


def _object_pages(
    builder: _Builder, hook: SiteHook, obj: str, entries: List[_Entry], stages: List[str]
):
    base = f"objects/{slug(obj)}"
    by_stage = defaultdict(list)
    for entry in entries:
        by_stage[entry.stage].append(entry)
    crumbs = [("../../index.html", "project")]

    body = [h.stats(Counter(entry.record.state for entry in entries))]
    for stage in [stage for stage in stages if stage in by_stage]:
        body.append(
            f"<h2>{h.link(f'{slug(stage)}.html', stage)} "
            f'<span class="small">{h.link(f"../../stages/{slug(stage)}.html", "all objects →")}'
            "</span></h2>"
        )
        body.append(
            h.table(_RESULT_HEADERS, (_result_row(e, "../../") for e in _newest_first(by_stage[stage])))
        )
    for section_title, section in hook.object_sections(obj, [e.record for e in entries]):
        body.append(f"<h2>{h.escape(section_title)}</h2>{section}")
    builder.page(f"{base}/index.html", h.page(obj, "".join(body), 2, crumbs))

    for stage, stage_entries in by_stage.items():
        ordered = _newest_first(stage_entries)
        body = [
            f'<p>{h.link(f"../../stages/{slug(stage)}.html", "All objects at this stage →")}</p>',
            h.table(_RESULT_HEADERS, (_result_row(e, "../../") for e in ordered)),
            "<h2>Images</h2>",
            h.figure_grid(
                (
                    (
                        f"../../results/{e.id}/image/{image}"
                        if (image := hook.contact_image(stage, e.images))
                        else None
                    ),
                    f"{h.state(e.record.state)} {h.escape(e.variant)} "
                    f'<span class="muted">{h.escape(e.date)}</span>',
                    f"../../results/{e.id}/index.html",
                )
                for e in ordered
            ),
        ]
        builder.page(
            f"{base}/{slug(stage)}.html",
            h.page(
                f"{obj} · {stage}",
                "".join(body),
                2,
                crumbs + [("index.html", obj)],
            ),
        )


def _summary_text(dist: Path, entry: _Entry) -> Optional[str]:
    """
    The result's copied ``samples_summary.json``, read back from the site (so a kept
    result works too); ``None`` when there is none.
    """
    if "samples_summary.json" not in entry.files:
        return None
    try:
        return (dist / "results" / entry.id / "samples_summary.json").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return None


def _contact_sheet(builder: _Builder, hook: SiteHook, stage: str, by_object):
    """
    The stage's fit gallery: per object (in natural order) its latest finished
    result's contact image beside its median and 3σ parameter table.
    """
    rows = []
    for obj in sorted(by_object, key=_natural):
        entry = _latest_finished([e for e in by_object[obj] if e.stage == stage])
        if entry is None:
            continue
        image = hook.contact_image(stage, entry.images)
        result_href = f"../results/{entry.id}/index.html"
        try:
            side = h.sigma_table(
                _summary_text(builder.dist, entry), hook.gallery_max_parameters, result_href
            )
        except Exception as exception:  # never let one summary break the build
            logger.warning(f"site: cannot tabulate the summary of {entry.id}: {exception}")
            side = None
        if side is None:
            side = (
                f"<p>{h.state(entry.record.state, entry.record.reason)}</p>"
                '<p class="muted">No samples summary.</p>'
            )
        rows.append(
            (
                f"../results/{entry.id}/image/{image}" if image else None,
                f"{h.link(f'../objects/{slug(obj)}/{slug(stage)}.html', obj)} "
                f"{h.state(entry.record.state)}",
                result_href,
                side,
            )
        )
    builder.page(
        f"stages/{slug(stage)}.html",
        h.page(stage, h.gallery(rows), 1, [("../index.html", "project")]),
    )


def _figure(source: str, root: Path) -> Tuple[Optional[Path], str]:
    """
    The file a ``figure:`` path names, if it may be copied; else ``None`` and why not.
    """
    path = Path(source)
    if not path.is_absolute():
        path = root / path
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        return None, "not found"
    if not resolved.is_relative_to(root.resolve()):
        return None, "not allowed: outside the project root"
    if resolved.suffix.lower() != ".png":
        return None, "not allowed: only PNG figures are copied"
    if not resolved.is_file():
        return None, "not found"
    if resolved.stat().st_size > FIGURE_MAX_BYTES:
        return None, f"not allowed: larger than {FIGURE_MAX_BYTES // 1024**2} MB"
    return resolved, ""


def _finding_page(
    builder: _Builder, finding: Finding, entries: List[_Entry], stages: List[str], root: Path
):
    page_slug = slug(finding.stem)
    by_id = {entry.id: entry for entry in entries}
    identifiers = Counter(e.record.identifier for e in entries if e.record.identifier)
    for entry in entries:
        if entry.record.identifier and identifiers[entry.record.identifier] == 1:
            by_id.setdefault(entry.record.identifier, entry)

    items, figures, names = [], [], set()
    for kind, value in finding.evidence:
        def missing(why: str, value=value) -> str:
            return f'<code>{h.escape(value)}</code> <span class="muted">({h.escape(why)})</span>'

        if kind == "result":
            entry = by_id.get(value)
            if entry is None:
                items.append(f"result {missing('not found')}")
                continue
            items.append(
                f"result {h.link(f'../results/{entry.id}/index.html', value)} "
                f"{h.state(entry.record.state)} "
                f'<span class="muted">{h.escape(entry.object)} · {h.escape(entry.stage)}</span>'
            )
        elif kind == "stage":
            if value not in stages:
                items.append(f"stage {missing('not found')}")
                continue
            items.append(f"stage {h.link(f'../stages/{slug(value)}.html', value)}")
        else:
            path, why = _figure(value, root)
            if Path(value).is_absolute():
                # A figure named by an absolute path is shown relative to the project
                # root, or by its file name alone: never as a local path.
                try:
                    value = Path(value).relative_to(root).as_posix()
                except ValueError:
                    value = Path(value).name
            if path is None:
                items.append(f"figure {missing(why, value)}")
                continue
            name = _image_name(path.name)
            if name in names:
                name = f"{len(names)}-{name}"
            names.add(name)
            target = builder.dist / "findings" / page_slug / name
            write_if_changed(target, path.read_bytes())
            builder.pages.add(target)
            href = f"{page_slug}/{name}"
            figures.append((href, h.escape(value), href))
            items.append(f"figure {h.link(href, value)}")

    rows = [("status", h.finding_status(finding.status, finding.drafted_by, finding.confirmed))]
    rows.append(("date", h.escape(finding.date)))
    rows.append(("drafted by", h.escape(finding.drafted_by)))
    if finding.changed:
        rows.append(("changed", h.escape(finding.changed)))
    body = [h.fields(rows)]
    body += [f"<p>{h.escape(paragraph)}</p>" for paragraph in finding.paragraphs]
    body.append("<h2>Evidence</h2>")
    if items:
        body.append("<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>")
    else:
        body.append('<p class="muted">None given.</p>')
    if figures:
        body.append("<h2>Figures</h2>")
        body.append(h.figure_grid(figures))
    builder.page(
        f"findings/{page_slug}.html",
        h.page(
            finding.claim,
            "".join(body),
            1,
            [("../index.html", "project")],
            footer=f"From <code>{h.escape(finding.name)}</code>.",
        ),
    )


_RANK = {"confirmed": 0, "draft": 1, "retracted": 2}


def _timeline(findings: List[Finding], feed: List[Dict], problems) -> str:
    """
    The project page's timeline: findings and the latest build notes, newest first.
    """
    items = []
    for finding in sorted(findings, key=lambda f: (_RANK.get(f.status, 3), f.stem)):
        claim = h.escape(finding.claim)
        if finding.status == "retracted":
            claim = f"<s>{claim}</s>"
        items.append(
            (
                finding.date,
                f'<li class="finding"><span class="date">{h.escape(finding.date)}</span>'
                f'<a href="findings/{h.escape(slug(finding.stem))}.html">{claim}</a> '
                f"{h.finding_status(finding.status, finding.drafted_by, finding.confirmed)}</li>",
            )
        )
    notes = sorted(
        (entry for entry in feed if entry.get("date")),
        key=lambda entry: str(entry.get("built") or ""),
        reverse=True,
    )[:FEED_SHOWN]
    for entry in notes:
        items.append(
            (
                str(entry["date"]),
                f'<li class="note"><span class="date">{h.escape(entry["date"])}</span>'
                f'<span class="tag">build note</span>{h.escape(entry.get("summary"))}</li>',
            )
        )
    items.sort(key=lambda item: item[0], reverse=True)
    body = ["<h2>Timeline</h2>"]
    if items:
        body.append(f'<ul class="timeline">{"".join(html for _, html in items)}</ul>')
    else:
        body.append('<p class="muted">Nothing yet.</p>')
    if problems:
        listed = "; ".join(
            f"<code>{h.escape(name)}</code> ({h.escape(reason)})" for name, reason in problems
        )
        body.append(f'<p class="muted small">Findings not shown: {listed}.</p>')
    return "".join(body)


def _project_page(
    builder, title, index, digest, records, entries, by_object, stages, completeness, new,
    built, timeline,
):
    counts = {k: v for k, v in index.counts(records).items() if v}
    body = [
        timeline,
        f"<p>{len(entries)} results of {len(by_object)} objects.</p>",
        h.stats(counts),
    ]

    if completeness is not None:
        by_path = {entry.record.output_path: entry for entry in entries}
        body.append(f"<h2>Completeness: {h.escape(completeness.name)}</h2>")
        body.append(h.stats(completeness.counts()))
        rows = []
        for gap in completeness.gaps():
            entry = by_path.get(gap["output_path"])
            rows.append(
                [
                    h.escape(gap["dataset"]),
                    h.escape(gap["search"]),
                    h.escape(gap["product"]),
                    h.state(gap["status"]),
                    h.escape(gap["reason"]),
                    h.link(f"results/{entry.id}/index.html", "result") if entry else "",
                ]
            )
        body.append(h.table(["dataset", "search", "product", "status", "reason", ""], rows))

    body.append("<h2>Objects</h2>")
    rows = []
    for obj in sorted(by_object):
        obj_entries = by_object[obj]
        dates = [e.date for e in obj_entries if e.date]
        rows.append(
            [
                h.link(f"objects/{slug(obj)}/index.html", obj),
                _status_summary(obj_entries),
                h.escape(
                    "; ".join(
                        sorted(
                            {
                                f"{e.stage}: {e.record.reason}"
                                for e in obj_entries
                                if e.record.reason and e.record.state not in _FINISHED
                            }
                        )
                    )
                ),
                h.escape(max(dates) if dates else ""),
            ]
        )
    body.append(h.table(["object", "status", "problems", "latest"], rows))

    body.append("<h2>Stages</h2>")
    by_stage = defaultdict(list)
    for entry in entries:
        by_stage[entry.stage].append(entry)
    items = []
    for stage in stages:
        dates = [e.date for e in by_stage[stage] if e.date]
        items.append(
            f"<li>{h.link(f'stages/{slug(stage)}.html', stage)} "
            f'<span class="muted">{len(by_stage[stage])} results · first '
            f"{h.escape(min(dates) if dates else '-')}</span></li>"
        )
    body.append(f'<ol class="stages">{"".join(items)}</ol>')
    rows = []
    for obj in sorted(by_object):
        row = [h.link(f"objects/{slug(obj)}/index.html", obj)]
        for stage in stages:
            entry = _latest_finished([e for e in by_object[obj] if e.stage == stage])
            if entry is None:
                row.append('<span class="muted">-</span>')
                continue
            state = entry.record.state
            row.append(
                f'<a class="state {h.STATE_CLASS.get(state, "")}" '
                f'href="{h.escape(f"objects/{slug(obj)}/{slug(stage)}.html")}">'
                f"{h.escape(state)}</a>"
            )
        rows.append(row)
    body.append(h.table(["object"] + list(stages), rows))

    body.append("<h2>New since last build</h2>")
    if new is None:
        body.append('<p class="muted">First build.</p>')
    else:
        body.append(
            h.table(
                ["object", "stage"] + _RESULT_HEADERS,
                (_result_row(entry, "", with_object=True) for entry in new),
            )
        )

    manifest = index.manifest() or {}
    footer = (
        f"Built {h.escape(built)} by autofit {h.escape(_autofit_version())} from the "
        f"index updated {h.escape(manifest.get('updated'))} "
        f"(<code>{h.escape(digest[:12])}</code>)."
    )
    builder.page("index.html", h.page(title, "".join(body), 0, footer=footer))
