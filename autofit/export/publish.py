"""
``publish``: bring a results site up to date and hand it to an upload command, in one
call a batch script (or a campaign's ``kind: publish`` stage) can run after a modelling
stage, so no agent has to be asked after a run.

``publish(roots, index_dir, dist, upload="...")``:

1. updates the results index of ``roots`` (``autofit.results.ResultsIndex``);
2. rebuilds the static site into ``dist`` (``autofit.export.site``, incremental, with
   the project's findings when ``findings`` is given; the build appends to the dated
   feed ``<site>.feed.jsonl`` beside ``dist`` when results are new or changed);
3. runs ``upload``, if given: the string is split with ``shlex`` (no shell), ``{site}``
   and ``{index}`` in each argument are replaced by the site and index folders, and it
   runs with a timeout and its output captured;
4. writes a publish record, ``<site>.publish.json`` (atomically), and appends it as
   one line to ``<site>.publish.jsonl``, both beside ``dist`` in its parent folder, so
   they are never uploaded with the site and two sites never share a record.

The record holds the start and end times, the duration of each step, the index counts,
the site report, the upload's return code and the last ~2 KB of its output, and the
outcome: ``ok``, ``upload_failed``, ``upload_timeout`` or ``error`` (with a message).
Credentials belong in the upload command's environment, never in its arguments; the
record never holds environment variables, and of the command only its program name.
"""
import json
import logging
import os
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional, Union

from autofit.tools.util import open_atomic

logger = logging.getLogger(__name__)

SCHEMA = 1
RECORD = "publish.json"
HISTORY = "publish.jsonl"
OUTPUT_TAIL = 2048

OK = "ok"
UPLOAD_FAILED = "upload_failed"
UPLOAD_TIMEOUT = "upload_timeout"
ERROR = "error"

PathLike = Union[str, os.PathLike]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class PublishReport:
    dist: Path
    started: str
    finished: Optional[str] = None
    outcome: str = ERROR
    message: Optional[str] = None
    durations: Dict[str, float] = field(default_factory=dict)
    index_counts: Optional[Dict[str, int]] = None
    site: Optional[object] = None
    """The ``SiteReport`` of the site build (``None`` if it did not run)."""
    upload_program: Optional[str] = None
    upload_returncode: Optional[int] = None
    upload_output: Optional[str] = None
    record_path: Optional[Path] = None

    @property
    def ok(self) -> bool:
        return self.outcome == OK

    def site_dict(self) -> Optional[Dict]:
        if self.site is None:
            return None
        return {
            "results": len(self.site.written) + len(self.site.kept),
            "written": len(self.site.written),
            "kept": len(self.site.kept),
            "removed": len(self.site.removed),
            "pages_written": self.site.pages_written,
            "pages_unchanged": self.site.pages_unchanged,
            "bytes": self.site.bytes,
            "findings": self.site.findings,
            "drafts": self.site.drafts,
            "problems": len(self.site.problems),
        }

    def to_dict(self) -> Dict:
        return {
            "schema": SCHEMA,
            "started": self.started,
            "finished": self.finished,
            "outcome": self.outcome,
            "message": self.message,
            "site": str(self.dist),
            "durations_s": self.durations,
            "index": self.index_counts,
            "site_report": self.site_dict(),
            "upload": None
            if self.upload_program is None
            else {
                "program": self.upload_program,
                "returncode": self.upload_returncode,
                "output_tail": self.upload_output,
            },
        }

    def __str__(self):
        line = f"publish {self.dist}: {self.outcome}"
        site = self.site_dict()
        if site is not None:
            line += f" ({site['results']} results, {site['bytes'] / 1024 ** 2:.1f} MB)"
        if self.message:
            line += f" — {self.message}"
        return line


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _tail(text: str) -> str:
    return text[-OUTPUT_TAIL:]


def upload_arguments(upload: str, site: PathLike, index: PathLike):
    """
    The argument list of ``upload``: ``shlex``-split, with ``{site}`` and ``{index}``
    replaced in every argument (nothing else is interpreted).
    """
    return [
        argument.replace("{site}", str(site)).replace("{index}", str(index))
        for argument in shlex.split(upload)
    ]


def _run_upload(report: PublishReport, upload: str, site: Path, index: Path, timeout_s):
    arguments = upload_arguments(upload, site, index)
    if not arguments:
        raise ValueError("The upload command is empty.")
    report.upload_program = Path(arguments[0]).name
    try:
        completed = subprocess.run(
            arguments,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exception:
        report.outcome = UPLOAD_TIMEOUT
        report.message = f"upload did not finish within {timeout_s} s"
        report.upload_output = _tail(_text(exception.output))
        return
    except OSError as exception:
        report.outcome = UPLOAD_FAILED
        report.message = f"upload could not start: {exception}"
        return
    report.upload_returncode = completed.returncode
    report.upload_output = _tail(_text(completed.stdout))
    if completed.returncode == 0:
        report.outcome = OK
    else:
        report.outcome = UPLOAD_FAILED
        report.message = f"upload exited {completed.returncode}"


def record_paths(dist: PathLike):
    """
    The record and history of the site at ``dist``: ``<site name>.publish.json`` and
    ``<site name>.publish.jsonl`` beside it, so two sites sharing a parent folder
    never overwrite each other's record.
    """
    dist = Path(dist).absolute()
    return (
        dist.parent / f"{dist.name}.{RECORD}",
        dist.parent / f"{dist.name}.{HISTORY}",
    )


def _write_record(report: PublishReport):
    record, history = record_paths(report.dist)
    record.parent.mkdir(parents=True, exist_ok=True)
    document = report.to_dict()
    report.record_path = record
    with open_atomic(record, "w") as f:
        json.dump(document, f, indent=1)
    with open(history, "a") as f:
        f.write(json.dumps(document) + "\n")


def read_record(dist: PathLike) -> Optional[Dict]:
    """
    The last publish record of the site at ``dist`` (``None`` if there is none).
    """
    path = record_paths(dist)[0]
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def publish(
    roots: Union[PathLike, Iterable[PathLike]],
    index_dir: PathLike,
    dist: PathLike,
    library=None,
    hook=None,
    title: Optional[str] = None,
    upload: Optional[str] = None,
    timeout_s: float = 3600,
    findings: Optional[PathLike] = None,
    project_root: Optional[PathLike] = None,
) -> PublishReport:
    """
    Update the index of ``roots``, rebuild the site into ``dist``, run ``upload`` and
    write the publish record (see the module docstring).

    Parameters
    ----------
    roots
        One or more directories holding results (a fit's ``output/``).
    index_dir
        The results index folder (created or updated).
    dist
        The site folder; the record goes next to it, in its parent.
    library, hook, title, findings, project_root
        Passed to ``autofit.export.site``.
    upload
        A command such as ``"rclone copy {site} remote:bucket/project/site"``; run without a shell.
    timeout_s
        How long the upload may take.

    Returns
    -------
    The report; a failure never raises, it is the report's ``outcome`` (and is
    recorded).
    """
    from autofit.export.site import site as build_site
    from autofit.results.index import ResultsIndex

    if isinstance(roots, (str, os.PathLike)):
        roots = [roots]
    roots = [Path(root) for root in roots]
    index_dir = Path(index_dir).absolute()
    dist = Path(dist).absolute()
    report = PublishReport(dist=dist, started=_now())

    step = "index"
    try:
        started = time.monotonic()
        report.index_counts = ResultsIndex(roots, index_dir=index_dir).update()
        report.durations["index"] = round(time.monotonic() - started, 3)

        step = "site"
        started = time.monotonic()
        report.site = build_site(
            index_dir,
            dist,
            library=library,
            title=title,
            hook=hook,
            findings=findings,
            project_root=project_root,
        )
        report.durations["site"] = round(time.monotonic() - started, 3)

        step = "upload"
        if upload:
            started = time.monotonic()
            try:
                _run_upload(report, upload, dist, index_dir, timeout_s)
            finally:
                report.durations["upload"] = round(time.monotonic() - started, 3)
        else:
            report.outcome = OK
    except Exception as exception:
        report.outcome = ERROR
        report.message = f"{step}: {type(exception).__name__}: {exception}"
        logger.exception(f"publish failed at {step}")

    report.finished = _now()
    try:
        _write_record(report)
    except OSError as exception:
        logger.error(f"Could not write the publish record: {exception}")
        if report.outcome == OK:
            report.outcome = ERROR
            report.message = f"record: {exception}"
    return report


def exit_code(report: PublishReport) -> int:
    """
    ``0`` ok, ``1`` the upload failed or timed out, ``2`` any other error.
    """
    if report.outcome == OK:
        return 0
    if report.outcome in (UPLOAD_FAILED, UPLOAD_TIMEOUT):
        return 1
    return 2
