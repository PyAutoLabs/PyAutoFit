"""
Findings and the dated feed of a results site (``autofit.export.site``).

**Findings** are one small markdown file each, ``<findings dir>/YYYY-MM-DD-<slug>.md``
(a project keeps them in ``wiki/project/findings/``), drafts and confirmed alike::

    ---
    date: 2026-12-09            # required, ISO date
    claim: One sentence.        # required
    status: draft               # required: draft | confirmed | retracted
    drafted_by: agent           # required: agent | human
    confirmed: 2026-12-10       # required iff status is confirmed (a draft has none)
    evidence:                   # optional list; each item one of
      - result: 0bc8292277490b0f7628409e11387993   # a result identifier or site id
      - stage: subhalo[none]                        # a pipeline stage
      - figure: results/figures/compare.png         # a PNG under the project root
    changed: One sentence on what it changed.       # optional
    ---
    A short free-text body; paragraphs separated by blank lines.

Only ``*.md`` files whose name starts with a date (``YYYY-MM-DD``) are read;
``README.md`` and names beginning with ``_`` (templates) are ignored. A file that does
not parse, misses a required field, has an unknown field, or claims ``confirmed``
without a confirmed date is a *problem*: reported with its reason, never rendered as a
finding. Agents may draft findings; only the human confirms one.

**The feed** is ``<site>.feed.jsonl`` beside the site folder (like the publish record,
so a fresh rebuild of the site keeps it and it is never uploaded with it). Each build
compares the previous ``site.json`` with the new one and, when any result is new or
changed state, appends one factual line — per stage, how many, grouped by the new
state (``failed`` by its reason), and the completeness when a library is given. A build
that sees nothing new appends nothing; the first build records the initial state.
"""
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date as Date
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import yaml

PathLike = Union[str, os.PathLike]

FEED = "feed.jsonl"
STATUSES = ("draft", "confirmed", "retracted")
AUTHORS = ("agent", "human")
EVIDENCE_KINDS = ("result", "stage", "figure")
REQUIRED = ("date", "claim", "status", "drafted_by")
FIELDS = set(REQUIRED) | {"confirmed", "evidence", "changed"}

_DATED = re.compile(r"^\d{4}-\d{2}-\d{2}.*\.md$")


@dataclass
class Finding:
    name: str
    """The file name."""
    stem: str
    """The file name without ``.md``; the site slugs it for the page name."""
    date: str
    claim: str
    status: str
    drafted_by: str
    confirmed: Optional[str] = None
    evidence: List[Tuple[str, str]] = field(default_factory=list)
    """``(kind, value)`` pairs, kind one of ``result``, ``stage``, ``figure``."""
    changed: Optional[str] = None
    body: str = ""

    @property
    def paragraphs(self) -> List[str]:
        return [part.strip() for part in re.split(r"\n\s*\n", self.body) if part.strip()]

    @property
    def is_draft(self) -> bool:
        return self.status == "draft"


class FindingError(ValueError):
    pass


def _iso_date(value, key: str) -> str:
    if isinstance(value, Date):
        return value.isoformat()
    if isinstance(value, str):
        try:
            return Date.fromisoformat(value.strip()).isoformat()
        except ValueError:
            pass
    raise FindingError(f"{key}: not an ISO date (YYYY-MM-DD): {value!r}")


def _text(header: Dict, key: str, required: bool = False) -> Optional[str]:
    value = header.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise FindingError(f"{key}: required")
        return None
    if not isinstance(value, str):
        raise FindingError(f"{key}: must be text")
    return value.strip()


def _split(text: str) -> Tuple[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise FindingError("no YAML header (the file must start with a '---' line)")
    for number, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return "\n".join(lines[1:number]), "\n".join(lines[number + 1 :])
    raise FindingError("the YAML header is not closed by a '---' line")


def parse_finding(path: Path) -> Finding:
    """
    The finding in the file at ``path``; raises ``FindingError`` when it is malformed.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exception:
        # strerror, not str(): the latter names the absolute path, and problems are
        # shown on the published timeline.
        raise FindingError(f"unreadable: {exception.strerror or type(exception).__name__}")
    except UnicodeDecodeError as exception:
        raise FindingError(f"unreadable: {exception}")
    header_text, body = _split(text)
    try:
        header = yaml.safe_load(header_text)
    except yaml.YAMLError as exception:
        raise FindingError(f"bad YAML: {str(exception).splitlines()[0]}")
    if not isinstance(header, dict):
        raise FindingError("the YAML header is not a mapping")
    unknown = set(header) - FIELDS
    if unknown:
        raise FindingError(f"unknown keys {sorted(map(str, unknown))}")
    if header.get("date") is None:
        raise FindingError("date: required")
    date = _iso_date(header["date"], "date")
    claim = _text(header, "claim", required=True)
    status = _text(header, "status", required=True)
    if status not in STATUSES:
        raise FindingError(f"status: {status!r} is not one of {', '.join(STATUSES)}")
    drafted_by = _text(header, "drafted_by", required=True)
    if drafted_by not in AUTHORS:
        raise FindingError(f"drafted_by: {drafted_by!r} is not one of {', '.join(AUTHORS)}")
    confirmed = None
    if header.get("confirmed") is not None:
        confirmed = _iso_date(header["confirmed"], "confirmed")
    if status == "confirmed" and confirmed is None:
        raise FindingError("confirmed: required when status is confirmed")
    if status == "draft" and confirmed is not None:
        raise FindingError("confirmed: a draft has no confirmed date")

    evidence = []
    items = header.get("evidence")
    if items is not None:
        if not isinstance(items, list):
            raise FindingError("evidence: must be a list")
        for item in items:
            if (
                not isinstance(item, dict)
                or len(item) != 1
                or next(iter(item)) not in EVIDENCE_KINDS
            ):
                raise FindingError(
                    f"evidence: each item is one of {', '.join(EVIDENCE_KINDS)}: {item!r}"
                )
            kind, value = next(iter(item.items()))
            if value is None or isinstance(value, (bool, dict, list)) or not str(value).strip():
                raise FindingError(f"evidence: {kind} needs a value")
            evidence.append((kind, str(value).strip()))

    return Finding(
        name=path.name,
        stem=path.name[: -len(".md")],
        date=date,
        claim=claim,
        status=status,
        drafted_by=drafted_by,
        confirmed=confirmed,
        evidence=evidence,
        changed=_text(header, "changed"),
        body=body.strip(),
    )


def load_findings(directory: PathLike) -> Tuple[List[Finding], List[Tuple[str, str]]]:
    """
    Every finding in ``directory`` and every problem, as ``(file name, reason)``.
    A missing folder holds none.
    """
    directory = Path(directory)
    findings, problems = [], []
    if not directory.is_dir():
        return findings, problems
    for path in sorted(directory.iterdir()):
        if (
            not path.is_file()
            or path.name.startswith("_")
            or path.name == "README.md"
            or not _DATED.match(path.name)
        ):
            continue
        try:
            findings.append(parse_finding(path))
        except FindingError as exception:
            problems.append((path.name, str(exception)))
    return findings, problems


def default_project_root(findings: PathLike) -> Path:
    """
    The folder figure paths resolve against when none is given: the parent of the
    nearest ``wiki`` folder above the findings folder (``<project>/wiki/project/
    findings`` → ``<project>``), else the findings folder's parent.
    """
    findings = Path(findings).absolute()
    for parent in findings.parents:
        if parent.name == "wiki":
            return parent.parent
    return findings.parent


# The dated feed.


def feed_path(dist: PathLike) -> Path:
    """
    ``<site name>.feed.jsonl`` beside the site at ``dist``.
    """
    dist = Path(dist).absolute()
    return dist.parent / f"{dist.name}.{FEED}"


def read_feed(dist: PathLike) -> List[Dict]:
    """
    The feed entries of the site at ``dist``, oldest first; unreadable lines skipped.
    """
    try:
        lines = feed_path(dist).read_text().splitlines()
    except OSError:
        return []
    entries = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def append_feed(dist: PathLike, entry: Dict):
    """
    Append ``entry`` as one line, in a single write to a file opened for appending,
    so a reader never sees half an entry.
    """
    path = feed_path(dist)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(entry) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(descriptor, data)
    finally:
        os.close(descriptor)


def _label(result: Dict) -> str:
    state = result.get("state") or "unknown"
    if state == "failed" and result.get("reason"):
        return f"{state} ({result['reason']})"
    return str(state)


def _counts_text(counts: Dict[str, int]) -> str:
    return ", ".join(f"{count} {label}" for label, count in counts.items())


def _ordered(counter: Counter) -> Dict[str, int]:
    return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))


def feed_entry(
    previous: Optional[Dict], current: Dict, built: str, completeness=None
) -> Optional[Dict]:
    """
    The feed entry of a build: ``current`` is the new ``site.json`` document,
    ``previous`` the one before it (``None`` on the first build). ``None`` when no
    result is new or changed state.
    """
    results = current.get("results") or {}
    entry = {"date": built[:10], "built": built}
    if previous is None:
        counts = _ordered(Counter(_label(result) for result in results.values()))
        summary = f"first build: {len(results)} results"
        if counts:
            summary += f" — {_counts_text(counts)}"
        entry["counts"] = {"all": counts}
    else:
        before = previous.get("results") or {}
        by_stage = defaultdict(Counter)
        changed = 0
        for key, result in results.items():
            old = before.get(key)
            if old is not None and old.get("state") == result.get("state"):
                continue
            by_stage[str(result.get("stage"))][_label(result)] += 1
            changed += 1
        if not changed:
            return None
        counts = {stage: _ordered(by_stage[stage]) for stage in sorted(by_stage)}
        summary = f"{changed} new or changed: " + "; ".join(
            f"{stage} {_counts_text(stage_counts)}" for stage, stage_counts in counts.items()
        )
        entry["counts"] = counts
    if completeness is not None:
        numbers = completeness.counts()
        summary += f"; completeness {numbers['done']}/{numbers['expected']}"
        entry["completeness"] = {"done": numbers["done"], "expected": numbers["expected"]}
    entry["summary"] = summary
    return entry
