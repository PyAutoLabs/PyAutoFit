"""
The live collector: one pass over a campaign's scheduler accounting and status records,
reduced to the digest.

- **Jobs** come from the campaign's job ledger (``submit``), queried in one call.
- **Status records** (``<output_path>.status.json``, hpc-campaign phase 1) under each
  stage's status root (its own ``status_root``, else the campaign's) are joined to that
  stage's tasks by the scheduler job and task ids the fit recorded for itself.
- **State**: the scheduler decides what a fit cannot say for itself (``timeout``,
  ``oom``, ``node_fail``, ``cancelled``); otherwise the status record's state and
  failure class win over a bare exit code, and a task with neither is classified
  from accounting alone.
- **Success**: a completed task of a stage with a ``success`` check counts as done only
  if ``zip_complete`` names exactly one zip and it holds ``.completed`` and every listed
  member; a fail keeps its reason (``success_detail``).
- **Unsubmitted** manifest objects of a submitted stage are reported as ``unsubmitted``.
- **Publish stages** (``kind: publish``) are not modelling: their jobs are left out of
  the outcomes, failure lists and proposals; the digest instead carries each publish
  stage's last publish record (``autofit.export.publish``).

``collect`` writes the digest files into ``<project_root>/campaign/<name>/`` and returns
the digest; it never submits, updates or cancels anything.
"""
import glob
import json
import logging
import os
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from autofit.campaign.digest import TaskOutcome, build_digest, write_digest
from autofit.campaign.proposals import propose_updates
from autofit.campaign.scheduler.base import TaskRecord
from autofit.campaign.scheduler.sacct import latest_per_task
from autofit.campaign.spec import PUBLISH
from autofit.campaign.submit import ledger_indices, read_ledger
from autofit.non_linear.status.states import Product, RunState
from autofit.tools.util import DAMAGED_ZIP_ERRORS

logger = logging.getLogger(__name__)

SCHEDULER_DECIDES = {str(RunState.TIMEOUT), str(RunState.OOM), str(RunState.NODE_FAIL), "cancelled", "preempted"}

StatusIndex = Dict[Tuple[str, Optional[int]], Dict]


def scan_status(root) -> StatusIndex:
    """
    Every status record under ``root``, keyed by the ``(job_id, task_id)`` the fit
    recorded; the newest record wins when a task wrote more than one.
    """
    index: StatusIndex = {}
    root = Path(root)
    if not root.exists():
        return index
    suffix = str(Product.STATUS)
    for directory, _, files in os.walk(root):
        for name in files:
            if not name.endswith(suffix):
                continue
            path = Path(directory) / name
            try:
                document = json.loads(path.read_text())
            except (OSError, ValueError):
                logger.warning(f"Unreadable status record {path}.")
                continue
            job = document.get("job") or {}
            job_id = job.get("job_id")
            if job_id is None:
                continue
            task_id = job.get("task_id")
            key = (str(job_id), None if task_id is None else int(task_id))
            current = index.get(key)
            if current is None or (document.get("updated") or "") >= (current.get("updated") or ""):
                document["_path"] = str(path)
                index[key] = document
    return index


def merge_state(record: TaskRecord, status: Optional[Dict]) -> Tuple[str, Optional[str]]:
    """
    ``(state, failure_class)`` of a task from its accounting record and status record.
    """
    scheduler_state = str(record.state)
    if scheduler_state in SCHEDULER_DECIDES:
        return scheduler_state, None
    if status is not None and status.get("state"):
        state = status["state"]
        if state == str(RunState.SKIPPED):
            return str(RunState.COMPLETED), None
        if state == str(RunState.TIMEOUT_PENDING) and scheduler_state in ("completed", "failed"):
            # Signalled before the limit and then ended by it, or stopped.
            return str(RunState.TIMEOUT), None
        if state in (str(RunState.RUNNING), str(RunState.PENDING)) and scheduler_state in ("completed", "failed"):
            # The process ended without a final status write (killed hard).
            return scheduler_state, None if scheduler_state == "completed" else "unrecorded"
        if state == str(RunState.TIMEOUT_PENDING):
            return str(RunState.RUNNING), None
        return state, status.get("failure_class")
    if scheduler_state == str(RunState.FAILED):
        return scheduler_state, "unrecorded"
    return scheduler_state, None


GLOB_CHARACTERS = set("*?[")


def zip_candidates(path: Path, pattern: bool = False) -> List[Path]:
    """
    The zips a filled-in ``zip_complete`` names:

    - with ``pattern``, ``path`` is a glob (``**`` crosses directories) and this is
      every file it matches;
    - a path ending ``.zip`` is that file;
    - otherwise ``<path>.zip``, when it exists (the fixed-path form);
    - otherwise a directory is every ``*.zip`` directly in it.
    """
    if pattern:
        return sorted(
            Path(match) for match in glob.glob(str(path), recursive=True) if Path(match).is_file()
        )
    if path.suffix == ".zip":
        return [path] if path.is_file() else []
    fixed = Path(f"{path}{Product.ZIP}")
    if fixed.is_file():
        return [fixed]
    if path.is_dir():
        return sorted(p for p in path.glob("*.zip") if p.is_file())
    return []


def resolve_zip_complete(campaign, zip_complete: str, index: int) -> Tuple[Path, List[Path]]:
    """
    ``(path, matches)``: ``zip_complete`` filled from manifest line ``index`` (relative
    to the project root) and the zips it names (``zip_candidates``).

    A template with glob characters is a glob; the project root and the field values
    are escaped, so a ``[`` in a tile name or a path is matched literally. Raises
    ``KeyError``, ``IndexError`` or ``ValueError`` for a template that cannot be filled.
    """
    fields = campaign.fields(index)
    if not GLOB_CHARACTERS & set(zip_complete):
        path = campaign.path(zip_complete.format(**fields))
        return path, zip_candidates(path)
    filled = Path(zip_complete.format(**{key: glob.escape(str(value)) for key, value in fields.items()}))
    if not filled.is_absolute():
        filled = Path(glob.escape(str(campaign.project_root))) / filled
    return filled, zip_candidates(filled, pattern=True)


def check_success(campaign, stage, index: int) -> Tuple[Optional[bool], Optional[str]]:
    """
    Whether task ``index`` of ``stage`` passes the stage's ``success`` check, and why
    not: ``(None, None)`` when the stage declares none, ``(True, None)`` on a pass,
    ``(False, reason)`` on a fail.

    The check passes only when ``zip_complete`` names exactly one zip (see
    ``resolve_zip_complete``) and that zip holds ``.completed`` and every ``members``
    entry. No match, more than one match, an unreadable zip or a missing member fails,
    with a reason naming the match count or the missing member.
    """
    success = stage.success
    if not success.zip_complete:
        return None, None
    try:
        path, matches = resolve_zip_complete(campaign, success.zip_complete, index)
    except (KeyError, IndexError, ValueError) as exception:
        return False, f"bad zip_complete template {success.zip_complete!r}: {exception!r}"
    if len(matches) != 1:
        return False, f"{len(matches)} zips match {path}"
    zip_path = matches[0]
    try:
        with zipfile.ZipFile(zip_path) as f:
            names = set(f.namelist())
    except (OSError, *DAMAGED_ZIP_ERRORS):
        return False, f"{zip_path} unreadable"
    for member in [str(Product.COMPLETED), *success.members]:
        if member not in names:
            return False, f"{zip_path} lacks {member}"
    return True, None


def outcome_of(
    stage: str,
    record: TaskRecord,
    status: Optional[Dict],
    index: Optional[int],
    cpu_s_all_attempts: float,
) -> TaskOutcome:
    state, failure_class = merge_state(record, status)
    progress = (status or {}).get("progress") or {}
    outputs = (status or {}).get("outputs") or {}
    resources = (status or {}).get("resources") or {}
    max_rss = record.max_rss_mb or resources.get("peak_rss_mb")
    return TaskOutcome(
        stage=stage,
        key=record.key,
        state=state,
        index=index,
        job_id=record.job_id,
        failure_class=failure_class,
        scheduler_state=record.scheduler_state,
        elapsed_s=record.elapsed_s,
        time_limit_s=record.time_limit_s,
        cpus=record.cpus,
        req_mem_mb=record.req_mem_mb,
        max_rss_mb=max_rss,
        total_cpu_s=record.total_cpu_s,
        partition=record.partition,
        gres=record.gres,
        node=record.node,
        attempts=max(record.attempts, (status or {}).get("attempt") or 1),
        cpu_s_all_attempts=cpu_s_all_attempts,
        bytes=outputs.get("bytes"),
        fraction=progress.get("fraction"),
        start=record.start.isoformat() if record.start else None,
        end=record.end.isoformat() if record.end else None,
    )


def cpu_seconds_by_task(records: Iterable[TaskRecord]) -> Dict[str, float]:
    """
    Allocated CPU-seconds (elapsed × CPUs) of every attempt, summed per task.
    """
    totals: Dict[str, float] = {}
    for record in records:
        if record.elapsed_s and record.cpus:
            totals[record.key] = totals.get(record.key, 0.0) + record.elapsed_s * record.cpus
    return totals


def is_publish_entry(campaign, entry: Dict) -> bool:
    """
    Whether a ledger entry is a publish job (by its recorded kind, else its stage's).
    """
    if entry.get("kind"):
        return entry["kind"] == PUBLISH
    stage = campaign.stages.get(entry["stage"])
    return stage is not None and stage.is_publish


def publish_summary(campaign) -> Dict[str, Optional[Dict]]:
    """
    The last publish record of each publish stage, reduced to what the digest shows
    (``None`` for a stage that has not published yet).
    """
    from autofit.export.publish import read_record

    summary: Dict[str, Optional[Dict]] = {}
    for name, stage in campaign.stages.items():
        if not stage.is_publish:
            continue
        try:
            record = read_record(campaign.publish_settings(name)["dist"])
        except Exception as exception:
            logger.warning(f"Publish record of {name} unreadable: {exception}")
            record = None
        if record is None:
            summary[name] = None
            continue
        site = record.get("site_report") or {}
        upload = record.get("upload") or {}
        summary[name] = {
            "outcome": record.get("outcome"),
            "finished": record.get("finished"),
            "message": record.get("message"),
            "results": site.get("results"),
            "bytes": site.get("bytes"),
            "upload_returncode": upload.get("returncode"),
        }
    return summary


def status_by_stage(campaign, stages: Iterable[str]) -> Dict[str, StatusIndex]:
    """
    The status records of each stage in ``stages``, read from the stage's status root;
    each distinct root is scanned once.
    """
    scanned: Dict[str, StatusIndex] = {}
    by_stage: Dict[str, StatusIndex] = {}
    for name in stages:
        root = campaign.stage_status_root(name)
        if root not in scanned:
            scanned[root] = scan_status(campaign.path(root))
        by_stage[name] = scanned[root]
    return by_stage


def outcomes_for(campaign, scheduler, status: Optional[StatusIndex] = None) -> List[TaskOutcome]:
    """
    The outcome of every modelling task in the campaign's ledger, one per campaign index
    and stage (the newest array covering it wins), plus ``unsubmitted`` rows. Publish
    jobs are not modelling tasks and are left out.

    Each task is joined to the status records under its stage's status root
    (``Campaign.stage_status_root``); a ``status`` index passed in is used for every
    stage instead.
    """
    ledger = [entry for entry in read_ledger(campaign) if not is_publish_entry(campaign, entry)]
    stage_status = (
        status_by_stage(campaign, {entry["stage"] for entry in ledger}) if status is None else {}
    )
    entries = {str(entry["job_id"]): entry for entry in ledger}
    records = scheduler.query(list(entries))
    cpu_s = cpu_seconds_by_task(records)

    outcomes: Dict[Tuple[str, int], TaskOutcome] = {}
    order: Dict[Tuple[str, int], int] = {}
    position = {job_id: i for i, job_id in enumerate(entries)}
    for record in latest_per_task(records):
        entry = entries.get(str(record.job_id))
        if entry is None or record.task_id is None:
            continue
        index = entry["offset"] + record.task_id
        stage_name = entry["stage"]
        key = (stage_name, index)
        rank = position[str(record.job_id)]
        if key in order and order[key] > rank:
            # An older array of a task already seen from its resubmit.
            outcomes[key].attempts += record.attempts
            outcomes[key].cpu_s_all_attempts += cpu_s.get(record.key, 0.0)
            continue
        task_status = status if status is not None else stage_status[stage_name]
        outcome = outcome_of(
            stage_name,
            record,
            task_status.get((str(record.job_id), record.task_id)),
            index,
            cpu_s.get(record.key, 0.0),
        )
        previous = outcomes.get(key)
        if previous is not None:
            # A resubmit: the earlier array's attempts and CPU time count too.
            outcome.attempts += previous.attempts
            outcome.cpu_s_all_attempts += previous.cpu_s_all_attempts
        if outcome.state == str(RunState.COMPLETED) and stage_name in campaign.stages:
            outcome.success, outcome.success_detail = check_success(
                campaign, campaign.stages[stage_name], index
            )
        outcomes[key] = outcome
        order[key] = rank

    submitted: Dict[str, set] = {}
    for entry in ledger:
        submitted.setdefault(entry["stage"], set()).update(ledger_indices(entry))
    manifest = set(campaign.indices())
    for stage_name in submitted:
        for index in sorted(manifest - submitted[stage_name]):
            outcomes[(stage_name, index)] = TaskOutcome(
                stage=stage_name, key=f"-_{index}", state="unsubmitted", index=index
            )
    return [outcomes[key] for key in sorted(outcomes)]


def collect(campaign, scheduler, write: bool = True) -> Dict:
    """
    Collect the campaign's state into its digest (and write the digest files).
    """
    outcomes = outcomes_for(campaign, scheduler)
    site = campaign.site if campaign.site_name else None
    partitions = sorted(
        {name for stage in campaign.stages.values() for name in (stage.resources.partition or "").split(",") if name}
    )
    try:
        capacity = scheduler.capacity(partitions or None)
    except Exception as exception:
        logger.warning(f"Capacity snapshot failed: {exception}")
        capacity = None
    publish = publish_summary(campaign)
    digest = build_digest(
        str(campaign.name),
        outcomes,
        site=site,
        capacity=capacity,
        extra={"publish": publish} if publish else None,
    )
    for name, stage_digest in digest["stages"].items():
        if name in campaign.stages and not campaign.stages[name].is_publish:
            updates = propose_updates(
                [o for o in outcomes if o.stage == name], stage_digest, campaign.stages[name], site=site
            )
            if updates:
                stage_digest["update_pending"] = updates
    if write:
        write_digest(campaign.directory, digest, outcomes)
    return digest
