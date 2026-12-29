"""
Submitting a campaign: one array per stage per manifest chunk, chained chunk by chunk,
recorded in the campaign's job ledger ``<project_root>/campaign/<name>/jobs.json``.

The ledger is how the collector finds the campaign's jobs later; it is written
atomically after every successful submit, so an interrupted submit leaves a ledger that
names exactly the arrays that exist. Each entry records its stage's ``kind``.

A ``kind: publish`` stage is one single-task job per chunk (``CAMPAIGN_INDEX`` is the
chunk's offset) that waits ``afterany`` on every upstream array of that chunk, whatever
kind its ``after:`` names, so a failed fit never blocks the publish, and carries Slurm's
``singleton`` so publishes of the stage never overlap.

A fill or straggler submit can opt out of the chain (``no_dependency``), for when the
upstream array has finished, been cancelled or left Slurm's memory. It is refused unless
every output of the upstream stage passes that stage's ``success`` check.
"""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from autofit.campaign.lint import check_partitions
from autofit.campaign.scheduler.base import SubmitRequest
from autofit.campaign.spec import FIT, PUBLISH, Campaign, CampaignException
from autofit.campaign.units import array_spec, parse_array_spec
from autofit.tools.util import open_atomic

logger = logging.getLogger(__name__)

LEDGER = "jobs.json"


def ledger_path(campaign: Campaign) -> Path:
    return campaign.directory / LEDGER


def read_ledger(campaign: Campaign) -> List[Dict]:
    """
    The campaign's submitted arrays: ``{stage, kind, job_id, offset, indices,
    submitted, resources}`` per array, oldest first (empty before the first submit;
    entries written before stage kinds existed have no ``kind`` and are fits).
    """
    path = ledger_path(campaign)
    if not path.exists():
        return []
    return json.loads(path.read_text())


def _write_ledger(campaign: Campaign, entries: List[Dict]):
    path = ledger_path(campaign)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_atomic(path, "w") as f:
        json.dump(entries, f, indent=1)


def ledger_indices(entry: Dict) -> List[int]:
    return parse_array_spec(entry["indices"])[0]


def requests_for(
    campaign: Campaign,
    stages: Optional[Sequence[str]] = None,
    indices: Optional[Sequence[int]] = None,
    resources: Optional[Dict[str, object]] = None,
) -> List[SubmitRequest]:
    """
    The arrays a submit of ``stages`` (default: all, in dependency order) over
    ``indices`` (default: the whole manifest) would create, before dependencies are
    resolved.
    """
    order = campaign.order()
    names = [name for name in order if stages is None or name in stages]
    unknown = set(stages or ()) - set(order)
    if unknown:
        raise CampaignException(f"Unknown stages {sorted(unknown)}.")
    requests = []
    for name in names:
        stage = campaign.stages[name]
        for offset, chunk in campaign.chunks(indices):
            publish = stage.is_publish
            requests.append(
                SubmitRequest(
                    campaign=str(campaign.name),
                    stage=name,
                    script=stage.script,
                    offset=offset,
                    # A publish is one task per chunk: it covers the whole chunk.
                    indices=[offset] if publish else chunk,
                    resources=(resources or {}).get(name, stage.resources),
                    project_root=str(campaign.project_root),
                    manifest=str(campaign.path(campaign.manifest_path)),
                    env=dict(stage.env),
                    log_dir=campaign.log_dir,
                    cache_root=campaign.cache_root,
                    kind=PUBLISH if publish else FIT,
                    singleton=publish,
                    setup=stage.publish.get("setup") if publish else None,
                )
            )
    return requests


def check_upstream_complete(campaign: Campaign, stages: Sequence[str]):
    """
    Raise unless ``stages`` can run without a dependency on their upstream arrays.

    Every manifest object of every upstream stage, not only the tasks being submitted,
    must pass that stage's ``success`` check (``collector.check_success``). An upstream
    stage that declares no check, or that is submitted in the same call, is refused
    because its outputs cannot be known to be complete; so is a publish stage, which
    always waits on its upstream arrays.

    Raises
    ------
    CampaignException
        Naming the stage, the upstream stage and the first failing outputs.
    """
    from autofit.campaign.collector import check_success

    for name in stages:
        stage = campaign.stages[name]
        refused = f"Stage {name!r} cannot be submitted without a dependency"
        if stage.is_publish:
            raise CampaignException(
                f"{refused}: a publish stage always waits on its upstream arrays."
            )
        for upstream in stage.after:
            if upstream in stages:
                raise CampaignException(
                    f"{refused}: its upstream stage {upstream!r} is in the same submit."
                )
            if not campaign.stages[upstream].success.zip_complete:
                raise CampaignException(
                    f"{refused}: its upstream stage {upstream!r} declares no `success` "
                    f"check, so its outputs cannot be verified."
                )
            indices = campaign.indices()
            failures = []
            for index in indices:
                passed, reason = check_success(campaign, campaign.stages[upstream], index)
                if not passed:
                    failures.append(f"index {index}: {reason}")
            if failures:
                more = f"; and {len(failures) - 3} more" if len(failures) > 3 else ""
                raise CampaignException(
                    f"{refused}: {len(failures)} of {len(indices)} outputs of its upstream "
                    f"stage {upstream!r} fail the success check "
                    f"({'; '.join(failures[:3])}{more})."
                )


def submit(
    campaign: Campaign,
    scheduler,
    stages: Optional[Sequence[str]] = None,
    indices: Optional[Sequence[int]] = None,
    resources: Optional[Dict[str, object]] = None,
    dry_run: bool = False,
    no_dependency: bool = False,
) -> List[Dict]:
    """
    Submit ``stages`` over ``indices``, chaining each array to the array of its
    upstream stages that covers the same chunk (submitted now, or earlier and found
    in the ledger).

    Parameters
    ----------
    resources
        Per-stage ``Resources`` overriding the campaign's (an approved resubmit).
    dry_run
        Return the requests (with ``"script"`` holding the batch script for a Slurm
        scheduler) without submitting or writing the ledger.
    no_dependency
        Submit the arrays with no dependency on their upstream arrays (a fill or
        straggler submit after those arrays ended). Refused, before anything is
        submitted, unless every upstream output is present
        (``check_upstream_complete``); a dry run is checked too.

    Returns
    -------
    The ledger entries of the arrays submitted (or that would be).
    """
    ledger = [] if dry_run else read_ledger(campaign)
    submitted: List[Dict] = []
    # (stage, offset) -> job id, newest wins: an upstream resubmit supersedes the
    # original array for the dependency of a later downstream submit.
    jobs = {(entry["stage"], entry["offset"]): entry["job_id"] for entry in ledger}

    requests = requests_for(campaign, stages, indices, resources)
    if no_dependency:
        check_upstream_complete(
            campaign, [name for name in campaign.order() if stages is None or name in stages]
        )

    for request in requests:
        stage = campaign.stages[request.stage]
        after = {} if no_dependency else stage.after
        for upstream, kind in after.items():
            job_id = jobs.get((upstream, request.offset))
            if job_id is None:
                if dry_run:
                    job_id = f"<{upstream}@{request.offset}>"
                else:
                    raise CampaignException(
                        f"Stage {request.stage!r} chunk {request.offset} waits on "
                        f"{upstream!r}, which has no array for that chunk; submit "
                        f"{upstream!r} first."
                    )
            # A publish runs however its upstream ended: always afterany.
            request.after[str(job_id)] = "afterany" if stage.is_publish else kind

        entry = {
            "stage": request.stage,
            "kind": request.kind,
            "offset": request.offset,
            "indices": array_spec(request.indices),
            "after": dict(request.after),
            **({"singleton": True} if request.singleton else {}),
            "resources": {
                key: value
                for key, value in vars(request.resources).items()
                if value is not None
            },
        }
        if dry_run:
            from autofit.campaign.scheduler.slurm import SlurmScheduler, sbatch_script

            if isinstance(scheduler, SlurmScheduler) or scheduler is None:
                entry["script"] = sbatch_script(request)
            # A dry run never queries the cluster, so the pending-GPU count is
            # unknown: only the lint's static half can pass here.
            resources = request.resources
            verdict = check_partitions(
                resources.partition,
                cpus=resources.cpus,
                gres=resources.gres,
                throttle=resources.throttle,
                n_tasks=len(request.indices),
                pending_gpu_jobs=None,
                site=campaign.site if campaign.site_name else None,
            )
            entry["lint"] = "ok" if verdict.ok else "; ".join(verdict.reasons)
            entry["job_id"] = f"<{request.stage}@{request.offset}>"
        else:
            entry["job_id"] = scheduler.submit(request)
            entry["submitted"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            ledger.append(entry)
            _write_ledger(campaign, ledger)
            logger.info(
                f"Submitted {request.stage} chunk {request.offset} "
                f"({len(request.indices)} tasks) as {entry['job_id']}."
            )
        jobs[(request.stage, request.offset)] = entry["job_id"]
        submitted.append(entry)
    return submitted
