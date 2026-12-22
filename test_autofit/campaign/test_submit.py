"""
Submitting a campaign end to end on the FakeScheduler: arrays per chunk, per-index
dependencies, the job ledger, and the lint.
"""
import json
import zipfile

import pytest

from autofit.campaign import Campaign, PartitionLintError, read_ledger
from autofit.campaign.submit import submit
from autofit.campaign.__main__ import main
from autofit.campaign.scheduler import FakeScheduler, PartitionCapacity, sbatch_script
from autofit.campaign.spec import CampaignException, Resources


def _capacity(pending=0):
    return {
        "ral": PartitionCapacity("ral", cpus_idle=100, cpus_total=256, pending_gpu_jobs=0),
        "gpu": PartitionCapacity("gpu", cpus_idle=10, cpus_total=124, pending_gpu_jobs=pending),
    }


def test_submit_chains_chunks(campaign_file, ral):
    campaign = Campaign.load(campaign_file)
    scheduler = FakeScheduler(
        outcomes={("vis_lp", 5): {"scheduler_state": "FAILED"}},
        capacity=_capacity(),
        site=ral,
    )
    entries = submit(campaign, scheduler)
    assert [(e["stage"], e["offset"]) for e in entries] == [
        ("vis_lp", 0), ("vis_lp", 4), ("vis_lp", 8),
        ("vis_pix", 0), ("vis_pix", 4), ("vis_pix", 8),
        ("sed", 0), ("sed", 4), ("sed", 8),
    ]
    jobs = {(e["stage"], e["offset"]): e["job_id"] for e in entries}
    assert entries[4]["after"] == {jobs[("vis_lp", 4)]: "aftercorr"}
    assert read_ledger(campaign) == entries

    scheduler.run()
    records = {(r.name, int(r.job_id), r.task_id): r.scheduler_state for job in jobs.values() for r in scheduler.query([job])}
    # Index 5 is task 1 of the offset-4 arrays: its vis_lp failed, so the dependent
    # vis_pix and sed tasks are cancelled (kill-on-invalid-dep); every other one ran.
    assert records[("demo_vis_lp", int(jobs[("vis_lp", 4)]), 1)] == "FAILED"
    assert records[("demo_vis_pix", int(jobs[("vis_pix", 4)]), 1)] == "CANCELLED"
    assert records[("demo_sed", int(jobs[("sed", 4)]), 1)] == "CANCELLED"
    assert records[("demo_vis_pix", int(jobs[("vis_pix", 4)]), 0)] == "COMPLETED"


def test_downstream_alone_uses_ledger(campaign_file, ral):
    campaign = Campaign.load(campaign_file)
    scheduler = FakeScheduler(capacity=_capacity(), site=ral)
    with pytest.raises(CampaignException, match="submit 'vis_lp' first"):
        submit(campaign, scheduler, stages=["vis_pix"])
    first = submit(campaign, scheduler, stages=["vis_lp"], indices=[1, 9])
    second = submit(campaign, scheduler, stages=["vis_pix"], indices=[1, 9])
    assert [e["after"] for e in second] == [{e["job_id"]: "aftercorr"} for e in first]
    assert len(read_ledger(campaign)) == 4


def test_override_resources_is_linted(campaign_file, ral):
    campaign = Campaign.load(campaign_file)
    scheduler = FakeScheduler(capacity=_capacity(), site=ral)
    bad = Resources.from_dict({"cpus": 4, "partition": "ral,gpu"})
    with pytest.raises(PartitionLintError):
        submit(campaign, scheduler, stages=["vis_lp"], resources={"vis_lp": bad})
    assert read_ledger(campaign) == []


def test_dry_run(campaign_file):
    campaign = Campaign.load(campaign_file)
    entries = submit(campaign, None, dry_run=True)
    assert len(entries) == 9
    assert "#SBATCH --dependency=aftercorr:<vis_lp@4>" in entries[4]["script"]
    assert entries[0]["lint"] == "ok"
    assert not campaign.directory.exists()


def test_dry_run_carries_cache_root(tmp_path):
    from test_autofit.campaign.conftest import CAMPAIGN, write_campaign

    path = write_campaign(tmp_path / "p", CAMPAIGN.replace("site: ral\n", "site: ral\ncache_root: /mnt/ral/x\n"))
    entries = submit(Campaign.load(path), None, dry_run=True)
    assert 'XDG_CACHE_HOME="${XDG_CACHE_HOME:-/mnt/ral/x/.cache}"' in entries[0]["script"]
    assert 'export TMPDIR="/mnt/ral/x/tmp"' in entries[0]["script"]


# A fill or straggler submit with no dependency: opt-in, and refused unless the whole
# upstream stage passes its success check.


def _upstream_zip(root, index, members=("files/samples_summary.json", ".completed")):
    path = root / "output" / "dr1" / f"Tile{index:03d}" / "vis_lp.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as f:
        for member in members:
            f.writestr(member, "{}")
    return path


@pytest.fixture(name="upstream_done")
def make_upstream_done(campaign_file, ral):
    """
    A campaign whose vis_lp stage has run and left every output, and its scheduler.
    """
    campaign = Campaign.load(campaign_file)
    scheduler = FakeScheduler(capacity=_capacity(), site=ral)
    submit(campaign, scheduler, stages=["vis_lp"])
    scheduler.run()
    for index in range(10):
        _upstream_zip(campaign_file.parent, index)
    return campaign, scheduler


def _scripts(scheduler, entries):
    return [sbatch_script(scheduler.requests[entry["job_id"]]) for entry in entries]


@pytest.mark.parametrize("kind", ["aftercorr", "afterok"])
def test_no_dependency_fill(upstream_done, kind):
    campaign, scheduler = upstream_done
    campaign.stages["vis_pix"].after = {"vis_lp": kind}
    upstream = [entry["job_id"] for entry in read_ledger(campaign)]

    chained = submit(campaign, scheduler, stages=["vis_pix"], indices=[1, 5])
    fill = submit(campaign, scheduler, stages=["vis_pix"], indices=[1, 5], no_dependency=True)

    for job_id, before, after in zip(
        upstream, _scripts(scheduler, chained), _scripts(scheduler, fill)
    ):
        # The dependency lines are the only difference between the two modes.
        dependency = f"#SBATCH --dependency={kind}:{job_id}\n#SBATCH --kill-on-invalid-dep=yes\n"
        assert dependency in before
        assert "--dependency" not in after
        assert after == before.replace(dependency, "")
    assert [entry["after"] for entry in fill] == [{}, {}]
    assert read_ledger(campaign)[-2:] == fill


@pytest.mark.parametrize("dry_run", [False, True])
def test_no_dependency_refuses_any_missing_upstream_output(upstream_done, dry_run):
    campaign, scheduler = upstream_done
    # Index 7 is not being filled: the whole upstream stage must be complete.
    _upstream_zip(campaign.project_root, 7).unlink()
    ledger, n_jobs = read_ledger(campaign), len(scheduler.requests)
    with pytest.raises(CampaignException) as info:
        submit(
            campaign, scheduler, stages=["vis_pix"], indices=[1], dry_run=dry_run, no_dependency=True
        )
    message = str(info.value)
    assert "Stage 'vis_pix' cannot be submitted without a dependency" in message
    assert "1 of 10 outputs of its upstream stage 'vis_lp'" in message
    assert "index 7: 0 zips match" in message
    assert read_ledger(campaign) == ledger and len(scheduler.requests) == n_jobs


def test_no_dependency_refuses_an_incomplete_zip(upstream_done):
    campaign, scheduler = upstream_done
    _upstream_zip(campaign.project_root, 2, members=("files/samples_summary.json",))
    with pytest.raises(CampaignException, match="'vis_lp'.*index 2: .* lacks .completed"):
        submit(campaign, scheduler, stages=["vis_pix"], no_dependency=True)


def test_no_dependency_refuses_unverifiable_upstream(upstream_done):
    campaign, scheduler = upstream_done
    n_jobs = len(scheduler.requests)
    # vis_lp would be running again while vis_pix reads its outputs.
    with pytest.raises(CampaignException, match="'vis_pix'.*'vis_lp' is in the same submit"):
        submit(campaign, scheduler, no_dependency=True)
    campaign.stages["vis_lp"].success.zip_complete = None
    with pytest.raises(CampaignException, match="'vis_pix'.*'vis_lp' declares no `success` check"):
        submit(campaign, scheduler, stages=["vis_pix"], no_dependency=True)
    campaign.stages["vis_pix"].kind = "publish"
    with pytest.raises(CampaignException, match="'vis_pix'.*a publish stage always waits"):
        submit(campaign, scheduler, stages=["vis_pix"], no_dependency=True)
    assert len(scheduler.requests) == n_jobs


def test_no_dependency_cli_with_proposal(upstream_done, monkeypatch, capsys):
    import autofit.campaign.scheduler as schedulers

    campaign, scheduler = upstream_done
    monkeypatch.setattr(schedulers, "scheduler_for", lambda campaign, runner=None: scheduler)
    proposal = campaign.project_root / "proposal.json"
    proposal.write_text(
        json.dumps({"stage": "vis_pix", "indices": "1", "resources": {"cpus": 4, "partition": "ral"}})
    )
    command = ["submit", str(campaign.source), "--proposal", str(proposal)]

    assert main(command) == 0
    assert list(scheduler.requests.values())[-1].after == {read_ledger(campaign)[0]["job_id"]: "aftercorr"}
    assert main(command + ["--no-dependency"]) == 0
    request = list(scheduler.requests.values())[-1]
    assert request.after == {} and request.indices == [1]

    _upstream_zip(campaign.project_root, 7).unlink()
    n_jobs = len(scheduler.requests)
    capsys.readouterr()
    assert main(command + ["--no-dependency"]) == 1
    assert "refused: Stage 'vis_pix'" in capsys.readouterr().err
    assert len(scheduler.requests) == n_jobs
