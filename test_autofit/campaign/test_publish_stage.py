"""
A ``kind: publish`` stage end to end on the FakeScheduler: one small job per upstream
chunk (``afterany`` on that chunk, Slurm ``singleton``), the publish verb over a
fixture output tree, a failed upload kept out of the modelling outcomes, and the
``validate`` rules.
"""
import json
import shlex
import sys
from pathlib import Path

import pytest
import yaml

from autofit.campaign import Campaign, collect
from autofit.campaign.__main__ import main, publish_stage
from autofit.campaign.scheduler import FakeScheduler, PartitionCapacity
from autofit.campaign.scheduler.slurm import sbatch_script
from autofit.campaign.spec import CampaignException
from autofit.campaign.submit import read_ledger, requests_for, submit

from test_autofit.campaign.conftest import write_campaign
from test_autofit.results.tree import write_zip

FAIL = f'{shlex.quote(sys.executable)} -c "import sys; print(\'nope\'); sys.exit(3)"'


def _with_stages(path, **stages):
    raw = yaml.safe_load(path.read_text())
    for name, stage in stages.items():
        if stage is None:
            raw["stages"].pop(name, None)
        else:
            raw["stages"][name] = stage
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def _publish_stage(**extra):
    stage = {
        "kind": "publish",
        "after": {"vis_pix": "afterok", "sed": "aftercorr"},
        "publish": {"index_dir": "results/index", "site": "results/site"},
        "resources": {"partition": "ral"},
    }
    stage.update(extra)
    return stage


def _capacity():
    return {
        "ral": PartitionCapacity("ral", cpus_idle=100, cpus_total=256, pending_gpu_jobs=0),
        "gpu": PartitionCapacity("gpu", cpus_idle=10, cpus_total=124, pending_gpu_jobs=0),
    }


@pytest.fixture(name="publish_file")
def make_publish_file(tmp_path):
    path = write_campaign(tmp_path / "project")
    return _with_stages(path, publish=_publish_stage())


def test_witness(publish_file, ral):
    root = publish_file.parent
    campaign = Campaign.load(publish_file)
    stage = campaign.stages["publish"]
    assert stage.kind == "publish"
    assert stage.resources.cpus == 1 and stage.resources.mem_mb == 4096
    assert stage.resources.time_s == 3600

    scheduler = FakeScheduler(
        outcomes={("publish", 0): {"scheduler_state": "FAILED"}},
        capacity=_capacity(),
        site=ral,
    )
    entries = submit(campaign, scheduler)
    jobs = {(e["stage"], e["offset"]): e["job_id"] for e in entries}
    publishes = [e for e in entries if e["stage"] == "publish"]
    # One job per upstream chunk, one task each, afterany on every upstream array of
    # that chunk whatever `after:` says, and singleton.
    assert [(e["offset"], e["indices"]) for e in publishes] == [(0, "0"), (4, "4"), (8, "8")]
    for entry in publishes:
        assert entry["kind"] == "publish"
        assert entry["singleton"] is True
        assert entry["after"] == {
            jobs[("vis_pix", entry["offset"])]: "afterany",
            jobs[("sed", entry["offset"])]: "afterany",
        }
    assert {e["kind"] for e in entries if e["stage"] != "publish"} == {"fit"}
    assert read_ledger(campaign) == entries

    request = scheduler.requests[publishes[1]["job_id"]]
    assert request.singleton and request.indices == [4] and request.task_ids == [0]
    script = sbatch_script(request)
    assert (
        f"#SBATCH --dependency=afterany:{jobs[('vis_pix', 4)]},"
        f"afterany:{jobs[('sed', 4)]},singleton"
    ) in script
    assert "#SBATCH --array=0\n" in script
    assert f"python -m autofit.campaign publish {publish_file} --stage publish &" in script

    scheduler.run()

    # The publish job itself: index, site and a publish record over the output tree.
    write_zip(root / "output", prefix="dr1_Tile000", name="vis_lp", seed=1)
    write_zip(root / "output", prefix="dr1_Tile001", name="vis_lp", seed=2)
    report = publish_stage(campaign, "publish")
    assert report.outcome == "ok"
    assert (root / "results" / "index" / "index.json").exists()
    assert (root / "results" / "site" / "index.html").exists()
    record = json.loads((root / "results" / "site.publish.json").read_text())
    assert record["outcome"] == "ok" and record["site_report"]["results"] == 2

    # A failing upload is a failed publish, never a failed modelling task.
    _with_stages(
        publish_file,
        publish=_publish_stage(
            publish={"index_dir": "results/index", "site": "results/site", "upload": FAIL}
        ),
    )
    campaign = Campaign.load(publish_file)
    report = publish_stage(campaign, "publish")
    assert report.outcome == "upload_failed" and report.upload_returncode == 3
    assert main(["publish", str(publish_file), "--stage", "publish"]) == 1

    digest = collect(campaign, scheduler)
    assert "publish" not in digest["stages"]
    assert digest["totals"]["states"] == {"completed": 30}
    assert digest["publish"]["publish"]["outcome"] == "upload_failed"
    assert not (campaign.directory / "failed_failed.txt").exists()
    assert not any(
        "publish" in path.read_text() for path in campaign.directory.glob("failed_*.txt")
    )
    markdown = (campaign.directory / "digest.md").read_text()
    assert "publish publish: upload_failed" in markdown
    assert len(markdown.encode()) <= 2048


def test_validate_rejects_gpu_publish_and_fit_after_publish(tmp_path, ral):
    path = write_campaign(tmp_path / "gpu")
    _with_stages(path, publish=_publish_stage(resources={"partition": "gpu"}))
    with pytest.raises(CampaignException, match="publish.*GPU"):
        Campaign.load(path)

    path = write_campaign(tmp_path / "after")
    _with_stages(path, publish=_publish_stage())
    raw = yaml.safe_load(path.read_text())
    raw["stages"]["vis_pix"]["after"] = {"vis_lp": "aftercorr", "publish": "afterok"}
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(CampaignException, match="waits on publish stage"):
        Campaign.load(path)


def test_no_record_yet(publish_file, ral):
    campaign = Campaign.load(publish_file)
    scheduler = FakeScheduler(capacity=_capacity(), site=ral)
    submit(campaign, scheduler, stages=["vis_lp", "vis_pix", "sed"])
    scheduler.run()
    collect(campaign, scheduler)
    assert "publish publish: no record yet" in (campaign.directory / "digest.md").read_text()


def test_requests_dry_run(publish_file):
    campaign = Campaign.load(publish_file)
    requests = [r for r in requests_for(campaign) if r.stage == "publish"]
    assert [r.indices for r in requests] == [[0], [4], [8]]
    entries = submit(campaign, None, dry_run=True)
    publish = [e for e in entries if e["stage"] == "publish"][0]
    assert "singleton" in publish["script"] and publish["lint"] == "ok"


def _errors(tmp_path, name, **stages):
    path = _with_stages(write_campaign(tmp_path / name), **stages)
    raw = yaml.safe_load(path.read_text())
    return Campaign(raw, source=path).validate()


def test_validate_errors(tmp_path, ral):
    errors = _errors(tmp_path, "a", publish={"kind": "publish", "after": {"vis_lp": "afterok"}, "resources": {"partition": "ral"}})
    assert any("publish: required" in e for e in errors)

    errors = _errors(
        tmp_path,
        "b",
        publish=_publish_stage(
            script="scripts/fit.py",
            success={"zip_complete": "x"},
            retry={"timeout": {"max": 1}},
            publish={"index_dir": "i", "bucket": "b"},
            resources={"partition": "ral", "gres": "gpu:1"},
        ),
    )
    assert any("publish.script" in e for e in errors)
    assert any("publish.success: does not apply" in e for e in errors)
    assert any("publish.retry: does not apply" in e for e in errors)
    assert any("unknown keys ['bucket']" in e for e in errors)
    assert any("publish.publish.site: required" in e for e in errors)
    assert any("gres: a publish stage never asks for a GPU" in e for e in errors)

    errors = _errors(tmp_path, "c", publish=_publish_stage(after={}))
    assert any("publish.after: required" in e for e in errors)

    errors = _errors(
        tmp_path,
        "d",
        publish=_publish_stage(),
        again=_publish_stage(after={"publish": "afterany"}),
    )
    assert any("'publish' is a publish stage" in e for e in errors)

    errors = _errors(tmp_path, "e", publish=_publish_stage(kind="upload"))
    assert any("kind: 'upload' is not one of" in e for e in errors)

    errors = _errors(
        tmp_path, "f", vis_pix={"script": "x.py", "publish": {"site": "s"}, "resources": {"partition": "ral"}}
    )
    assert any("only a publish stage has a publish block" in e for e in errors)

    assert _errors(tmp_path, "g", publish=_publish_stage()) == []


def test_publish_settings_resolve(publish_file):
    _with_stages(
        publish_file,
        publish=_publish_stage(
            publish={
                "index_dir": "results/index",
                "site": "/abs/site",
                "roots": ["output", "more"],
                "library": "library.yaml",
                "timeout": 60,
            }
        ),
    )
    campaign = Campaign.load(publish_file)
    root = publish_file.parent
    settings = campaign.publish_settings("publish")
    assert settings["roots"] == [root / "output", root / "more"]
    assert settings["dist"] == Path("/abs/site")
    assert settings["library"] == root / "library.yaml"
    assert settings["timeout_s"] == 60.0 and settings["upload"] is None
    with pytest.raises(CampaignException):
        campaign.publish_settings("vis_lp")


def test_sbatch_singleton_without_dependencies(publish_file):
    campaign = Campaign.load(publish_file)
    request = [r for r in requests_for(campaign) if r.stage == "publish"][0]
    assert request.after == {}
    script = sbatch_script(request)
    assert "#SBATCH --dependency=singleton\n" in script
    assert "kill-on-invalid-dep" not in script


def test_plan_pilot_and_resubmit_skip_publish(publish_file):
    from autofit.campaign.pilot import pilot_indices, write_pilot
    from autofit.campaign.plan import build_plan
    from autofit.campaign.proposals import propose_resubmit

    campaign = Campaign.load(publish_file)
    assert "publish" not in build_plan(campaign)["stages"]
    path = write_pilot(publish_file.parent, campaign, pilot_indices(campaign), str(publish_file))
    command = json.loads(path.read_text())["submit_command"]
    assert "--stage vis_lp --stage vis_pix --stage sed --indices" in command
    proposal = propose_resubmit(campaign.stages["publish"], "timeout", [])
    assert proposal["indices"] is None and "publish" in proposal["reason"]
    assert main(["resubmit", str(publish_file), "--stage", "publish", "--class", "timeout"]) == 1


def test_local_scheduler_runs_publish_after_fits(tmp_path):
    from autofit.campaign.scheduler.local import LocalScheduler

    path = write_campaign(tmp_path / "local", n=3)
    raw = yaml.safe_load(path.read_text())
    raw["scheduler"] = "local"
    raw.pop("site")
    script = tmp_path / "local" / "fit.py"
    script.write_text("import os, pathlib\npathlib.Path('output', os.environ['CAMPAIGN_INDEX']).mkdir(parents=True, exist_ok=True)\n")
    raw["stages"] = {
        "fit": {"script": "fit.py", "resources": {"time": "00:05:00"}},
        "publish": {
            "kind": "publish",
            "after": {"fit": "afterok"},
            "publish": {"index_dir": "results/index", "site": "results/site"},
        },
    }
    path.write_text(yaml.safe_dump(raw))
    campaign = Campaign.load(path)
    scheduler = LocalScheduler(max_workers=2)
    entries = submit(campaign, scheduler)
    scheduler.wait()
    records = scheduler.query([e["job_id"] for e in entries])
    assert [r.scheduler_state for r in records] == ["COMPLETED"] * 4
    assert json.loads((tmp_path / "local" / "results" / "site.publish.json").read_text())["outcome"] == "ok"


def test_setup_line_runs_before_the_publish(publish_file, tmp_path):
    _with_stages(
        publish_file,
        publish=_publish_stage(
            publish={
                "index_dir": "results/index",
                "site": "results/site",
                "setup": "source activate.sh",
            }
        ),
    )
    campaign = Campaign.load(publish_file)
    request = [r for r in requests_for(campaign) if r.stage == "publish"][0]
    assert request.setup == "source activate.sh"
    script = sbatch_script(request)
    setup_at = script.index("set +u\nsource activate.sh\nset -u\n")
    assert script.index("cd ") < setup_at < script.index("python -m autofit.campaign publish")
    fit = [r for r in requests_for(campaign) if r.stage != "publish"][0]
    assert fit.setup is None and "set +u" not in sbatch_script(fit)

    _with_stages(publish_file, publish=_publish_stage(publish={"index_dir": "i", "site": "s", "setup": " "}))
    errors = Campaign(yaml.safe_load(publish_file.read_text()), source=publish_file).validate()
    assert any("publish.setup" in error for error in errors)


def test_local_scheduler_runs_setup_first(tmp_path):
    from autofit.campaign.scheduler.local import LocalScheduler

    path = write_campaign(tmp_path / "local", n=1)
    raw = yaml.safe_load(path.read_text())
    raw["scheduler"] = "local"
    raw.pop("site")
    (tmp_path / "local" / "fit.py").write_text("print('fit')\n")
    raw["stages"] = {
        "fit": {"script": "fit.py", "resources": {"time": "00:05:00"}},
        "publish": {
            "kind": "publish",
            "after": {"fit": "afterok"},
            "publish": {
                "index_dir": "results/index",
                "site": "results/site",
                "setup": "touch setup_ran",
            },
        },
    }
    path.write_text(yaml.safe_dump(raw))
    scheduler = LocalScheduler(max_workers=1)
    entries = submit(Campaign.load(path), scheduler)
    scheduler.wait()
    assert (tmp_path / "local" / "setup_ran").exists()
    assert json.loads((tmp_path / "local" / "results" / "site.publish.json").read_text())["outcome"] == "ok"
