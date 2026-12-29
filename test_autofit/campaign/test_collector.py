"""
The collector end to end on the FakeScheduler: injected timeout, OOM, exception and
missing-seed tasks come out in the right classes, lists and proposals.
"""
import json
import zipfile
from pathlib import Path

import pytest

from autofit.campaign import Campaign, collect, propose_resubmit
from autofit.campaign.__main__ import main
from autofit.campaign.digest import MAX_MD_BYTES, read_outcomes
from autofit.campaign.scheduler import FakeScheduler, PartitionCapacity
from autofit.campaign.submit import submit

from test_autofit.results.tree import make_name_undecodable

LIMIT = 4 * 3600


def _outcomes(stage, index, attempt):
    if stage != "vis_lp":
        return None
    if index == 1:
        return {"scheduler_state": "TIMEOUT", "elapsed_s": LIMIT, "max_rss_mb": 5000}
    if index == 2:
        return {"scheduler_state": "OUT_OF_MEMORY", "elapsed_s": 600, "max_rss_mb": 12288}
    if index in (3, 5):
        return {"scheduler_state": "FAILED", "elapsed_s": 60}
    return {"elapsed_s": 3000 + 100 * index, "max_rss_mb": 6000 + 10 * index}


def _status(root, job_id, task_id, state, failure_class=None):
    path = root / "output" / f"{job_id}_{task_id}.status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "state": state,
                "failure_class": failure_class,
                "attempt": 1,
                "job": {"job_id": job_id, "task_id": task_id},
                "outputs": {"bytes": 1000},
                "updated": "2026-10-30T00:00:00Z",
            }
        )
    )


def _zip(root, tile, members=("files/samples_summary.json", ".completed")):
    path = root / "output" / "dr1" / tile / "vis_lp.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as f:
        for member in members:
            f.writestr(member, "{}")


@pytest.fixture(name="collected")
def make_collected(campaign_file, ral):
    root = campaign_file.parent
    campaign = Campaign.load(campaign_file)
    capacity = {"ral": PartitionCapacity("ral", cpus_idle=52, cpus_total=252, pending_gpu_jobs=0)}
    scheduler = FakeScheduler(outcomes=_outcomes, capacity=capacity, site=ral)
    entries = submit(campaign, scheduler, stages=["vis_lp"])
    scheduler.run()
    jobs = {entry["offset"]: entry["job_id"] for entry in entries}
    _status(root, jobs[0], 3, "failed", "exception")
    _status(root, jobs[4], 1, "failed", "missing_seed")
    for index in (0, 4, 6, 7, 8, 9):
        _zip(root, f"Tile{index:03d}")
    # Index 0 lacks a required member: completed by the scheduler, not by the check.
    _zip(root, "Tile000", members=(".completed",))
    # vis_pix waits on vis_lp and is not run yet: pending tasks for update proposals.
    submit(campaign, scheduler, stages=["vis_pix"])
    return campaign, scheduler, collect(campaign, scheduler)


def test_states_and_classes(collected):
    campaign, _, digest = collected
    vis_lp = digest["stages"]["vis_lp"]
    assert vis_lp["states"] == {"completed": 6, "failed": 2, "oom": 1, "timeout": 1}
    assert vis_lp["failure_classes"] == {"exception": 1, "missing_seed": 1}
    assert vis_lp["success_check_failed"] == 1
    assert digest["stages"]["vis_pix"]["states"] == {"pending": 10}
    assert digest["capacity"]["ral"]["cpus_idle"] == 52
    assert vis_lp["wall_s"]["max"] == 3900 and vis_lp["wall_s"]["n"] == 6
    assert vis_lp["cpu_h"]["all_attempts"] > vis_lp["cpu_h"]["successful"]


def test_files(collected):
    campaign, _, digest = collected
    directory = campaign.directory
    lists = {p.name: p.read_text().split("\n")[0] for p in directory.glob("failed_*.txt")}
    assert set(lists) == {
        "failed_timeout.txt",
        "failed_oom.txt",
        "failed_exception.txt",
        "failed_missing_seed.txt",
        "failed_success_check.txt",
    }
    assert lists["failed_timeout.txt"].startswith("vis_lp\t1\t")
    assert lists["failed_missing_seed.txt"].startswith("vis_lp\t5\t")
    md = (directory / "digest.md").read_text()
    assert len(md.encode()) <= MAX_MD_BYTES
    assert "| vis_lp | 6/10 | 4 |" in md
    assert json.loads((directory / "digest.json").read_text())["campaign"] == "demo"
    assert len(read_outcomes(directory / "tasks.jsonl")) == 20


def test_proposals(collected, ral):
    campaign, _, _ = collected
    outcomes = read_outcomes(campaign.directory / "tasks.jsonl")
    stage = campaign.stages["vis_lp"]

    timeout = propose_resubmit(stage, "timeout", outcomes, site=ral)
    assert timeout["indices"] == "1"
    assert timeout["changes"]["time"] == ["04:00:00", "05:00:00"]

    oom = propose_resubmit(stage, "oom", outcomes, site=ral)
    assert oom["indices"] == "2"
    assert oom["changes"]["mem_mb"] == [12288, 18432]
    assert oom["resources"]["mem_per_cpu_mb"] == 4608

    exception = propose_resubmit(stage, "exception", outcomes)
    assert exception["indices"] is None and "fix the cause" in exception["reason"]
    seed = propose_resubmit(stage, "missing_seed", outcomes)
    assert seed["indices"] is None and "upstream" in seed["reason"]


def test_retry_max_excludes(collected):
    campaign, _, _ = collected
    outcomes = read_outcomes(campaign.directory / "tasks.jsonl")
    for outcome in outcomes:
        if outcome.state == "timeout":
            outcome.attempts = 2
    proposal = propose_resubmit(campaign.stages["vis_lp"], "timeout", outcomes)
    assert proposal["indices"] is None and proposal["excluded"][0]["reason"] == "2 attempts, retry max 1"


def test_resubmit_round_trip(collected, monkeypatch, capsys, ral):
    campaign, scheduler, _ = collected
    import autofit.campaign.scheduler as schedulers

    monkeypatch.setattr(schedulers, "scheduler_for", lambda campaign, runner=None: scheduler)
    path = str(campaign.source)
    assert main(["resubmit", path, "--stage", "vis_lp", "--class", "timeout"]) == 0
    out = capsys.readouterr().out
    assert "Proposal only" in out
    # Nothing was submitted by the proposal.
    jobs_before = len(scheduler.requests)
    assert main(["submit", path, "--proposal", str(campaign.directory / "resubmit_vis_lp_timeout.json")]) == 0
    assert len(scheduler.requests) == jobs_before + 1
    request = list(scheduler.requests.values())[-1]
    assert request.indices == [1] and request.resources.time_s == 5 * 3600

    scheduler.run()
    assert main(["status", path]) == 0
    digest = json.loads((campaign.directory / "digest.json").read_text())
    vis_lp = digest["stages"]["vis_lp"]
    # The resubmitted task 1 timed out again: one task, two attempts.
    assert vis_lp["tasks"] == 10 and vis_lp["attempts"] == 11
    assert not (campaign.directory / "failed_none.txt").exists()


def test_update_pending_proposals(collected):
    campaign, _, digest = collected
    assert "update_pending" not in digest["stages"]["vis_pix"]
    vis_lp = digest["stages"]["vis_lp"]
    assert {flag["flag"] for flag in vis_lp["flags"]} >= {"timeouts", "success_check"}


def test_stage_status_root(tmp_path, ral):
    """
    A stage whose status records live under its own ``status_root:`` reports its
    failures with their recorded class; a stage without one reads the campaign's root.
    """
    from test_autofit.campaign.conftest import CAMPAIGN, write_campaign

    text = CAMPAIGN.replace(
        "    after: {{vis_lp: aftercorr}}\n    script: scripts/fit.py --stage=sed",
        "    script: scripts/fit.py --stage=sed\n    status_root: output_sed",
    )
    path = write_campaign(tmp_path / "project", text)
    root = path.parent
    campaign = Campaign.load(path)

    def outcomes(stage, index, attempt):
        if index == 2:
            return {"scheduler_state": "FAILED", "elapsed_s": 60}
        return {"elapsed_s": 100}

    scheduler = FakeScheduler(outcomes=outcomes, site=ral)
    entries = submit(campaign, scheduler, stages=["vis_lp", "sed"])
    scheduler.run()
    jobs = {(entry["stage"], entry["offset"]): entry["job_id"] for entry in entries}

    _status(root, jobs[("vis_lp", 0)], 2, "failed", "exception")
    sed_record = root / "output_sed" / "dr1" / "Tile002" / "sed.status.json"
    sed_record.parent.mkdir(parents=True)
    sed_record.write_text(
        json.dumps(
            {
                "schema": 1,
                "state": "failed",
                "failure_class": "bad_input",
                "attempt": 1,
                "job": {"job_id": jobs[("sed", 0)], "task_id": 2},
                "updated": "2026-10-30T00:00:00Z",
            }
        )
    )

    digest = collect(campaign, scheduler)
    assert digest["stages"]["sed"]["failure_classes"] == {"bad_input": 1}
    assert digest["stages"]["vis_lp"]["failure_classes"] == {"exception": 1}
    sed = {o.index: o for o in read_outcomes(campaign.directory / "tasks.jsonl") if o.stage == "sed"}
    assert sed[2].state == "failed" and sed[2].failure_class == "bad_input"
    assert (campaign.directory / "failed_bad_input.txt").read_text().startswith("sed\t2\t")

    # Without the stage's own root the same record is not found: a bare, unrecorded failure.
    without = Campaign.load(write_campaign(tmp_path / "project", CAMPAIGN.replace(
        "    after: {{vis_lp: aftercorr}}\n    script: scripts/fit.py --stage=sed",
        "    script: scripts/fit.py --stage=sed",
    )))
    without_digest = collect(without, scheduler, write=False)
    assert without_digest["stages"]["sed"]["failure_classes"] == {"unrecorded": 1}
    assert without_digest["stages"]["vis_lp"]["failure_classes"] == {"exception": 1}


# The success check on real-style outputs: fits name their zip by a hash
# (``output/<sample>/<tile>/vis_lp/<hash>.zip``), so ``zip_complete`` names a glob or
# a directory; the fixed ``<zip_complete>.zip`` form keeps working.

SUMMARY = "files/samples_summary.json"


def _hash_zip(root, tile, name="3f9a2c1b7e", members=(SUMMARY, ".completed")):
    path = root / "output" / "dr1" / tile / "vis_lp" / f"{name}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as f:
        for member in members:
            f.writestr(member, "{}")
    return path


def _success_campaign(root, zip_complete):
    from test_autofit.campaign.conftest import CAMPAIGN, write_campaign

    target = '"output/{{sample}}/{{tile}}/vis_lp"'
    assert target in CAMPAIGN
    text = CAMPAIGN.replace(target, f'"{zip_complete}"')
    campaign = Campaign.load(write_campaign(root, text=text))
    return campaign, campaign.stages["vis_lp"]


@pytest.mark.parametrize(
    "zip_complete",
    [
        "output/{{sample}}/{{tile}}/vis_lp/*.zip",
        "output/{{sample}}/{{tile}}/**/*.zip",
        "output/{{sample}}/{{tile}}/vis_lp",
    ],
    ids=["glob", "recursive_glob", "directory"],
)
def test_success_one_hash_zip_passes(tmp_path, zip_complete):
    from autofit.campaign.collector import check_success

    root = tmp_path / "project"
    campaign, stage = _success_campaign(root, zip_complete)
    _hash_zip(root, "Tile000")
    assert check_success(campaign, stage, 0) == (True, None)

    # Index 1 has no zip at all: the count is named.
    passed, reason = check_success(campaign, stage, 1)
    assert passed is False
    assert reason.startswith("0 zips match ") and "Tile001" in reason


@pytest.mark.parametrize(
    "zip_complete",
    ["output/{{sample}}/{{tile}}/vis_lp/*.zip", "output/{{sample}}/{{tile}}/vis_lp"],
    ids=["glob", "directory"],
)
def test_success_two_zips_fail_naming_the_count(tmp_path, zip_complete):
    from autofit.campaign.collector import check_success

    root = tmp_path / "project"
    campaign, stage = _success_campaign(root, zip_complete)
    _hash_zip(root, "Tile000", name="aaaa")
    _hash_zip(root, "Tile000", name="bbbb")
    passed, reason = check_success(campaign, stage, 0)
    assert passed is False
    assert reason.startswith("2 zips match ")


def test_success_damaged_zip_fails_as_unreadable(tmp_path):
    from autofit.campaign.collector import check_success

    root = tmp_path / "project"
    campaign, stage = _success_campaign(root, "output/{{sample}}/{{tile}}/vis_lp/*.zip")
    path = _hash_zip(root, "Tile000")
    make_name_undecodable(path)

    assert check_success(campaign, stage, 0) == (False, f"{path} unreadable")


def test_success_missing_member_fails_naming_it(tmp_path):
    from autofit.campaign.collector import check_success

    root = tmp_path / "project"
    campaign, stage = _success_campaign(root, "output/{{sample}}/{{tile}}/vis_lp/*.zip")
    path = _hash_zip(root, "Tile000", members=(".completed",))
    _hash_zip(root, "Tile001", members=(SUMMARY,))
    assert check_success(campaign, stage, 0) == (False, f"{path} lacks {SUMMARY}")
    passed, reason = check_success(campaign, stage, 1)
    assert passed is False and reason.endswith("lacks .completed")


def test_success_unreadable_zip_fails(tmp_path):
    from autofit.campaign.collector import check_success

    root = tmp_path / "project"
    campaign, stage = _success_campaign(root, "output/{{sample}}/{{tile}}/vis_lp/*.zip")
    path = root / "output" / "dr1" / "Tile000" / "vis_lp" / "abc.zip"
    path.parent.mkdir(parents=True)
    path.write_text("not a zip")
    assert check_success(campaign, stage, 0) == (False, f"{path} unreadable")


def test_success_fixed_path_form_still_passes(campaign_file):
    from autofit.campaign.collector import check_success

    root = campaign_file.parent
    campaign = Campaign.load(campaign_file)
    stage = campaign.stages["vis_lp"]
    _zip(root, "Tile000")
    assert check_success(campaign, stage, 0) == (True, None)
    # The fixed-path form wins over a directory of the same name.
    _hash_zip(root, "Tile000", name="aaaa")
    _hash_zip(root, "Tile000", name="bbbb")
    assert check_success(campaign, stage, 0) == (True, None)
    # An explicit .zip path is that file.
    explicit = campaign.stages["vis_lp"].success
    explicit.zip_complete = "output/{sample}/{tile}/vis_lp.zip"
    assert check_success(campaign, stage, 0) == (True, None)
    assert check_success(campaign, stage, 1)[0] is False


def test_success_reason_reaches_the_failed_list(tmp_path, ral):
    root = tmp_path / "project"
    campaign, _ = _success_campaign(root, "output/{{sample}}/{{tile}}/vis_lp/*.zip")
    scheduler = FakeScheduler(outcomes=lambda stage, index, attempt: {"elapsed_s": 100}, site=ral)
    submit(campaign, scheduler, stages=["vis_lp"])
    scheduler.run()
    for index in range(10):
        _hash_zip(root, f"Tile{index:03d}")
    _hash_zip(root, "Tile004", name="second")
    digest = collect(campaign, scheduler)
    assert digest["stages"]["vis_lp"]["success_check_failed"] == 1
    lines = (campaign.directory / "failed_success_check.txt").read_text().splitlines()
    assert len(lines) == 1
    stage, index, _, reason = lines[0].split("\t")
    assert (stage, index) == ("vis_lp", "4")
    assert reason.startswith("2 zips match ")
    rows = [o for o in read_outcomes(campaign.directory / "tasks.jsonl") if o.success is False]
    assert [o.success_detail for o in rows] == [reason]


def test_success_glob_escapes_field_values(tmp_path):
    from autofit.campaign.collector import check_success

    root = tmp_path / "project"
    campaign, stage = _success_campaign(root, "output/{{sample}}/{{tile}}/vis_lp/*.zip")
    (root / "manifest.txt").write_text("dr1 T[1]\ndr1 T1\n")
    _hash_zip(root, "T[1]")
    assert check_success(campaign, stage, 0) == (True, None)
    # "T[1]" is literal: it does not match the folder T1.
    assert check_success(campaign, stage, 1)[0] is False


@pytest.mark.parametrize(
    "zip_complete",
    ["output/{{sample}}/{{tile}}/vis_lp/*.zip", "output/{{sample}}/{{tile}}/vis_lp"],
    ids=["glob", "directory"],
)
def test_results_library_agrees_with_the_check(tmp_path, zip_complete):
    from autofit.campaign.collector import check_success
    from autofit.results.library import ResultsLibrary

    root = tmp_path / "project"
    campaign, stage = _success_campaign(root, zip_complete)
    _hash_zip(root, "Tile000", name="aaaa")
    _hash_zip(root, "Tile001", name="aaaa")
    _hash_zip(root, "Tile001", name="bbbb")
    expected = {e.dataset: e for e in ResultsLibrary.from_campaign(campaign).expected}
    first = expected["dr1 Tile000"]
    assert first.exact and first.location == str(root / "output/dr1/Tile000/vis_lp/aaaa")
    assert expected["dr1 Tile001"].error == check_success(campaign, stage, 1)[1]
    assert expected["dr1 Tile002"].location is not None


def _sed_campaign(root, status_root=None):
    """The demo campaign with a ``success`` check on ``sed`` and, if given, its ``status_root``."""
    from test_autofit.campaign.conftest import CAMPAIGN, write_campaign

    folder = status_root or "output"
    target = "    script: scripts/fit.py --stage=sed"
    assert target in CAMPAIGN
    extra = f'\n    success: {{{{zip_complete: "{folder}/{{{{sample}}}}/{{{{tile}}}}/sed/*.zip"}}}}'
    if status_root is not None:
        extra += f"\n    status_root: {status_root}"
    text = CAMPAIGN.replace(target, target + extra)
    return Campaign.load(write_campaign(root, text=text, n=1))


def _search_zip(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as f:
        f.writestr("files/search.json", '{"type": "instance", "arguments": {"name": "sed"}}')
        f.writestr(".completed", "")


@pytest.mark.parametrize("status_root", [None, "output_sed", "output/own", "."])
def test_results_library_finds_a_stage_with_its_own_status_root(tmp_path, status_root):
    """
    The library agrees with the collector's success check wherever the stage's results are: in the campaign's
    root, beside it, inside it, or in a root that holds it.
    """
    from autofit.campaign.collector import check_success
    from autofit.results.library import ResultsLibrary

    root = tmp_path / "project"
    campaign = _sed_campaign(root, status_root)
    _search_zip(root / (status_root or "output") / "dr1/Tile000/sed/aaaa.zip")
    assert check_success(campaign, campaign.stages["sed"], 0) == (True, None)

    library = ResultsLibrary.from_campaign(campaign, stages=["sed"])
    report = library.check()

    assert report.counts()["done"] == 1
    assert report.counts()["unexpected"] == 0
    assert len(library.index().records()) == 1

    # The index stays where it was, whatever the roots.
    assert library.index().index_dir == (root / "output" / ".autofit_index").resolve()

    expected_roots = {
        None: ["output"],
        "output_sed": ["output", "output_sed"],
        "output/own": ["output"],
        ".": ["."],
    }
    assert [path.resolve() for path in library.roots] == [
        (root / path).resolve() for path in expected_roots[status_root]
    ]


def test_results_library_roots_that_are_given_are_kept(tmp_path):
    from autofit.results.library import ResultsLibrary

    campaign = _sed_campaign(tmp_path / "project", "output_sed")

    library = ResultsLibrary.from_campaign(campaign, roots=tmp_path / "elsewhere")
    assert library.roots == [tmp_path / "elsewhere"]
    assert library.index_dir is None

    # Only the expected stages' roots are added.
    library = ResultsLibrary.from_campaign(campaign, stages=["vis_lp"], index_dir=tmp_path / "index")
    assert library.roots == [campaign.path("output")]
    assert library.index_dir == tmp_path / "index"


def test_results_library_stages_with_the_same_layout_do_not_supersede_each_other(tmp_path):
    """
    Two stages with their own roots may name their folders and search alike. The later one's result does not replace
    the other's; a later result in the same root does.
    """
    from autofit.results.library import ResultsLibrary

    root = tmp_path / "project"
    campaign = _sed_campaign(root, "output_sed")
    folder = "dr1/Tile000/sed"
    old, new = root / "output_sed" / folder / "aaaa.zip", root / "output_sed" / folder / "bbbb.zip"
    other = root / "output" / folder / "cccc.zip"
    for year, path in ((2020, old), (2021, new), (2022, other)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as f:
            f.writestr("files/search.json", '{"type": "instance", "arguments": {"name": "sed"}}')
            f.writestr(zipfile.ZipInfo(".completed", (year, 1, 1, 0, 0, 0)), "")

    library = ResultsLibrary.from_campaign(campaign)
    library.check()
    states = {Path(record.output_path).name: record.state for record in library.index().records()}
    assert states == {"aaaa": "superseded", "bbbb": "completed", "cccc": "completed"}
