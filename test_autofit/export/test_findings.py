"""
Findings and the dated feed on the results site (``autofit.export.findings``): the
front-page timeline of confirmed findings, agent drafts and automatic build notes,
each finding's page and evidence, malformed files reported, and the feed beside the
site.
"""
import json
import re
import textwrap
from pathlib import Path

import pytest
import yaml

from autofit.export import site
from autofit.export.__main__ import main
from autofit.export.findings import feed_path, load_findings, read_feed
from autofit.export.publish import publish
from autofit.results import ResultsIndex

from test_autofit.results.tree import _identifier, write_folder, write_status


def _finding(directory, name, **header):
    body = header.pop("body", "")
    directory.mkdir(parents=True, exist_ok=True)
    text = "---\n" + yaml.safe_dump(header, sort_keys=False) + "---\n" + body
    (directory / name).write_text(text)
    return directory / name


def _index(root, index_dir):
    ResultsIndex(root, index_dir=index_dir).update()
    return index_dir


@pytest.fixture(name="project")
def make_project(tmp_path):
    project = tmp_path / "project"
    root = project / "output"
    write_folder(root, prefix="obj_a", name="stage_1", seed=1)
    write_folder(root, prefix="obj_b", name="stage_1", seed=2)
    return project


@pytest.fixture(name="findings")
def make_findings(project):
    directory = project / "wiki" / "project" / "findings"
    _finding(
        directory,
        "2026-12-08-mass-recovered.md",
        date="2026-12-08",
        claim="The mass is recovered within 1 sigma.",
        status="confirmed",
        drafted_by="agent",
        confirmed="2026-12-09",
        evidence=[{"result": _identifier(1)}, {"stage": "stage_1"}],
        changed="We stopped refitting stage_1.",
        body="First paragraph.\n\nSecond paragraph.\n",
    )
    _finding(
        directory,
        "2026-12-09-subhalo-hint.md",
        date="2026-12-09",
        claim="A subhalo might be detected in obj_b.",
        status="draft",
        drafted_by="agent",
        evidence=[{"result": _identifier(2)}],
    )
    (directory / "2026-12-07-broken.md").write_text("---\ndate: 2026-12-07\nstatus: draft\n---\n")
    (directory / "README.md").write_text("# Findings\n")
    _finding(directory, "_template.md", date="YYYY-MM-DD", claim="template")
    return directory


def _links(page: Path):
    return re.findall(r'(?:href|src)="([^"]*)"', page.read_text())


def _timeline(dist):
    page = (dist / "index.html").read_text()
    return page[page.index("<h2>Timeline</h2>") : page.index("<h2>Objects</h2>")]


def test_witness(project, findings, tmp_path):
    root = project / "output"
    index_dir = _index(root, tmp_path / "index")
    dist = tmp_path / "site"

    report = site(index_dir, dist, findings=findings)
    assert report.findings == 2 and report.drafts == 1
    assert [name for name, _ in report.problems] == ["2026-12-07-broken.md"]
    assert "claim" in report.problems[0][1]

    page = (dist / "index.html").read_text()
    # The timeline comes first, before the 6a sections.
    assert page.index("<h2>Timeline</h2>") < page.index("<h2>Objects</h2>")
    timeline = _timeline(dist)
    # Newest first: the draft (12-09) before the confirmed finding (12-08).
    draft_at = timeline.index("A subhalo might be detected in obj_b.")
    confirmed_at = timeline.index("The mass is recovered within 1 sigma.")
    assert draft_at < confirmed_at
    draft_row = timeline[timeline.rindex("<li", 0, draft_at) : timeline.index("</li>", draft_at)]
    assert "agent draft — not confirmed" in draft_row
    assert 'class="ok' not in draft_row
    confirmed_row = timeline[
        timeline.rindex("<li", 0, confirmed_at) : timeline.index("</li>", confirmed_at)
    ]
    assert "confirmed 2026-12-09" in confirmed_row
    assert "draft" not in confirmed_row
    # The malformed file is reported, not rendered.
    assert "Findings not shown" in page and "2026-12-07-broken.md" in page
    assert not (dist / "findings" / "2026-12-07-broken.html").exists()
    assert "template" not in timeline

    # Each finding opens a page linking its evidence result pages.
    for slug, seed in (("2026-12-08-mass-recovered", 1), ("2026-12-09-subhalo-hint", 2)):
        assert f'href="findings/{slug}.html"' in timeline
        finding_page = dist / "findings" / f"{slug}.html"
        links = _links(finding_page)
        assert f"../results/{_identifier(seed)}/index.html" in links
        for link in links:
            assert (finding_page.parent / link).exists(), link
    confirmed_page = (dist / "findings" / "2026-12-08-mass-recovered.html").read_text()
    assert "../stages/stage_1.html" in confirmed_page
    assert "<p>First paragraph.</p>" in confirmed_page and "<p>Second paragraph.</p>" in confirmed_page
    assert "We stopped refitting stage_1." in confirmed_page

    # The first build records the initial state.
    feed = read_feed(dist)
    assert len(feed) == 1 and feed[0]["summary"] == "first build: 2 results — 2 completed"
    assert feed_path(dist) == tmp_path / "site.feed.jsonl"

    # One new completed and one new failed result: exactly one feed entry naming them.
    write_folder(root, prefix="obj_c", name="stage_1", seed=3)
    failed = root / "obj_d" / "stage_2" / ("d" * 32)
    failed.parent.mkdir(parents=True)
    write_status(failed, "failed", failure_class="oom")
    _index(root, index_dir)
    report = site(index_dir, dist, findings=findings)
    feed = read_feed(dist)
    assert len(feed) == 2
    entry = feed[1]
    assert entry["summary"] == "2 new or changed: stage_1 1 completed; stage_2 1 failed (oom)"
    assert entry["counts"] == {"stage_1": {"completed": 1}, "stage_2": {"failed (oom)": 1}}
    assert entry["built"].startswith(entry["date"])
    assert report.feed_entry == entry

    # Nothing new: nothing appended.
    _index(root, index_dir)
    report = site(index_dir, dist, findings=findings)
    assert len(read_feed(dist)) == 2 and report.feed_entry is None

    # Build notes show in the timeline, never styled as findings.
    timeline = _timeline(dist)
    assert timeline.count('class="note"') == 2
    assert "stage_2 1 failed (oom)" in timeline


def test_retracted_unresolved_and_escaping(project, tmp_path):
    directory = project / "wiki" / "project" / "findings"
    _finding(
        directory,
        "2026-12-01-old-claim.md",
        date="2026-12-01",
        claim="Old claim that did not hold.",
        status="retracted",
        drafted_by="human",
    )
    _finding(
        directory,
        "2026-12-02-evil.md",
        date="2026-12-02",
        claim="a < b & <script>x</script>",
        status="draft",
        drafted_by="human",
        evidence=[{"result": "nosuchid"}, {"stage": "no_stage"}, {"figure": "missing.png"}],
        body="<b>bold</b> & more",
    )
    dist = tmp_path / "site"
    report = site(_index(project / "output", tmp_path / "index"), dist, findings=directory)
    assert report.findings == 2 and report.drafts == 1 and report.problems == []

    timeline = _timeline(dist)
    assert "<s>Old claim that did not hold.</s>" in timeline and "retracted" in timeline
    assert "a &lt; b &amp; &lt;script&gt;x&lt;/script&gt;" in timeline
    assert "<script>" not in timeline
    evil_row = timeline[timeline.index("a &lt; b") :]
    evil_row = evil_row[: evil_row.index("</li>")]
    assert "draft" in evil_row and "agent draft" not in evil_row

    evil = (dist / "findings" / "2026-12-02-evil.html").read_text()
    assert "<script>" not in evil and "&lt;b&gt;bold&lt;/b&gt; &amp; more" in evil
    assert evil.count("not found") == 3
    assert "nosuchid" in evil and "no_stage" in evil and "missing.png" in evil
    for link in _links(dist / "findings" / "2026-12-02-evil.html"):
        assert (dist / "findings" / link).exists(), link


def test_figures(project, tmp_path):
    directory = project / "wiki" / "project" / "findings"
    figures = project / "results" / "figures"
    figures.mkdir(parents=True)
    (figures / "compare.png").write_bytes(b"\x89PNG compare")
    (figures / "notes.txt").write_text("not an image")
    (figures / "huge.png").write_bytes(b"\x89PNG" + b"0" * (5 * 1024**2))
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"\x89PNG outside")
    _finding(
        directory,
        "2026-12-03-figures.md",
        date="2026-12-03",
        claim="Figures.",
        status="confirmed",
        drafted_by="human",
        confirmed="2026-12-03",
        evidence=[
            {"figure": "results/figures/compare.png"},
            {"figure": "results/figures/notes.txt"},
            {"figure": "../outside.png"},
            {"figure": str(outside)},
            {"figure": "results/figures/huge.png"},
        ],
    )
    dist = tmp_path / "site"
    # project_root defaults to the folder holding wiki/.
    site(_index(project / "output", tmp_path / "index"), dist, findings=directory)

    copied = dist / "findings" / "2026-12-03-figures"
    assert sorted(path.name for path in copied.iterdir()) == ["compare.png"]
    assert (copied / "compare.png").read_bytes() == b"\x89PNG compare"
    page = (dist / "findings" / "2026-12-03-figures.html").read_text()
    assert 'src="2026-12-03-figures/compare.png"' in page
    assert page.count("not allowed") == 4
    assert "outside" not in "".join(path.name for path in dist.rglob("*"))

    # An explicit project root elsewhere: the relative figure no longer resolves.
    site(
        tmp_path / "index", dist, findings=directory, project_root=tmp_path / "elsewhere"
    )
    assert not copied.exists()

    # A finding removed from the folder: its page and figures are pruned.
    site(tmp_path / "index", dist, findings=directory)
    assert copied.exists()
    (directory / "2026-12-03-figures.md").unlink()
    site(tmp_path / "index", dist, findings=directory)
    assert not (dist / "findings").exists() or not any((dist / "findings").iterdir())


@pytest.mark.parametrize(
    "header, reason",
    [
        ({"claim": "c", "status": "draft", "drafted_by": "agent"}, "date"),
        ({"date": "2026-13-40", "claim": "c", "status": "draft", "drafted_by": "agent"}, "date"),
        ({"date": "2026-12-01", "claim": "c", "status": "maybe", "drafted_by": "agent"}, "status"),
        ({"date": "2026-12-01", "claim": "c", "status": "draft", "drafted_by": "bot"}, "drafted_by"),
        ({"date": "2026-12-01", "claim": "c", "status": "confirmed", "drafted_by": "agent"}, "confirmed"),
        ({"date": "2026-12-01", "claim": "c", "status": "draft", "drafted_by": "agent", "confirmed": "2026-12-02"}, "confirmed"),
        ({"date": "2026-12-01", "claim": "c", "status": "draft", "drafted_by": "agent", "evidence": [{"plot": "x"}]}, "evidence"),
        ({"date": "2026-12-01", "claim": "c", "status": "draft", "drafted_by": "agent", "colour": "red"}, "unknown"),
    ],
)
def test_malformed(tmp_path, header, reason):
    _finding(tmp_path, "2026-12-01-x.md", **header)
    findings, problems = load_findings(tmp_path)
    assert findings == [] and len(problems) == 1
    assert reason in problems[0][1]


def test_malformed_yaml_and_no_header(tmp_path):
    (tmp_path / "2026-12-01-a.md").write_text("---\ndate: [unclosed\n---\n")
    (tmp_path / "2026-12-01-b.md").write_text("no header at all\n")
    (tmp_path / "notes.md").write_text("ignored: not dated\n")
    findings, problems = load_findings(tmp_path)
    assert findings == [] and [name for name, _ in problems] == [
        "2026-12-01-a.md",
        "2026-12-01-b.md",
    ]


def test_publish_pass_through(project, findings, tmp_path):
    report = publish(
        project / "output", tmp_path / "index", tmp_path / "site", findings=findings
    )
    assert report.ok
    assert report.site.findings == 2
    assert (tmp_path / "site" / "findings" / "2026-12-09-subhalo-hint.html").is_file()
    assert len(read_feed(tmp_path / "site")) == 1
    record = json.loads((tmp_path / "site.publish.json").read_text())
    assert record["site_report"]["findings"] == 2
    assert record["site_report"]["problems"] == 1


def test_cli_flags(project, findings, tmp_path):
    root = project / "output"
    index_dir = _index(root, tmp_path / "index")
    assert (
        main(
            [
                "site", str(index_dir), str(tmp_path / "s1"),
                "--findings", str(findings), "--project-root", str(project),
            ]
        )
        == 0
    )
    assert (tmp_path / "s1" / "findings" / "2026-12-08-mass-recovered.html").is_file()
    assert (
        main(
            [
                "publish", str(root), "--index-dir", str(index_dir),
                "--site", str(tmp_path / "s2"), "--findings", str(findings),
            ]
        )
        == 0
    )
    assert (tmp_path / "s2" / "findings" / "2026-12-08-mass-recovered.html").is_file()


def test_campaign_publish_findings(tmp_path):
    from autofit.campaign import Campaign
    from test_autofit.campaign.conftest import write_campaign
    from test_autofit.campaign.test_publish_stage import _publish_stage, _with_stages

    path = write_campaign(tmp_path / "project")
    _with_stages(
        path,
        publish=_publish_stage(
            publish={
                "index_dir": "results/index",
                "site": "results/site",
                "findings": "wiki/project/findings",
            }
        ),
    )
    settings = Campaign.load(path).publish_settings("publish")
    assert settings["findings"] == path.parent / "wiki/project/findings"
    assert settings["project_root"] == path.parent

    _with_stages(
        path,
        publish=_publish_stage(
            publish={"index_dir": "results/index", "site": "results/site", "findings": 3}
        ),
    )
    raw = yaml.safe_load(path.read_text())
    errors = Campaign(raw, source=path).validate()
    assert any("publish.findings: must be a path" in e for e in errors)

    _with_stages(path, publish=_publish_stage())
    assert Campaign.load(path).publish_settings("publish")["findings"] is None
