import json
import os
import re
import shutil
import textwrap
import zipfile
from pathlib import Path

import pytest

from autofit.export import SiteHook, site
from autofit.export.__main__ import main
from autofit.export.site import slug
from autofit.results import ResultsIndex
from autofit.tools.util import write_zip_member

from test_autofit.results.tree import (
    make_name_undecodable,
    write_folder,
    write_status,
    write_zip,
)

ALLOWED = {"model.results", "samples_summary.json", "status.json", "index.html"}

SUMMARY = {
    "type": "instance",
    "class_path": "autofit.non_linear.samples.summary.SamplesSummary",
    "arguments": {
        "log_evidence": 12.5,
        "max_log_likelihood_sample": {
            "type": "instance",
            "class_path": "autofit.non_linear.samples.sample.Sample",
            "arguments": {
                "log_likelihood": 20.0,
                "kwargs": {"type": "dict", "arguments": {"centre": 1.5}},
            },
        },
    },
}


def _decorate(output_path, extra_png=None):
    """
    The products of a real fit folder: some allow-listed, some never shipped.
    """
    (output_path / "model.results").write_text("Maximum Log Likelihood 20.0\n")
    (output_path / "files" / "samples_summary.json").write_text(json.dumps(SUMMARY))
    (output_path / "search.log").write_text("log")
    (output_path / "image" / "dataset.png").write_bytes(b"\x89PNG data")
    (output_path / "image" / "model.fits").write_bytes(b"SIMPLE")
    if extra_png:
        (output_path / "image" / extra_png).write_bytes(b"\x89PNG extra")
    return output_path


def _index(root, tmp_path):
    index_dir = tmp_path / "index"
    ResultsIndex(root, index_dir=index_dir).update()
    return index_dir


@pytest.fixture(name="results_root")
def make_results_root(tmp_path):
    root = tmp_path / "output"
    root.mkdir()
    return root


@pytest.fixture(name="tree")
def make_tree(results_root):
    a = _decorate(write_folder(results_root, prefix="obj_a", name="stage_1", seed=1))
    b = _decorate(write_folder(results_root, prefix="obj_b", name="stage_1", seed=2))
    c = _decorate(write_folder(results_root, prefix="obj_a", name="stage_2", seed=3))
    z = write_zip(results_root, prefix="obj_z", name="stage_1", seed=4)
    write_zip_member(f"{z}.zip", "image/subplot_fit.png", data=b"\x89PNG zip")
    write_zip_member(f"{z}.zip", "model.results", data=b"zip model")
    failed = results_root / "obj_f" / "stage_1" / ("f" * 32)
    failed.parent.mkdir(parents=True)
    write_status(failed, "failed", failure_class="bad_input")
    return {"a": a, "b": b, "c": c, "z": z, "failed": failed}


def _files(directory):
    return {
        str(path.relative_to(directory)): path.stat().st_mtime_ns
        for path in sorted(Path(directory).rglob("*"))
        if path.is_file()
    }


def _ids(dist):
    return json.loads((dist / "site.json").read_text())["results"]


def _id_of(dist, output_path):
    return next(
        key
        for key, entry in _ids(dist).items()
        if not Path(entry["output_path"]).is_absolute()
        and Path(output_path).as_posix().endswith("/" + entry["output_path"])
    )


def test_site_json_records_index_folder_name(tree, results_root, tmp_path):
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist, title="Witness")

    document = json.loads((dist / "site.json").read_text())
    assert not Path(document["index_dir"]).is_absolute()
    assert document["index_dir"] == "index"
    assert str(tmp_path) not in document["index_dir"]


def _leaky_status(output_path):
    """
    A status record as a real run writes it: absolute paths, some nested.
    """
    status = Path(f"{output_path}.status.json")
    record = json.loads(status.read_text()) if status.is_file() else {"state": "completed"}
    record.update(
        {
            "zip": f"{output_path}.zip",
            "zip_complete": True,
            "bytes": 123,
            "dataset_identity": str(output_path / "files" / "dataset_identity.json"),
            "nested": {
                "paths": [str(output_path / "image"), "relative/with/slash"],
                "elsewhere": "/mnt/ral/user/run/output/slacs/x.zip",
                "windows": "C:\\Users\\someone\\Workspace\\run\\fit.zip",
            },
            "url": "https://example.org/a/b",
        }
    )
    status.write_text(json.dumps(record))


def test_no_local_path_reaches_the_site(tree, results_root, tmp_path):
    _leaky_status(tree["a"])
    index_dir = _index(results_root, tmp_path)
    findings = tmp_path / "wiki" / "project" / "findings"
    findings.mkdir(parents=True)
    (tmp_path / "figure.png").write_bytes(b"\x89PNG figure")
    (findings / "2026-12-08-paths.md").write_text(
        "---\n"
        "date: 2026-12-08\n"
        "claim: Figures named by absolute paths.\n"
        "status: confirmed\n"
        "drafted_by: human\n"
        "confirmed: 2026-12-09\n"
        "evidence:\n"
        f"- figure: {tmp_path / 'figure.png'}\n"
        f"- figure: {tmp_path / 'missing.png'}\n"
        "---\n"
        "Body.\n"
    )
    dist = tmp_path / "site"
    report = site(index_dir, dist, title="Witness", findings=findings)
    assert report.findings == 1 and report.problems == []

    document = json.loads((dist / "site.json").read_text())
    for entry in document["results"].values():
        assert not Path(entry["output_path"]).is_absolute()
        assert entry["output_path"].startswith("output/obj_")
    assert (dist / "findings" / "2026-12-08-paths" / "figure.png").is_file()

    local = (str(tmp_path), str(tmp_path.resolve()), "/mnt/ral", "C:\\Users")
    for path in dist.rglob("*"):
        if path.is_file():
            text = path.read_bytes().decode("utf-8", errors="ignore")
            assert not any(prefix in text for prefix in local), path

    a_dir = dist / "results" / _id_of(dist, tree["a"])
    status = json.loads((a_dir / "status.json").read_text())
    shown = document["results"][_id_of(dist, tree["a"])]["output_path"]
    assert status["zip"] == f"{shown}.zip"
    assert status["dataset_identity"] == f"{shown}/files/dataset_identity.json"
    assert status["nested"]["paths"] == [f"{shown}/image", "relative/with/slash"]
    assert status["nested"]["elsewhere"] == "run/output/slacs/x.zip"
    assert status["nested"]["windows"] == "someone/Workspace/run/fit.zip"
    assert status["url"] == "https://example.org/a/b"
    assert status["zip_complete"] is True and status["bytes"] == 123
    page = (a_dir / "index.html").read_text()
    assert f"{shown}/files/dataset_identity.json" in page
    assert "https://example.org/a/b" in page


def test_rebuild_rewrites_an_unscrubbed_status_record(tree, results_root, tmp_path):
    _leaky_status(tree["a"])
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist)
    path = dist / "site.json"
    document = json.loads(path.read_text())
    a_id = _id_of(dist, tree["a"])
    # As a build before the scrub wrote it: relative output_path, raw status record.
    for entry in document["results"].values():
        del entry["scrubbed"]
    path.write_text(json.dumps(document))
    copied = dist / "results" / a_id / "status.json"
    copied.write_bytes(Path(f"{tree['a']}.status.json").read_bytes())
    page = dist / "results" / a_id / "index.html"
    page.write_text(page.read_text() + str(tree["a"]))

    report = site(index_dir, dist)
    assert sorted(report.written) == sorted(document["results"])
    assert report.kept == []
    assert str(tmp_path) not in copied.read_text()
    assert str(tmp_path) not in page.read_text()

    report = site(index_dir, dist)
    assert report.written == []


def test_rebuild_over_an_older_absolute_output_path(tree, results_root, tmp_path):
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist)
    path = dist / "site.json"
    document = json.loads(path.read_text())
    a_id = _id_of(dist, tree["a"])
    # As an older build wrote it: the absolute folder, on the page too.
    document["results"][a_id]["output_path"] = str(tree["a"])
    path.write_text(json.dumps(document))
    page = dist / "results" / a_id / "index.html"
    page.write_text(page.read_text() + str(tree["a"]))

    report = site(index_dir, dist)
    assert report.written == [a_id]
    assert str(tmp_path) not in page.read_text()
    assert _id_of(dist, tree["a"]) == a_id
    assert sorted(report.kept) == sorted(set(document["results"]) - {a_id})


def test_witness(tree, results_root, tmp_path):
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    report = site(index_dir, dist, title="Witness")

    assert len(report.written) == 5
    document = json.loads((dist / "site.json").read_text())
    assert document["schema"] == 1
    assert document["title"] == "Witness"
    assert document["index_hash"]
    assert (dist / "index.html").is_file()
    assert (dist / "assets" / "site.css").is_file()

    for obj in ("obj_a", "obj_b", "obj_z", "obj_f"):
        assert (dist / "objects" / obj / "index.html").is_file(), obj
    assert (dist / "objects" / "obj_a" / "stage_1.html").is_file()
    assert (dist / "objects" / "obj_a" / "stage_2.html").is_file()
    assert (dist / "stages" / "stage_1.html").is_file()
    for key in document["results"]:
        assert (dist / "results" / key / "index.html").is_file()

    zip_id = _id_of(dist, tree["z"])
    assert (dist / "results" / zip_id / "image" / "subplot_fit.png").read_bytes() == (
        b"\x89PNG zip"
    )
    assert (dist / "results" / zip_id / "model.results").read_text() == "zip model"

    project = (dist / "index.html").read_text()
    assert "failed" in project and "bad_input" in project
    obj_f = (dist / "objects" / "obj_f" / "index.html").read_text()
    assert "failed" in obj_f and "bad_input" in obj_f
    failed_id = _id_of(dist, tree["failed"])
    assert (dist / "results" / failed_id / "status.json").is_file()

    # Nothing outside the allow-list is ever copied.
    for path in (dist / "results").rglob("*"):
        if path.is_file():
            relative = path.relative_to(dist / "results").parts[1:]
            assert (
                len(relative) == 1 and relative[0] in ALLOWED
            ) or (
                len(relative) == 2 and relative[0] == "image" and relative[1].endswith(".png")
            ), path
    a_id = _id_of(dist, tree["a"])
    assert sorted(_files(dist / "results" / a_id)) == [
        "image/dataset.png",
        "image/fit.png",
        "index.html",
        "model.results",
        "samples_summary.json",
    ]
    # Pages link only inside the site, never into output/.
    for page in dist.rglob("*.html"):
        for link in re.findall(r'(?:href|src)="([^"]*)"', page.read_text()):
            assert not link.startswith(("/", "file:", "http")), (page, link)
            assert (page.parent / link).resolve().is_relative_to(dist.resolve()), link
            assert (page.parent / link).exists(), (page, link)

    # Change one result and rebuild: only its tree is rewritten.
    before = {key: _files(dist / "results" / key) for key in document["results"]}
    summary = tree["b"] / "files" / "samples_summary.json"
    summary.write_text(json.dumps({**SUMMARY, "changed": True}))
    (tree["b"] / "image" / "new.png").write_bytes(b"\x89PNG new")
    stamp = summary.stat().st_mtime_ns + 10**9
    os.utime(summary, ns=(stamp, stamp))
    ResultsIndex(results_root, index_dir=index_dir).update()

    report = site(index_dir, dist)
    b_id = _id_of(dist, tree["b"])
    assert report.written == [b_id]
    assert len(report.kept) == 4
    for key, files in before.items():
        if key != b_id:
            assert _files(dist / "results" / key) == files, key
    assert (dist / "results" / b_id / "image" / "new.png").is_file()
    assert "changed" in (dist / "results" / b_id / "samples_summary.json").read_text()
    # The page of an object that did not change keeps its mtime.
    assert report.pages_unchanged > 0


def test_library_gaps(tree, results_root, tmp_path):
    index_dir = _index(results_root, tmp_path)
    path = tmp_path / "lib.yaml"
    path.write_text(
        textwrap.dedent(
            f"""
            name: witness_lib
            roots: [{results_root}]
            datasets: [obj_a, obj_b, obj_f, obj_missing]
            searches:
              stage_1: [image]
            """
        )
    )
    dist = tmp_path / "site"
    site(index_dir, dist, library=path)
    project = (dist / "index.html").read_text()
    assert "witness_lib" in project
    assert "obj_missing" in project and "no_result" in project
    assert "not_completed:failed" in project
    assert json.loads((dist / "site.json").read_text())["library"] == "witness_lib"
    # The index is read, never updated.
    assert not (results_root / ".autofit_index").exists()


class _Hook(SiteHook):
    def stage_order(self, stages):
        return sorted(stages, reverse=True)

    def object_sections(self, obj, records):
        return [("Extra block", f"<p>extra for {len(records)} results</p>")]


def test_custom_hook(tree, results_root, tmp_path):
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist, hook=_Hook())
    page = (dist / "objects" / "obj_a" / "index.html").read_text()
    assert page.index("stage_2") < page.index("stage_1")
    assert "Extra block" in page and "extra for 2 results" in page


def test_hook_from_cli_string(tree, results_root, tmp_path):
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    code = main(
        ["site", str(index_dir), str(dist), "--hook", f"{__name__}:_Hook"]
    )
    assert code == 0
    assert "Extra block" in (dist / "objects" / "obj_a" / "index.html").read_text()


def test_escaping_and_slugs(results_root, tmp_path):
    odd = write_folder(results_root, prefix="slacs0946+1006", name="subhalo[luminous]", seed=7)
    _decorate(odd)
    evil = write_folder(results_root, prefix="a<b>", name="x&y", seed=8)
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist)

    names = [path.name for path in dist.rglob("*")]
    for name in names:
        assert not set(name) & set("[]+<>&"), name
    project = (dist / "index.html").read_text()
    assert "slacs0946+1006" in project
    assert "a&lt;b&gt;" in project
    assert "a<b>" not in project
    stage_pages = list((dist / "stages").glob("*.html"))
    assert any("subhalo[luminous]" in page.read_text() for page in stage_pages)
    assert any("x&amp;y" in page.read_text() for page in stage_pages)
    assert evil


def test_removed_result_pruned(tree, results_root, tmp_path):
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist)
    b_id = _id_of(dist, tree["b"])
    assert (dist / "objects" / "obj_b" / "index.html").is_file()

    shutil.rmtree(tree["b"])
    ResultsIndex(results_root, index_dir=index_dir).update()
    report = site(index_dir, dist)

    assert report.removed == [b_id]
    assert not (dist / "results" / b_id).exists()
    assert not (dist / "objects" / "obj_b").exists()
    assert b_id not in _ids(dist)


def test_force_rewrites_everything(tree, results_root, tmp_path):
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist)
    report = site(index_dir, dist, force=True)
    assert len(report.written) == 5 and not report.kept


def test_cli(tree, results_root, tmp_path):
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    assert main(["site", str(index_dir), str(dist), "--title", "T"]) == 0
    assert (dist / "index.html").is_file()
    assert main(["site", str(tmp_path / "nowhere"), str(tmp_path / "s2")]) == 2


def test_stages_in_run_order(results_root, tmp_path):
    # Named against the alphabet: run order, not names, decides.
    for name, updated, seed in (
        ("z_first", "2026-01-01T00:00:00+00:00", 11),
        ("m_second", "2026-01-02T00:00:00+00:00", 12),
        ("a_third", "2026-01-03T00:00:00+00:00", 13),
    ):
        output_path = write_folder(results_root, prefix="obj_r", name=name, seed=seed)
        write_status(output_path, "completed", updated=updated)
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist)

    project = (dist / "index.html").read_text()
    stages = project[project.index("<h2>Stages</h2>") :]
    assert stages.index("z_first") < stages.index("m_second") < stages.index("a_third")
    header = stages[stages.index("<thead>") : stages.index("</thead>")]
    assert header.index("z_first") < header.index("m_second") < header.index("a_third")
    obj = (dist / "objects" / "obj_r" / "index.html").read_text()
    assert obj.index("z_first") < obj.index("m_second") < obj.index("a_third")


def _sigma_summary(values):
    """
    A ``samples_summary.json`` in the ``to_dict`` shape: ``values`` maps each
    parameter to ``(median, lower, upper)``.
    """
    return {
        "type": "instance",
        "class_path": "autofit.non_linear.samples.summary.SamplesSummary",
        "arguments": {
            "log_evidence": -100.25,
            "values_at_sigma_3": {
                "type": "dict",
                "arguments": {
                    name: {"type": "tuple", "values": [lower, upper]}
                    for name, (_, lower, upper) in values.items()
                },
            },
            "median_pdf_sample": {
                "type": "instance",
                "class_path": "autofit.non_linear.samples.sample.Sample",
                "arguments": {
                    "log_likelihood": -90.5,
                    "kwargs": {
                        "type": "dict",
                        "arguments": {name: median for name, (median, _, _) in values.items()},
                    },
                },
            },
            "max_log_likelihood_sample": {
                "type": "instance",
                "class_path": "autofit.non_linear.samples.sample.Sample",
                "arguments": {"log_likelihood": -88.75, "kwargs": {"type": "dict", "arguments": {}}},
            },
        },
    }


class _CapHook(SiteHook):
    gallery_max_parameters = 3


def test_stage_fit_gallery(results_root, tmp_path):
    small = {
        "galaxies.lens.mass.einstein_radius": (1.41, 1.39, 1.43),
        "galaxies.lens.mass.slope": (2.05, 1.95, 2.15),
    }
    big = {f"galaxies.lens.light.p_{i}": (float(i), i - 0.5, i + 0.5) for i in range(5)}
    paths = {}
    for seed, (obj, values) in enumerate(
        (("obj10", small), ("obj2", big), ("obj1", small)), start=20
    ):
        output_path = write_folder(results_root, prefix=obj, name="mass[1]", seed=seed)
        (output_path / "files" / "samples_summary.json").write_text(
            json.dumps(_sigma_summary(values))
        )
        paths[obj] = output_path
    # A result with no summary at all.
    write_folder(results_root, prefix="obj3", name="mass[1]", seed=30)
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist, hook=_CapHook())

    pages = [dist / "stages" / f"{slug('mass[1]')}.html"]
    assert pages[0].is_file()
    gallery = pages[0].read_text()
    rows = gallery.split('<div class="row">')[1:]
    assert [re.search(r">(obj\d+)</a>", row).group(1) for row in rows] == [
        "obj1",
        "obj2",
        "obj3",
        "obj10",
    ]
    by_obj = {re.search(r">(obj\d+)</a>", row).group(1): row for row in rows}
    for obj in ("obj1", "obj10"):
        row = by_obj[obj]
        assert '<table class="sigma">' in row
        assert 'title="galaxies.lens.mass.einstein_radius">einstein_radius<' in row
        assert "1.41" in row and "[1.39, 1.43]" in row
        assert "[1.95, 2.15]" in row
        assert "-100.25" in row and "-88.75" in row
    assert '<table class="sigma">' not in by_obj["obj2"]
    assert "5 parameters" in by_obj["obj2"]
    assert f'href="../results/{_id_of(dist, paths["obj2"])}/index.html">model.results' in (
        by_obj["obj2"]
    )
    assert "No samples summary" in by_obj["obj3"]

    stage_slug = pages[0].stem
    obj_stage = (dist / "objects" / "obj1" / f"{stage_slug}.html").read_text()
    assert f'href="../../stages/{stage_slug}.html">All objects at this stage' in obj_stage
    obj_index = (dist / "objects" / "obj1" / "index.html").read_text()
    assert f'href="../../stages/{stage_slug}.html">all objects' in obj_index

    # A rebuild that keeps every result still renders the tables.
    report = site(index_dir, dist, hook=_CapHook())
    assert not report.written
    assert pages[0].read_text() == gallery


def test_default_gallery_cap():
    assert SiteHook.gallery_max_parameters == 30


def _superseded_pair(results_root):
    """
    Two fits of one key: the older is superseded, and the index's reason for it names
    the newer one's absolute folder.
    """
    old = write_folder(results_root, prefix="obj_s", name="stage_1", seed=21)
    write_status(old, "completed", updated="2026-01-01T00:00:00+00:00")
    new = write_folder(results_root, prefix="obj_s", name="stage_1", seed=22)
    write_status(new, "completed", updated="2026-01-02T00:00:00+00:00")
    return old, new


def test_superseded_reason_shows_no_absolute_path(results_root, tmp_path):
    old, new = _superseded_pair(results_root)
    index_dir = _index(results_root, tmp_path)
    reasons = [r.reason for r in ResultsIndex(results_root, index_dir=index_dir).records()]
    assert any(reason and str(new) in reason for reason in reasons)

    dist = tmp_path / "site"
    site(index_dir, dist)

    entry = _ids(dist)[_id_of(dist, old)]
    shown_new = _ids(dist)[_id_of(dist, new)]["output_path"]
    assert entry["state"] == "superseded"
    assert entry["reason"] == f"a later result of the same key: {shown_new}"
    assert shown_new.startswith("output/")
    for path in dist.rglob("*"):
        if path.is_file():
            text = path.read_bytes().decode("utf-8", errors="ignore")
            assert str(tmp_path) not in text, path
            assert str(tmp_path.resolve()) not in text, path
    page = (dist / "results" / _id_of(dist, old) / "index.html").read_text()
    assert shown_new in page

    # The index itself keeps the absolute path.
    reasons = [r.reason for r in ResultsIndex(results_root, index_dir=index_dir).records()]
    assert any(reason and str(new) in reason for reason in reasons)


def test_scrub_text():
    from autofit.export.site import _scrub_text

    root = "/data/run/output"
    assert _scrub_text(None, root) is None
    assert _scrub_text("", root) == ""
    assert _scrub_text("see https://example.org/a/b", root) == "see https://example.org/a/b"
    assert _scrub_text("file:///c/d and rel/a/b", root) == "file:///c/d and rel/a/b"
    assert _scrub_text("a / b and 1/2", root) == "a / b and 1/2"
    assert (
        _scrub_text(
            "a: /data/run/output/x/y, then (/elsewhere/p/q/r/s/t). 'C:\\Users\\J\\w\\fit.zip'",
            root,
        )
        == "a: output/x/y, then (q/r/s/t). 'Users/J/w/fit.zip'"
    )
    assert _scrub_text("/data/run/output/x.", root) == "output/x."
    assert _scrub_text("key:/data/run/output/x", root) == "key:output/x"


def test_rebuild_rewrites_results_scrubbed_before_text(results_root, tmp_path):
    old, new = _superseded_pair(results_root)
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist)
    path = dist / "site.json"
    document = json.loads(path.read_text())
    old_id = _id_of(dist, old)
    # As a build with marker 1 wrote it: the reason's absolute path on the page.
    for entry in document["results"].values():
        entry["scrubbed"] = 1
    path.write_text(json.dumps(document))
    page = dist / "results" / old_id / "index.html"
    page.write_text(page.read_text() + str(new))

    report = site(index_dir, dist)
    assert sorted(report.written) == sorted(document["results"])
    assert report.kept == []
    assert str(tmp_path) not in page.read_text()

    report = site(index_dir, dist)
    assert report.written == []


def _record(**kwargs):
    from autofit.results.record import ResultRecord

    kwargs.setdefault("root", "/r/output")
    kwargs.setdefault("state", "completed")
    return ResultRecord(**kwargs)


def test_grid_cells_group_under_their_grid_stage():
    hook = SiteHook()
    cell = _record(
        output_path="/r/output/obj/subhalo[1]_[grid]/038d/cell_a/aaaa",
        name="subhalo[1]_[grid]/038d/cell_a",
        unique_tag="obj",
        path_prefix="obj",
    )
    assert hook.stage_of(cell) == "subhalo[1]_[grid]"
    assert hook.variant_of(cell) == "038d/cell_a"

    prefixed = _record(
        output_path="/r/output/obj/fixed/subhalo[1]_[grid]/038d/cell_a/aaaa",
        name="subhalo[1]_[grid]/038d/cell_a",
        unique_tag="obj",
        path_prefix="obj/fixed",
    )
    assert hook.variant_of(prefixed) == "fixed/038d/cell_a"

    parent = _record(
        output_path="/r/output/obj/subhalo[1]_[grid]/038d",
        name="subhalo[1]_[grid]",
        unique_tag="obj",
        path_prefix="obj",
    )
    assert hook.stage_of(parent) == "subhalo[1]_[grid]"
    assert hook.variant_of(parent) == ""


def test_flat_name_stage_and_variant_unchanged():
    hook = SiteHook()
    flat = _record(
        output_path="/r/output/obj/fixed/stage_1/aaaa",
        name="stage_1",
        unique_tag="obj",
        path_prefix="obj/fixed",
    )
    assert hook.stage_of(flat) == "stage_1"
    assert hook.variant_of(flat) == "fixed"
    bare = _record(output_path="/r/output/obj/stage_1/aaaa", unique_tag="obj")
    assert hook.stage_of(bare) == "stage_1"
    assert hook.variant_of(bare) == ""


def test_grid_search_builds_one_stage_page(results_root, tmp_path):
    grid = "subhalo[1]_[grid]"
    parent = write_folder(results_root, prefix="obj_g", name=grid, seed=31)
    write_status(parent, "completed", updated="2026-01-02T00:00:00+00:00")
    cells = []
    for i in range(4):
        cell = write_folder(
            results_root, prefix="obj_g", name=f"{grid}/{parent.name}/cell_{i}", seed=40 + i
        )
        write_status(cell, "completed", updated=f"2026-01-01T0{i}:00:00+00:00")
        cells.append(cell)
    index_dir = _index(results_root, tmp_path)
    dist = tmp_path / "site"
    site(index_dir, dist)

    documents = _ids(dist)
    assert len(documents) == 5
    assert {entry["stage"] for entry in documents.values()} == {grid}
    assert sorted(entry["variant"] for entry in documents.values()) == [""] + [
        f"{parent.name}/cell_{i}" for i in range(4)
    ]
    assert [path.name for path in (dist / "stages").iterdir()] == [f"{slug(grid)}.html"]
    assert sorted(path.name for path in (dist / "objects" / "obj_g").iterdir()) == sorted(
        ["index.html", f"{slug(grid)}.html"]
    )
    # The gallery shows one row per object: its latest finished result, the parent.
    gallery = (dist / "stages" / f"{slug(grid)}.html").read_text()
    assert gallery.count("../objects/obj_g/") == 1
    assert f"../results/{_id_of(dist, parent)}/index.html" in gallery
    stage_page = (dist / "objects" / "obj_g" / f"{slug(grid)}.html").read_text()
    for cell in cells:
        assert f"../../results/{_id_of(dist, cell)}/index.html" in stage_page


def test_a_damaged_member_is_left_out_of_the_site(results_root, tmp_path, caplog):
    """
    An index made without ``verify`` holds a zip with a damaged member as completed, so the
    site is the first to read it.
    """
    output_path = write_zip(results_root, prefix="obj_a", name="stage_1", seed=1)
    zip_path = Path(f"{output_path}.zip")
    write_zip_member(
        zip_path,
        "model.results",
        data=b"result " * 300,
        compress_type=zipfile.ZIP_DEFLATED,
    )
    with zipfile.ZipFile(zip_path) as f:
        start = f.getinfo("model.results").header_offset
    start += zipfile.sizeFileHeader + len("model.results")
    data = bytearray(zip_path.read_bytes())
    data[start : start + 6] = b"\xff" * 6
    zip_path.write_bytes(bytes(data))

    index_dir = tmp_path / "index"
    ResultsIndex(results_root, index_dir=index_dir, verify=False).update()
    dist = tmp_path / "site"
    site(index_dir, dist, title="Damaged")

    result = dist / "results" / _id_of(dist, output_path)
    assert (result / "image" / "fit.png").read_bytes() == b"\x89PNG"
    assert (result / "samples_summary.json").exists()
    assert not (result / "model.results").exists()
    assert "cannot read model.results" in caplog.text
    assert "error: Error -3" in caplog.text


def test_a_zip_damaged_after_it_was_indexed_does_not_stop_the_site(
    results_root, tmp_path, caplog
):
    output_path = write_zip(results_root, prefix="obj_a", name="stage_1", seed=1)
    index_dir = _index(results_root, tmp_path)
    make_name_undecodable(f"{output_path}.zip")

    dist = tmp_path / "site"
    site(index_dir, dist, title="Damaged")

    assert _id_of(dist, output_path)
    assert "cannot list" in caplog.text and "UnicodeDecodeError" in caplog.text
