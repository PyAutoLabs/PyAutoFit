"""
``autofit.export.publish``: index → site → upload with a publish record beside the
site, and the ``publish`` command line's exit codes.
"""
import json
import shlex
import sys

import pytest

from autofit.export.__main__ import main
from autofit.export.publish import publish, upload_arguments

from test_autofit.results.tree import write_zip

PY = shlex.quote(sys.executable)


@pytest.fixture(name="root")
def make_root(tmp_path):
    results_root = tmp_path / "output"
    write_zip(results_root, prefix="obj_a", name="stage_1", seed=1)
    write_zip(results_root, prefix="obj_b", name="stage_1", seed=2)
    return results_root


def _record(tmp_path):
    return json.loads((tmp_path / "site.publish.json").read_text())


def _history(tmp_path):
    return [json.loads(line) for line in (tmp_path / "site.publish.jsonl").read_text().splitlines()]


def test_ok_upload_substitutes_site_and_index(root, tmp_path):
    marker = tmp_path / "uploaded.txt"
    upload = (
        f"{PY} -c \"import sys, pathlib; pathlib.Path(sys.argv[3]).write_text("
        f"sys.argv[1] + '|' + sys.argv[2]); print('sent')\" {{site}} {{index}} {marker}"
    )
    report = publish(root, tmp_path / "index", tmp_path / "site", upload=upload)
    assert report.outcome == "ok" and report.upload_returncode == 0
    assert marker.read_text() == f"{tmp_path / 'site'}|{tmp_path / 'index'}"

    record = _record(tmp_path)
    assert record["outcome"] == "ok" and record["message"] is None
    assert record["index"]["new"] == 2
    assert record["site_report"]["results"] == 2 and record["site_report"]["written"] == 2
    assert record["site_report"]["bytes"] > 0
    assert set(record["durations_s"]) == {"index", "site", "upload"}
    assert record["upload"] == {
        "program": sys.executable.rsplit("/", 1)[-1],
        "returncode": 0,
        "output_tail": "sent\n",
    }
    assert record["started"] <= record["finished"]
    # The record sits beside the site, never in it.
    assert not (tmp_path / "site" / "site.publish.json").exists()

    publish(root, tmp_path / "index", tmp_path / "site")
    history = _history(tmp_path)
    assert len(history) == 2 and history[1]["upload"] is None
    assert history[1]["site_report"]["kept"] == 2


def test_failing_upload(root, tmp_path):
    upload = f"{PY} -c \"import sys; print('x' * 5000); print('boom'); sys.exit(4)\""
    report = publish(root, tmp_path / "index", tmp_path / "site", upload=upload)
    assert report.outcome == "upload_failed" and report.upload_returncode == 4
    record = _record(tmp_path)
    assert record["message"] == "upload exited 4"
    assert record["upload"]["output_tail"].endswith("boom\n")
    assert len(record["upload"]["output_tail"]) == 2048
    # The site was still built.
    assert (tmp_path / "site" / "index.html").exists()


def test_missing_upload_program(root, tmp_path):
    report = publish(root, tmp_path / "index", tmp_path / "site", upload="no_such_program_xyz {site}")
    assert report.outcome == "upload_failed" and report.upload_returncode is None
    assert "could not start" in _record(tmp_path)["message"]


def test_timed_out_upload(root, tmp_path):
    upload = f"{PY} -c \"import time; print('started', flush=True); time.sleep(30)\""
    report = publish(root, tmp_path / "index", tmp_path / "site", upload=upload, timeout_s=1)
    assert report.outcome == "upload_timeout"
    record = _record(tmp_path)
    assert record["outcome"] == "upload_timeout" and record["upload"]["returncode"] is None
    assert record["durations_s"]["upload"] < 30


def test_error_is_recorded(root, tmp_path):
    report = publish(root, tmp_path / "index", tmp_path / "site", hook="no.such.module:hook")
    assert report.outcome == "error" and report.message.startswith("site:")
    assert _record(tmp_path)["outcome"] == "error"


def test_upload_arguments():
    assert upload_arguments("rsync -a '{site}/' 'dest dir/{index}'", "/s", "/i") == [
        "rsync",
        "-a",
        "/s/",
        "dest dir//i",
    ]


def test_cli_exit_codes(root, tmp_path):
    common = [str(root), "--index-dir", str(tmp_path / "index"), "--site", str(tmp_path / "site")]
    assert main(["publish", *common]) == 0
    assert main(["publish", *common, "--upload", f"{PY} -c \"raise SystemExit(2)\""]) == 1
    assert main(["publish", *common, "--upload", f"{PY} -c \"import time; time.sleep(30)\"", "--timeout", "0.5"]) == 1
    assert main(["publish", *common, "--hook", "no.such.module:hook"]) == 2
    assert [entry["outcome"] for entry in _history(tmp_path)] == [
        "ok",
        "upload_failed",
        "upload_timeout",
        "error",
    ]


def test_two_sites_in_one_folder_keep_their_own_records(root, tmp_path):
    from autofit.export.publish import publish, read_record

    for name in ("site_a", "site_b"):
        publish([root], tmp_path / f"index_{name}", tmp_path / name, title=name)
    assert read_record(tmp_path / "site_a")["site"].endswith("site_a")
    assert read_record(tmp_path / "site_b")["site"].endswith("site_b")
