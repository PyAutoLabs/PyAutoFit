import json
import os
import time
import zipfile

import numpy as np
import pytest

import autofit as af
from autofit.tools import util
from autofit.tools.util import open_atomic


class TestOpenAtomic:
    def test__successful_write_replaces_the_file(self, tmp_path):
        path = tmp_path / "f.json"
        path.write_text('{"old": 1}')

        with open_atomic(path) as f:
            json.dump({"new": 2}, f)

        assert json.loads(path.read_text()) == {"new": 2}

    def test__failed_write_leaves_the_original_intact(self, tmp_path):
        """
        The whole point. A plain ``open(path, "w+")`` truncates first, so a
        failure partway through destroys the previous file.
        """
        path = tmp_path / "f.json"
        path.write_text('{"old": 1}')

        with pytest.raises(TypeError):
            with open_atomic(path) as f:
                f.write('{"partial": ')
                raise TypeError("Object of type float32 is not JSON serializable")

        assert json.loads(path.read_text()) == {"old": 1}

    def test__failed_write_leaves_no_temp_file_behind(self, tmp_path):
        path = tmp_path / "f.json"
        path.write_text('{"old": 1}')

        with pytest.raises(TypeError):
            with open_atomic(path) as f:
                f.write("junk")
                raise TypeError

        assert [p.name for p in tmp_path.iterdir()] == ["f.json"]

    def test__keyboard_interrupt_also_cleans_up(self, tmp_path):
        """
        ``BaseException``, not ``Exception``: an interrupt mid-write leaves the
        same debris and must not leak a .tmp file either.
        """
        path = tmp_path / "f.json"
        path.write_text('{"old": 1}')

        with pytest.raises(KeyboardInterrupt):
            with open_atomic(path) as f:
                f.write("junk")
                raise KeyboardInterrupt

        assert json.loads(path.read_text()) == {"old": 1}
        assert [p.name for p in tmp_path.iterdir()] == ["f.json"]

    def test__creates_a_file_that_did_not_exist(self, tmp_path):
        path = tmp_path / "sub" / "f.json"

        with open_atomic(path) as f:
            json.dump({"a": 1}, f)

        assert json.loads(path.read_text()) == {"a": 1}

    def test__binary_mode(self, tmp_path):
        """``save_search_internal`` writes dill, so binary must work too."""
        path = tmp_path / "f.bin"

        with open_atomic(path, "wb") as f:
            f.write(b"\x00\x01")

        assert path.read_bytes() == b"\x00\x01"


class TestSaveJsonIsAtomic:
    def test__a_failed_save_json_does_not_destroy_the_previous_file(self):
        """
        The field sequence: a run writes a good summary, a later run dies while
        rewriting it, and the half-written file poisons every run after that.
        """
        paths = af.DirectoryPaths(name="atomic_save_json")
        paths._identifier = "id"

        paths.save_json(name="counters", object_dict={"clipped": 4})
        assert paths.load_json(name="counters") == {"clipped": 4}

        class Unserialisable:
            pass

        with pytest.raises(TypeError):
            paths.save_json(
                name="counters", object_dict={"clipped": Unserialisable()}
            )

        # Still readable, and still the OLD value -- not truncated.
        assert paths.load_json(name="counters") == {"clipped": 4}


class TestCorruptOutputDoesNotPoisonTheNextRun:
    def test__truncated_summary_lets_the_next_run_proceed(self):
        """
        End-to-end, because this bug is only visible across two runs.

        Before the fix the second run died with an opaque
        ``JSONDecodeError: Expecting value: line 1 column 13`` raised from
        inside an OPTIONAL likelihood sanity check, and kept dying on every
        rerun of the same name.
        """
        from autofit import example

        xvalues = np.arange(60)
        truth = example.Gaussian(centre=30.0, normalization=25.0, sigma=8.0)
        data = np.asarray(truth.model_data_from(xvalues=xvalues))
        noise_map = np.full(60, 1.0)

        def analysis():
            instance = example.Analysis(data=data, noise_map=noise_map)
            instance._use_jax = False
            return instance

        def model():
            built = af.Model(example.Gaussian)
            built.centre = af.UniformPrior(lower_limit=5.0, upper_limit=35.0)
            built.normalization = af.UniformPrior(
                lower_limit=10.0, upper_limit=40.0
            )
            built.sigma = af.UniformPrior(lower_limit=1.0, upper_limit=20.0)
            return built

        name = "corrupt_resume"

        search = af.LBFGS(name=name, maxiter=10)
        search.fit(model=model(), analysis=analysis())

        out = search.paths.output_path

        # The test config prunes output files after a run, so write the
        # corrupt state directly rather than depending on what survived. This
        # is the same half-written file a truncating "w+" leaves behind.
        summary = out / "files" / "samples_summary.json"
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text('{"partial": ')

        # Not `.completed` by rglob -- the marker's location is the paths
        # object's business, and an interrupted run never wrote it anyway.
        search.paths._has_completed_path.unlink(missing_ok=True)

        resumed = af.LBFGS(name=name, maxiter=10)
        assert not resumed.paths.is_complete, (
            "the second run must take the resume path, not be short-circuited "
            "as already-complete -- otherwise this asserts nothing"
        )

        # The regression: before the fix this raised JSONDecodeError out of an
        # optional sanity check, and did so on every rerun of the same name.
        result = resumed.fit(model=model(), analysis=analysis())

        assert result is not None

    def test__json_decode_error_is_a_value_error(self):
        """
        The crux of why this was missed. ``JSONDecodeError`` is neither a
        ``FileNotFoundError``, a ``TypeError`` nor a ``KeyError``, so it fell
        through every guard on the resume path.
        """
        assert issubclass(json.JSONDecodeError, ValueError)
        assert not issubclass(json.JSONDecodeError, (TypeError, KeyError))


def test__the_temporary_file_of_a_killed_writer_is_removed_by_a_later_one(tmp_path):
    """
    A killed writer leaves a file as large as the zip. It is removed once it is a day older than the zip a later
    writer makes. A younger one may be that of a live writer, here or on another machine.
    """
    folder = tmp_path / "output"
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    zip_path = tmp_path / "output.zip"

    def _write_member():
        util.write_zip_member(zip_path, "cache.bin", data=b"cache")

    for write in (lambda: util.zip_directory(folder), _write_member, _write_member):
        old, young, other = (
            tmp_path / f"output.zip.{name}.tmp" for name in ("123", "456", "restore")
        )
        another_zip = tmp_path / "another_output.zip.123.tmp"
        for path in (old, young, other, another_zip):
            path.write_bytes(b"partial")
            age = 3600.0 if path == young else 25 * 3600.0
            os.utime(path, (time.time() - age,) * 2)

        write()

        assert not old.exists()
        assert young.exists() and other.exists() and another_zip.exists()
        with zipfile.ZipFile(zip_path) as f:
            assert f.testzip() is None
            assert "a.txt" in f.namelist()


@pytest.mark.skipif(os.name == "nt", reason="Windows has no group permissions")
@pytest.mark.parametrize("arcname", ["new.json", "old.json"])
def test__write_zip_member__keeps_the_permissions_of_the_zip(arcname, tmp_path):
    """The group of a shared project must still be able to write to a zip that another member of it updated."""
    zip_path = tmp_path / "fit.zip"
    with zipfile.ZipFile(zip_path, "w") as f:
        f.writestr("old.json", "{}")

    zip_path.chmod(0o664)
    umask = os.umask(0o022)
    try:
        util.write_zip_member(zip_path, arcname, data=b"[]")
    finally:
        os.umask(umask)

    assert zip_path.stat().st_mode & 0o777 == 0o664


@pytest.mark.skipif(not hasattr(os, "chown"), reason="Windows has no groups")
def test__write_zip_member__keeps_the_group_of_the_zip(tmp_path, monkeypatch):
    """
    Without it, a zip which others may not read is lost to its owner when another member of the group adds to it.
    Only root can give a file any group, so the call is recorded, and refused as a shared filesystem may do.
    """
    zip_path = tmp_path / "fit.zip"
    with zipfile.ZipFile(zip_path, "w") as f:
        f.writestr("old.json", "{}")

    calls = []

    def chown(path, uid, gid):
        calls.append((uid, gid))
        raise PermissionError()

    monkeypatch.setattr(util.os, "chown", chown)
    util.write_zip_member(zip_path, "new.json", data=b"[]")

    assert calls == [(-1, zip_path.stat().st_gid)]
    with zipfile.ZipFile(zip_path) as f:
        assert sorted(f.namelist()) == ["new.json", "old.json"]
