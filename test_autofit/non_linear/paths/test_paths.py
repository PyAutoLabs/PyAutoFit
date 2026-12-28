import pickle
import zipfile
from pathlib import Path

import pytest

import autofit as af
from autonerves.conf import output_path_for_test
from autofit.non_linear.paths.null import NullPaths


def test_null_paths():
    search = af.DynestyStatic()

    assert isinstance(search.paths, NullPaths)


class TestPathDecorator:
    @staticmethod
    def assert_paths_as_expected(paths):
        assert paths.name == "name"
        assert paths.path_prefix == ""

    def test_with_arguments(self):
        search = af.m.MockSearch()
        search.paths = af.DirectoryPaths(name="name")

        self.assert_paths_as_expected(search.paths)

    def test_positional(self):
        search = af.m.MockSearch("name")
        paths = search.paths

        assert paths.name == "name"

    def test_paths_argument(self):
        search = af.m.MockSearch()
        search.paths = af.DirectoryPaths(name="name")
        self.assert_paths_as_expected(search.paths)

    def test_combination_argument(self):
        search = af.m.MockSearch(
            "other",
        )
        search.paths = af.DirectoryPaths(name="name")
        self.assert_paths_as_expected(search.paths)


output_path = Path(__file__).parent / "path"


@pytest.fixture(name="model")
def make_model():
    return af.Model(af.ex.Gaussian)


@output_path_for_test(output_path)
def test_identifier_file(model):
    paths = af.DirectoryPaths()
    paths.model = model
    paths.search = af.DynestyStatic()
    paths.save_all({}, {})

    assert (output_path / paths.identifier / ".identifier").exists()


def test_serialize(model):
    paths = af.DirectoryPaths()
    paths.model = model

    pickled_paths = pickle.loads(pickle.dumps(paths))

    assert pickled_paths.model is not None


def test_unique_tag():
    paths = af.DirectoryPaths(unique_tag="unique_tag")
    assert "unique_tag" in paths.output_path.parts


class TestTestModeOutputPath:
    """
    PYAUTO_TEST_MODE must namespace the AutoFit output path so smoke
    runs cannot poison the cache for a later real run at the same
    paths. Regression for the "Fit Already Completed" silent skip.
    """

    def test_output_path_contains_test_mode_segment_when_env_set(
        self, monkeypatch
    ):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "2")
        paths = af.DirectoryPaths(name="name", path_prefix="prefix")
        assert "test_mode" in paths.output_path.parts

    def test_output_path_excludes_segment_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
        paths = af.DirectoryPaths(name="name", path_prefix="prefix")
        assert "test_mode" not in paths.output_path.parts

    def test_output_path_excludes_segment_when_level_zero(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "0")
        paths = af.DirectoryPaths(name="name", path_prefix="prefix")
        assert "test_mode" not in paths.output_path.parts

    def test_make_path_contains_segment_when_env_set(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "2")
        paths = af.DirectoryPaths(name="name", path_prefix="prefix")
        assert "test_mode" in paths._make_path().parts

    def test_make_path_excludes_segment_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
        paths = af.DirectoryPaths(name="name", path_prefix="prefix")
        assert "test_mode" not in paths._make_path().parts

    def test_make_path_excludes_segment_when_level_zero(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "0")
        paths = af.DirectoryPaths(name="name", path_prefix="prefix")
        assert "test_mode" not in paths._make_path().parts


def test__preserve_in_zip__file_survives_restore(tmp_path):
    import zipfile

    paths = af.DirectoryPaths(name="preserve_test", path_prefix=str(tmp_path))
    # The output directory is the primary store, so the loose copy stays put;
    # ``test__preserve_in_zip__removes_the_loose_copy_under_remove_files`` covers
    # the other setting.
    paths.remove_files = False

    files_path = Path(paths._files_path)
    files_path.mkdir(parents=True, exist_ok=True)
    (files_path / "samples_summary.json").write_text("{}")

    paths.zip_remove()
    assert Path(paths._zip_path).exists()

    # A post-completion cache write: on disk but not in the zip.
    cache_file = files_path / "cache_artifact.json"
    files_path.mkdir(parents=True, exist_ok=True)
    cache_file.write_text('{"cached": true}')

    paths.preserve_in_zip(cache_file)

    with zipfile.ZipFile(paths._zip_path) as f:
        assert "files/cache_artifact.json" in f.namelist()

    # Idempotent — appending again must not duplicate the member.
    paths.preserve_in_zip(cache_file)
    with zipfile.ZipFile(paths._zip_path) as f:
        assert f.namelist().count("files/cache_artifact.json") == 1

    # The restore cycle (rmtree + re-extract) keeps the preserved file.
    paths.restore()
    assert cache_file.exists()


def test__preserve_in_zip__removes_the_loose_copy_under_remove_files(tmp_path):
    """
    Under ``remove_files`` the zip is the search's only store, so once the file
    is a member the loose copy — and every directory it emptied, up to and
    including ``output_path`` — is removed. Left behind, that directory shadows
    the zip for ``Aggregator.from_directory`` and, carrying no ``.completed``
    file, silently drops the search under ``completed_only``.
    """
    import zipfile

    paths = af.DirectoryPaths(name="preserve_remove_test", path_prefix=str(tmp_path))
    paths.remove_files = True

    files_path = Path(paths._files_path)
    files_path.mkdir(parents=True, exist_ok=True)
    (files_path / "samples_summary.json").write_text("{}")

    paths.zip_remove()
    assert Path(paths._zip_path).exists()
    assert not Path(paths.output_path).exists()

    # A post-completion cache write recreates ``<search>/files/``.
    cache_file = Path(paths._files_path) / "cache_artifact.json"
    cache_file.write_text('{"cached": true}')

    paths.preserve_in_zip(cache_file)

    with zipfile.ZipFile(paths._zip_path) as f:
        assert f.read("files/cache_artifact.json") == b'{"cached": true}'

    assert not cache_file.exists()
    assert not files_path.exists()
    assert not Path(paths.output_path).exists()

    # The restore cycle still brings it back from the zip.
    paths.restore()
    assert cache_file.exists()


def test__preserve_in_zip__keeps_the_loose_copy_without_remove_files(tmp_path):
    """
    With ``remove_files`` unset the output directory is the primary store, so
    the loose copy is left where the writer put it.
    """
    paths = af.DirectoryPaths(name="preserve_keep_test", path_prefix=str(tmp_path))
    paths.remove_files = False

    files_path = Path(paths._files_path)
    files_path.mkdir(parents=True, exist_ok=True)
    (files_path / "samples_summary.json").write_text("{}")

    paths.zip_remove()
    assert Path(paths._zip_path).exists()

    cache_file = Path(paths._files_path) / "cache_artifact.json"
    cache_file.write_text('{"cached": true}')

    paths.preserve_in_zip(cache_file)

    assert cache_file.exists()
    assert cache_file.read_text() == '{"cached": true}'


@pytest.mark.parametrize("folder", ["files", "analyses/analysis_1/files"])
def test__read_preserved__from_disk_else_the_zip(tmp_path, folder):
    paths = af.DirectoryPaths(name="read_preserved", path_prefix=str(tmp_path))
    paths.remove_files = True
    (paths._files_path / "samples_summary.json").write_text("{}")
    cache_file = Path(paths.output_path) / folder / "cache.bin"

    assert paths.read_preserved(cache_file) is None

    paths.zip_remove()
    assert not Path(paths.output_path).exists()
    assert paths.read_preserved(cache_file) is None

    cache_file.parent.mkdir(parents=True)
    cache_file.write_bytes(b"first")
    paths.preserve_in_zip(cache_file)
    assert not cache_file.exists()

    # From the zip, extracting nothing.
    assert paths.read_preserved(cache_file) == b"first"
    assert not Path(paths.output_path).exists()

    # The same name in another folder is another file.
    assert paths.read_preserved(Path(paths.output_path) / "analyses/analysis_0/files/cache.bin") is None

    # A file on disk is the newer one.
    cache_file.parent.mkdir(parents=True)
    cache_file.write_bytes(b"second")
    assert paths.read_preserved(cache_file) == b"second"


def test__read_preserved__unreadable_zip_counts_as_absent(tmp_path):
    paths = af.DirectoryPaths(name="read_preserved_bad", path_prefix=str(tmp_path))
    cache_file = Path(paths.output_path) / "files" / "cache.bin"
    Path(paths._zip_path).parent.mkdir(parents=True)
    Path(paths._zip_path).write_bytes(b"not a zip")

    assert paths.read_preserved(cache_file) is None


@pytest.mark.parametrize("error", [NotImplementedError, RuntimeError])
def test__read_preserved__damaged_zip_directory_counts_as_absent(tmp_path, error):
    """
    A wrong byte can name an unsupported compression method, or mark a member as encrypted.

    The byte is wrong in the zip's directory and in the member's own header: from Python 3.14
    a compression method which differs between the two is a ``BadZipFile``.
    """
    paths = af.DirectoryPaths(name="read_preserved_damaged", path_prefix=str(tmp_path))
    cache_file = Path(paths.output_path) / "files" / "cache.bin"
    zip_path = Path(paths._zip_path)
    zip_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(zip_path, "w") as f:
        f.writestr("files/cache.bin", b"cached")

    data = bytearray(zip_path.read_bytes())
    entry = data.index(b"PK\x01\x02")
    header = data.index(b"PK\x03\x04")
    if error is NotImplementedError:
        data[entry + 10] = data[header + 8] = 99  # the compression method
    else:
        data[entry + 8] |= 1  # the flags: encrypted
        data[header + 6] |= 1
    zip_path.write_bytes(bytes(data))

    with pytest.raises(error):
        zipfile.ZipFile(zip_path).read("files/cache.bin")

    assert paths.read_preserved(cache_file) is None


def test__read_preserved__null_paths(tmp_path):
    from autofit.non_linear.paths.null import NullPaths

    assert NullPaths().read_preserved(tmp_path / "files" / "cache.bin") is None


def test__preserve_in_zip__replaces_stale_member(tmp_path):
    import zipfile

    paths = af.DirectoryPaths(name="preserve_replace_test", path_prefix=str(tmp_path))

    files_path = Path(paths._files_path)
    files_path.mkdir(parents=True, exist_ok=True)
    (files_path / "samples_summary.json").write_text("{}")

    cache_file = files_path / "cache_artifact.json"
    cache_file.write_text('{"cached": "stale"}')

    paths.zip_remove()
    assert Path(paths._zip_path).exists()

    # The cache was invalidated and recomputed: the member is already in the
    # zip, but its content has changed.
    files_path.mkdir(parents=True, exist_ok=True)
    cache_file.write_text('{"cached": "recomputed"}')
    paths.preserve_in_zip(cache_file)

    with zipfile.ZipFile(paths._zip_path) as f:
        assert f.namelist().count("files/cache_artifact.json") == 1
        assert f.read("files/cache_artifact.json") == b'{"cached": "recomputed"}'
        # The rewrite must not lose the members it copied across.
        assert f.read("files/samples_summary.json") == b"{}"

    # The restore cycle yields the recomputed bytes, not the stale ones.
    paths.restore()
    assert cache_file.read_text() == '{"cached": "recomputed"}'


def test__preserve_in_zip__identical_content_does_not_rewrite(tmp_path):
    paths = af.DirectoryPaths(name="preserve_identical_test", path_prefix=str(tmp_path))

    files_path = Path(paths._files_path)
    files_path.mkdir(parents=True, exist_ok=True)
    cache_file = files_path / "cache_artifact.json"
    cache_file.write_text('{"cached": true}')

    paths.zip_remove()
    before = Path(paths._zip_path).read_bytes()

    # Re-preserving a file whose content is unchanged leaves the archive
    # untouched, so the common resume path never pays for a rewrite.
    files_path.mkdir(parents=True, exist_ok=True)
    cache_file.write_text('{"cached": true}')

    paths.preserve_in_zip(cache_file)

    assert Path(paths._zip_path).read_bytes() == before


def test__preserve_in_zip__no_zip_is_a_no_op(tmp_path):
    paths = af.DirectoryPaths(name="preserve_noop_test", path_prefix=str(tmp_path))

    files_path = Path(paths._files_path)
    files_path.mkdir(parents=True, exist_ok=True)
    cache_file = files_path / "cache_artifact.json"
    cache_file.write_text('{"cached": true}')

    paths.preserve_in_zip(cache_file)

    assert not Path(paths._zip_path).exists()
    assert cache_file.exists()
