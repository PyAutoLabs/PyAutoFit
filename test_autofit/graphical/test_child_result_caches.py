"""
Where a result's derived caches are kept (`Result.cache_files_path`): the fit's own `files/`, or for each child of a
graph fit its own `analyses/analysis_<i>/files`. The children share one `paths`, so a cache in the fit's `files/`
hands the first child's values to every other child.
"""
import pickle
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest

from autonerves import conf
from autonerves.conf import with_config

import autofit as af
from autofit.non_linear.paths.null import NullPaths


def _factor(value):
    model = af.Model(
        af.ex.Gaussian,
        centre=af.UniformPrior(lower_limit=0.0, upper_limit=10.0),
        normalization=value,
        sigma=1.0,
    )
    return af.AnalysisFactor(
        prior_model=model,
        analysis=af.ex.Analysis(
            data=af.ex.Gaussian(centre=5.0, normalization=value, sigma=1.0)(np.arange(10)),
            noise_map=np.full(10, 0.1),
            use_jax=False,
        ),
    )


def _graph(hierarchical=False):
    factors = [_factor(1.0), _factor(2.0)]
    if hierarchical:
        parent = af.HierarchicalFactor(
            af.GaussianPrior,
            mean=af.GaussianPrior(mean=5.0, sigma=1.0),
            sigma=af.GaussianPrior(mean=5.0, sigma=0.1),
        )
        for factor in factors:
            parent.add_drawn_variable(factor.prior_model.centre)
        factors.insert(1, parent)
    return af.FactorGraphModel(*factors)


def _fit(name, graph, remove_files=False):
    search = af.Drawer(name=name, total_draws=3)
    search.paths.remove_files = remove_files
    return search.fit(model=graph.global_prior_model, analysis=graph)


@pytest.mark.parametrize("hierarchical", [False, True])
@with_config("general", "output", "remove_files", value=False)
def test__children_have_their_own_folder_and_the_fits_paths(
    output_directory, hierarchical
):
    for _ in range(2):  # a fresh fit, then the same fit resumed
        result = _fit(f"child_caches_{hierarchical}", _graph(hierarchical))
        output_path = Path(result.paths.output_path)

        assert len(result) == (4 if hierarchical else 2)
        for index, child in enumerate(result):
            assert child.sub_analysis_name == f"analyses/analysis_{index}"
            assert child.cache_files_path == (
                output_path / f"analyses/analysis_{index}/files"
            )
            # The samples and the search's state are the fit's, so ``paths`` still is.
            assert child.paths is result.paths

        # It is the folder the analysis' other output is written to.
        sub_paths = result.paths.for_sub_analysis("analyses/analysis_1")
        assert result[1].cache_files_path == sub_paths._files_path

        # The fit's own result reads as its first child's.
        assert result.cache_files_path == result[0].cache_files_path


@with_config("general", "output", "remove_files", value=False)
def test__fit_of_one_analysis_keeps_its_files_folder(output_directory):
    factor = _factor(1.0)
    result = af.Drawer(name="single_cache", total_draws=3).fit(
        model=factor.prior_model, analysis=factor.analysis
    )
    assert result.sub_analysis_name is None
    assert result.cache_files_path == result.paths._files_path


def test__looking_for_a_cache_creates_no_folder(output_directory):
    result = _fit("no_folder", _graph(), remove_files=True)

    assert not Path(result.paths.output_path).exists()
    assert not result[1].cache_files_path.exists()
    assert not Path(result.paths.output_path).exists()


def test__a_result_without_output_does_not_cache():
    assert NullPaths().cache_files() is None
    assert af.Result(samples_summary=None, paths=NullPaths()).cache_files_path is None
    assert af.Result(samples_summary=None, paths=None).cache_files_path is None


def test__paths_of_another_package():
    class Paths:
        _files_path = "folder"

    result = af.Result(samples_summary=None, paths=Paths())
    assert result.cache_files_path == Path("folder")

    # Its only known folder is shared by the children, so they do not cache.
    result.sub_analysis_name = "analyses/analysis_1"
    assert result.cache_files_path is None


@pytest.mark.parametrize("remove_files", [True, False])
def test__one_search_used_for_two_fits(output_directory, remove_files):
    """
    The search moves its `paths` to the second fit's folder, and the first result's caches stay in its own.
    """
    factors = [_factor(1.0), _factor(2.0)]
    search = af.Drawer(name=f"two_fits_{remove_files}", total_draws=3)
    search.paths.remove_files = remove_files

    first = search.fit(model=factors[0].prior_model, analysis=factors[0].analysis)
    first_folder = first.cache_files_path
    first.cache_files.write("cache.bin", b"first")

    second = search.fit(model=factors[1].prior_model, analysis=factors[1].analysis)

    assert first.cache_files_path == first_folder != second.cache_files_path
    assert second.cache_files.read("cache.bin") is None
    second.cache_files.write("cache.bin", b"second")
    assert first.cache_files.read("cache.bin") == b"first"
    assert second.cache_files.read("cache.bin") == b"second"
    assert first_folder.exists() is not remove_files


@pytest.mark.parametrize("remove_files", [True, False])
def test__cache_files_after_pickling_and_moving_the_output(
    output_directory, tmp_path, remove_files
):
    result = _fit(f"moved_{remove_files}", _graph(), remove_files=remove_files)
    for i, child in enumerate(result):
        child.cache_files.write("cache.bin", f"child {i}".encode())

    result = pickle.loads(pickle.dumps(result))
    assert [child.cache_files.read("cache.bin") for child in result] == [
        b"child 0",
        b"child 1",
    ]

    old_root, new_root = Path(conf.instance.output_path), tmp_path / "elsewhere"
    old_path = Path(result.paths.output_path)
    relative = old_path.relative_to(old_root)
    (new_root / relative).parent.mkdir(parents=True)
    for suffix in ("", ".zip"):
        if Path(f"{old_path}{suffix}").exists():
            shutil.move(f"{old_path}{suffix}", f"{new_root / relative}{suffix}")

    # The output is gone from where it was, and it is not made there again.
    assert result[1].cache_files.read("cache.bin") is None
    result[1].cache_files.write("cache.bin", b"lost")
    assert not old_path.exists()

    conf.instance.push(new_path=conf.instance.paths[0], output_path=str(new_root))
    try:
        assert result[1].cache_files.read("cache.bin") == b"child 1"
        assert result[1].cache_files_path == (
            new_root / relative / "analyses/analysis_1/files"
        )
    finally:
        conf.instance.push(new_path=conf.instance.paths[0], output_path=str(old_root))


def test__a_result_pickled_before_its_folder_was_recorded(output_directory):
    result = _fit("old_pickle", _graph(), remove_files=False)[1]
    folder = result.cache_files_path

    state = dict(result.__dict__)
    del state["_cache_files"]
    old = type(result).__new__(type(result))
    old.__dict__.update(state)

    assert old.paths is result.paths
    assert old.cache_files_path == folder


@pytest.mark.parametrize("remove_files", [True, False])
def test__writing_a_cache_keeps_the_zip_whole(
    output_directory, monkeypatch, remove_files
):
    result = _fit(f"whole_zip_{remove_files}", _graph(), remove_files=remove_files)
    zip_path = Path(result.paths._zip_path)
    if not remove_files:
        result.paths._zip()
    before = set(zipfile.ZipFile(zip_path).namelist())

    result[0].cache_files.write("cache.bin", b"one")
    result[0].cache_files.write("cache.bin", b"two")
    with zipfile.ZipFile(zip_path) as f:
        names = f.namelist()
        assert f.testzip() is None
        assert f.read("analyses/analysis_0/files/cache.bin") == b"two"
    assert sorted(names) == sorted(before | {"analyses/analysis_0/files/cache.bin"})
    assert ".completed" in names
    assert Path(result.paths.output_path).exists() is not remove_files

    # A write that fails leaves the previous file and zip, and is not an error of the fit.
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail)
    result[0].cache_files.write("cache.bin", b"three")
    monkeypatch.undo()
    assert result[0].cache_files.read("cache.bin") == b"two"
    assert not list(zip_path.parent.rglob("*.tmp"))


def test__a_damaged_zip_is_not_written_to(output_directory):
    result = _fit("damaged_zip", _graph(), remove_files=True)
    zip_path = Path(result.paths._zip_path)
    damaged = zip_path.read_bytes()[:-30]
    zip_path.write_bytes(damaged)

    # Appending would have made a readable zip that holds the cache file only.
    result[0].cache_files.write("cache.bin", b"one")
    assert zip_path.read_bytes() == damaged
    assert result[0].cache_files.read("cache.bin") is None
