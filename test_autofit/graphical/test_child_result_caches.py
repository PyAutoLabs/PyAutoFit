"""
Where a result's derived caches are kept (`Result.cache_files_path`): the fit's own `files/`, or for each child of a
graph fit its own `analyses/analysis_<i>/files`. The children share one `paths`, so a cache in the fit's `files/`
hands the first child's values to every other child.
"""
from pathlib import Path

import numpy as np
import pytest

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
    assert NullPaths().cache_files_path() is None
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
