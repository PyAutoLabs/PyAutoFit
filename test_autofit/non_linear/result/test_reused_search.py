"""
A result reads what is not in memory from the output of its own fit, also when the search
that made it has since fitted another model: ``paths`` is the search's own object, and has
then moved to the other fit's folder.
"""

import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

from autonerves import conf

import autofit as af
from autofit.non_linear.paths.null import NullPaths


@pytest.fixture(autouse=True)
def write_everything(monkeypatch):
    # Only the images are left out, which take most of the time of these fits.
    monkeypatch.setenv("PYAUTO_SKIP_VISUALIZATION", "1")
    monkeypatch.setitem(conf.instance["general"]["output"], "samples_to_csv", True)
    monkeypatch.setitem(conf.instance["general"]["output"], "remove_files", False)
    monkeypatch.setitem(conf.instance["output"], "search_internal", True)


def _model(normalization):
    return af.Model(
        af.ex.Gaussian,
        centre=af.UniformPrior(lower_limit=0.0, upper_limit=10.0),
        normalization=normalization,
        sigma=1.0,
    )


class Analysis(af.Analysis):
    """The best log likelihood is ten times the normalization, so it tells the fits apart."""

    def __init__(self):
        super().__init__(use_jax=False)

    def log_likelihood_function(self, instance):
        return 10.0 * instance.normalization - (instance.centre - 5.0) ** 2


def _drawer(name):
    return af.Drawer(name=name, total_draws=5)


def _best(result):
    """The best log likelihood in the sampler of a result of ``Drawer``."""
    samples = _drawer("unused").samples_via_internal_from(
        model=_model(1.0), search_internal=result.search_internal
    )
    return max(samples.log_likelihood_list)


def _resume_then_fit_another(name, make_search=_drawer, between=lambda search: None):
    """
    The result of fit A, resumed so its sampler is not in memory, and the result of a fit B
    which the same search has made since.
    """
    make_search(name).fit(model=_model(1.0), analysis=Analysis())

    search = make_search(name)
    result_a = search.fit(model=_model(1.0), analysis=Analysis())
    between(search)
    result_b = search.fit(model=_model(2.0), analysis=Analysis())

    assert result_a.paths is result_b.paths
    return result_a, result_b


def test__search_internal_is_that_of_the_results_own_fit(output_directory):
    result_a, result_b = _resume_then_fit_another("reused_search_internal")

    assert result_a._search_internal is None
    assert 0.0 < _best(result_a) <= 10.0
    assert 10.0 < _best(result_b) <= 20.0

    # The sampler of B is then not in memory either.
    result_b.release_search_internal()
    assert 10.0 < _best(result_b) <= 20.0


def test__search_internal_of_dynesty(output_directory):
    pytest.importorskip("dynesty")

    result_a, result_b = _resume_then_fit_another(
        "reused_dynesty",
        make_search=lambda name: af.DynestyStatic(name=name, nlive=20, maxcall=60),
    )

    assert np.max(result_a.search_internal.results.logl) <= 10.0
    assert np.max(result_b.search_internal.results.logl) > 10.0


def test__samples_are_those_of_the_results_own_fit(output_directory):
    result_a, result_b = _resume_then_fit_another("reused_samples")

    result_a._samples = None
    result_b._samples = None

    assert max(result_a.samples.log_likelihood_list) <= 10.0
    assert max(result_b.samples.log_likelihood_list) > 10.0
    # With the model of A, which has another normalization.
    assert result_a.samples.max_log_likelihood().normalization == 1.0
    assert result_b.samples.max_log_likelihood().normalization == 2.0


def test__samples_which_were_not_written_are_none(output_directory):
    result_a, _ = _resume_then_fit_another(
        "reused_no_samples",
        between=lambda search: (search.paths.output_path / "files/samples.csv").unlink(),
    )
    result_a._samples = None

    assert result_a.samples is None
    assert _best(result_a) <= 10.0


@pytest.mark.parametrize("keep_zip", [True, False])
def test__none_when_the_output_folder_of_the_fit_was_removed(
    output_directory, keep_zip
):
    folders = []
    result_a, result_b = _resume_then_fit_another(
        f"reused_removed_{keep_zip}",
        between=lambda search: folders.append(Path(search.paths.output_path)),
    )
    (folder,) = folders
    shutil.rmtree(folder)
    if not keep_zip:
        Path(f"{folder}.zip").unlink()

    result_a._samples = None

    assert result_a.search_internal is None
    assert result_a.samples is None
    # Looking does not leave an empty folder beside the zip.
    assert not folder.exists()


def test__none_when_finished_fits_are_kept_as_zips(output_directory, monkeypatch):
    monkeypatch.setitem(conf.instance["general"]["output"], "remove_files", True)

    result_a, _ = _resume_then_fit_another("reused_zipped")
    result_a._samples = None

    assert result_a.search_internal is None
    assert result_a.samples is None


def test__pickled_result(output_directory):
    result_a, _ = _resume_then_fit_another("reused_pickled")
    result_a._samples = None

    restored = pickle.loads(pickle.dumps(result_a))

    assert _best(restored) <= 10.0
    assert max(restored.samples.log_likelihood_list) <= 10.0


def test__moved_output(output_directory, tmp_path, monkeypatch):
    result_a, _ = _resume_then_fit_another("reused_moved")
    result_a._samples = None

    shutil.move(str(output_directory), str(tmp_path / "moved"))
    monkeypatch.setattr(conf.instance, "output_path", str(tmp_path / "moved"))

    assert _best(result_a) <= 10.0
    assert max(result_a.samples.log_likelihood_list) <= 10.0


def test__children_of_a_graph_fit(output_directory):
    def fit(search, normalization):
        graph = af.FactorGraphModel(
            *[
                af.AnalysisFactor(prior_model=_model(normalization), analysis=Analysis())
                for _ in range(2)
            ]
        )
        return search.fit(model=graph.global_prior_model, analysis=graph)

    fit(_drawer("reused_graph"), 1.0)
    search = _drawer("reused_graph")
    result_a = fit(search, 1.0)
    fit(search, 2.0)

    for result in (result_a, *result_a):
        log_posteriors = result.search_internal["log_posterior_list"]
        assert max(log_posteriors) <= 20.0


@pytest.mark.parametrize("paths", [None, NullPaths()])
def test__result_without_output(paths):
    result = af.Result(samples_summary=None, paths=paths)

    assert result.search_internal is None
    assert result.samples is None


class TaggedAnalysis(Analysis):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag

    def identifier_tag(self):
        return self.tag


def _reuse_with_database(session, analyses):
    """
    The results of fits A and B by one search with a session, with nothing in memory.
    """
    search = af.Drawer(name="reused_database", total_draws=5, session=session)
    results = [
        search.fit(model=_model(normalization), analysis=analysis)
        for normalization, analysis in zip((1.0, 2.0), analyses)
    ]
    for result in results:
        result._samples = None
        result.release_search_internal()
    return results


def _assert_samples_and_model_agree(samples, normalization):
    """The samples were sampled with ``normalization``, and their model has it too."""
    assert samples.max_log_likelihood().normalization == normalization
    best = max(samples.log_likelihood_list)
    assert 10.0 * (normalization - 1.0) < best <= 10.0 * normalization


def test__database(session, output_directory):
    _assert_a_row_for_each_fit(session, (Analysis(), Analysis()))


def test__database__tagged(session, output_directory):
    _assert_a_row_for_each_fit(session, (TaggedAnalysis("a"), TaggedAnalysis("b")))


def _assert_a_row_for_each_fit(session, analyses):
    result_a, result_b = _reuse_with_database(session, analyses)

    assert result_a.search_internal is None
    assert result_a.instance.normalization == 1.0
    assert result_b.instance.normalization == 2.0

    rows = session.query(af.db.Fit).order_by(af.db.Fit.max_log_likelihood).all()
    assert [row.instance.normalization for row in rows] == [1.0, 2.0]
    assert [row.model.normalization for row in rows] == [1.0, 2.0]
    assert all(row.is_complete for row in rows)

    _assert_samples_and_model_agree(result_a.samples, 1.0)
    _assert_samples_and_model_agree(result_b.samples, 2.0)

    # Without a session only the last row the paths had can be read.
    restored = pickle.loads(pickle.dumps(result_a))
    assert restored.samples is None


def test__database__model_changed_in_place(session, output_directory):
    search = af.Drawer(name="reused_in_place", total_draws=5, session=session)
    model = _model(1.0)
    result_a = search.fit(model=model, analysis=Analysis())
    result_a._samples = None

    model.normalization = 2.0
    result_b = search.fit(model=model, analysis=Analysis())

    result_b._samples = None

    _assert_samples_and_model_agree(result_a.samples, 1.0)
    _assert_samples_and_model_agree(result_b.samples, 2.0)


def test__database__fitting_the_first_model_again(session, output_directory):
    """It resumes the first fit, whose row is still there."""
    search = af.Drawer(name="reused_again", total_draws=5, session=session)
    first = search.fit(model=_model(1.0), analysis=Analysis())
    search.fit(model=_model(2.0), analysis=Analysis())
    again = search.fit(model=_model(1.0), analysis=Analysis())

    assert again.instance.centre == first.instance.centre
    assert session.query(af.db.Fit).count() == 2


@pytest.mark.parametrize("in_database", [False, True])
@pytest.mark.parametrize("grid_model", [1.0, 2.0])
def test__single_fit_after_a_grid_search(
    session, output_directory, in_database, grid_model
):
    """
    A grid search uses the paths of the search it is given. A later fit of the search on
    its own has the identifier it would have without the grid search.
    """
    search = af.Drawer(
        name="after_grid", total_draws=5, session=session if in_database else None
    )
    first = search.fit(model=_model(1.0), analysis=Analysis())
    identifier = search.paths.identifier

    grid_search = af.SearchGridSearch(search=search, number_of_steps=2)
    model = _model(grid_model)
    grid_search.fit(model=model, analysis=Analysis(), grid_priors=[model.centre])

    # The grid search still has its own output, until its search is used again.
    assert grid_search.paths.identifier != identifier
    assert grid_search.paths.is_complete

    again = search.fit(model=_model(1.0), analysis=Analysis())
    assert search.paths.identifier == identifier
    assert again.instance.centre == first.instance.centre
    _assert_samples_and_model_agree(again.samples, 1.0)


def test__database__reading_a_cell_of_an_earlier_grid_search(session, output_directory):
    """The row of the cell stays in the grid search it is of."""
    results = []

    class AnalysisKeepingResults(Analysis):
        # The grid search fits a copy of the analysis.
        def make_result(self, *args, **kwargs):
            results.append(super().make_result(*args, **kwargs))
            return results[-1]

    grid_search = af.SearchGridSearch(
        search=af.Drawer(name="reused_grid_cell", total_draws=5, session=session),
        number_of_steps=2,
    )
    for normalization in (1.0, 2.0):
        model = _model(normalization)
        grid_search.fit(
            model=model, analysis=AnalysisKeepingResults(), grid_priors=[model.centre]
        )

    assert len(results) == 4
    for result in results:
        result._samples = None
        assert result.samples is not None

    session.commit()
    for fit in af.Aggregator(session).grid_searches().fits:
        assert len(fit.children) == 2
        for child in fit.children:
            assert child.instance.normalization == fit.instance.normalization


def test__database__parent_used_again(session, output_directory):
    first = af.Drawer(name="reused_parent", total_draws=5, session=session)
    result_first = first.fit(model=_model(1.0), analysis=Analysis())

    second = af.Drawer(name="child", total_draws=5, session=session)
    second.paths.parent = first.paths
    result = second.fit(model=_model(3.0), analysis=Analysis())
    parent = session.query(af.db.Fit).filter_by(name="child").one().parent

    first.fit(model=_model(2.0), analysis=Analysis())
    result._samples = None
    assert result.samples is not None
    session.commit()

    row = session.query(af.db.Fit).filter_by(name="child").one()
    assert parent is not None and row.parent is parent
    assert row.parent.instance.centre == result_first.instance.centre


def test__database__parent_set_after_the_row_was_made(session, output_directory):
    first = af.Drawer(name="late_parent", total_draws=5, session=session)
    second = af.Drawer(name="late_child", total_draws=5, session=session)
    for search, normalization in ((first, 1.0), (second, 2.0)):
        search.fit(model=_model(normalization), analysis=Analysis())

    second.paths.parent = first.paths

    assert second.paths.fit is not first.paths.fit
    assert second.paths.fit.parent is first.paths.fit


def test__database__grid_search_used_again(session, output_directory):
    grid_search = af.SearchGridSearch(
        search=af.Drawer(name="reused_grid", total_draws=5, session=session),
        number_of_steps=2,
    )
    for normalization in (1.0, 2.0):
        model = _model(normalization)
        result = grid_search.fit(
            model=model, analysis=Analysis(), grid_priors=[model.centre]
        )
        assert len(result.samples) == 2
        for samples in result.samples:
            assert samples.instance.normalization == normalization

    session.commit()
    grid_searches = af.Aggregator(session).grid_searches()
    assert len(grid_searches) == 2
    assert all(len(fit.children) == 2 for fit in grid_searches.fits)


def test__database__result_made_by_hand(
    session, output_directory, tmp_path, monkeypatch
):
    search = af.Drawer(name="by_hand", total_draws=5, session=session)
    fitted = search.fit(model=_model(1.0), analysis=Analysis())
    result = af.Result(samples_summary=fitted.samples_summary, paths=search.paths)
    _assert_samples_and_model_agree(result.samples, 1.0)

    # The database is not in the output folder.
    monkeypatch.setattr(conf.instance, "output_path", str(tmp_path / "elsewhere"))
    _assert_samples_and_model_agree(result.samples, 1.0)

    search.fit(model=_model(2.0), analysis=Analysis())
    _assert_samples_and_model_agree(result.samples, 1.0)


def test__result_of_paths_never_fitted(output_directory):
    result = af.Result(samples_summary=None, paths=af.DirectoryPaths(name="no_fit"))

    assert result.samples is None
    assert result.search_internal is None


@pytest.mark.parametrize("in_database", [False, True])
def test__result_made_before_the_fit(session, output_directory, in_database):
    search = af.Drawer(
        name="made_before", total_draws=5, session=session if in_database else None
    )
    result = af.Result(samples_summary=None, paths=search.paths)

    search.fit(model=_model(1.0), analysis=Analysis())

    _assert_samples_and_model_agree(result.samples, 1.0)
