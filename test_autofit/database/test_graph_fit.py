"""
A graph of analyses (``FactorGraphModel``) fitted with a database ``session``, whose results
are written to the database during the fit and loaded with the aggregator.
"""

from pathlib import Path

import numpy as np
import pytest

from autonerves import conf

import autofit as af
from autofit import database as db
from autofit.aggregator import Aggregator
from autofit.non_linear.paths.database import DatabaseAnalysisPaths


class Analysis(af.ex.Analysis):
    def save_results(self, paths, result):
        paths.save_json("best_normalization", result.instance.normalization)


def _factor(normalization, centre):
    model = af.Model(
        af.ex.Gaussian,
        centre=centre,
        normalization=af.UniformPrior(lower_limit=0.1, upper_limit=10.0),
        sigma=2.0,
    )
    truth = af.ex.Gaussian(centre=15.0, normalization=normalization, sigma=2.0)
    return af.AnalysisFactor(
        prior_model=model,
        analysis=Analysis(
            data=truth(np.arange(30)), noise_map=np.full(30, 0.5), use_jax=False
        ),
    )


def _graph():
    centre = af.UniformPrior(lower_limit=10.0, upper_limit=20.0)
    return af.FactorGraphModel(_factor(3.0, centre), _factor(6.0, centre))


@pytest.fixture(autouse=True)
def no_images(monkeypatch):
    monkeypatch.setenv("PYAUTO_SKIP_VISUALIZATION", "1")


@pytest.fixture(name="database")
def make_database(tmp_path):
    return str(tmp_path / "graph.sqlite")


@pytest.fixture(name="fit_with_session")
def make_fit_with_session(database, output_directory):
    def fit(graph, model=None, save_all_samples=False):
        """The fit is made in a session of its own, so what is loaded was really stored."""
        session = db.open_database(database)
        search = af.DynestyStatic(
            name="graph",
            nlive=30,
            maxcall=300,
            seed=1,
            session=session,
            save_all_samples=save_all_samples,
        )
        result = search.fit(
            model=graph.global_prior_model if model is None else model, analysis=graph
        )
        session.commit()
        session.close()
        return result

    return fit


def _identifiers(fits):
    return sorted(fit.id for fit in fits)


@pytest.mark.parametrize("save_all_samples", [True, False])
def test__results_load_from_the_aggregator(fit_with_session, database, save_all_samples):
    graph = _graph()
    result = fit_with_session(graph, save_all_samples=save_all_samples)

    aggregator = af.Aggregator.from_database(database)
    assert len(aggregator) == 1

    (fit,) = aggregator.fits
    assert fit.is_complete
    assert not fit.is_grid_search
    assert fit.max_log_likelihood == pytest.approx(result.log_likelihood)

    # The samples are of the whole fit, with the model of both factors.
    (samples,) = aggregator.values("samples")
    assert type(samples) is type(result.samples)
    assert samples.model.prior_count == 3
    # The largest log likelihood only, unless all are asked for.
    assert (len(samples.sample_list) > 1) is save_all_samples
    assert samples.log_evidence == pytest.approx(result.samples.log_evidence)

    for instance in (fit.instance, samples.max_log_likelihood()):
        for loaded, fitted in zip(instance[:2], result.instance[:2]):
            assert isinstance(loaded, af.ex.Gaussian)
            assert loaded.centre == pytest.approx(fitted.centre)
            assert loaded.normalization == pytest.approx(fitted.normalization)
    assert fit.instance[0].centre == fit.instance[1].centre
    assert fit.instance[0].normalization < fit.instance[1].normalization

    # The factors share the prior of the centre.
    model = fit.model
    assert model[0].centre == model[1].centre
    assert model[0].normalization != model[1].normalization


def test__every_factor_has_its_own_data_and_results(fit_with_session, database):
    graph = _graph()
    result = fit_with_session(graph)

    aggregator = af.Aggregator.from_database(database)
    (fit,) = aggregator.fits

    assert _identifiers(fit.children) == [f"{fit.id}_0", f"{fit.id}_1"]
    for child in fit.children:
        index = int(child.id[-1])
        assert child["data"] == pytest.approx(graph.model_factors[index].analysis.data)
        assert child.get_json("best_normalization") == pytest.approx(
            result[index].instance.normalization
        )

    ((first, second),) = aggregator.child_values("data")
    assert len(first) == len(second) == 30
    assert "data" not in fit


def test__resuming_a_completed_fit(fit_with_session, database):
    """The second graph is made afresh, as when a script is run again."""
    first = fit_with_session(_graph())
    second = fit_with_session(_graph())

    assert second.log_likelihood == pytest.approx(first.log_likelihood)
    for index in range(2):
        best = second[index].samples.max_log_likelihood()
        assert best.normalization == pytest.approx(
            first[index].instance.normalization
        )

    aggregator = af.Aggregator.from_database(database)
    (fit,) = aggregator.fits
    assert len(fit.children) == 2


def test__graph_with_a_hierarchical_factor(fit_with_session, database):
    centre = af.UniformPrior(lower_limit=10.0, upper_limit=20.0)
    factors = [_factor(3.0, centre), _factor(6.0, centre)]
    hierarchical = af.HierarchicalFactor(
        af.GaussianPrior,
        mean=af.GaussianPrior(mean=5.0, sigma=1.0),
        sigma=af.GaussianPrior(mean=5.0, sigma=0.5),
    )
    for factor in factors:
        hierarchical.add_drawn_variable(factor.prior_model.normalization)

    result = fit_with_session(af.FactorGraphModel(hierarchical, *factors))

    aggregator = af.Aggregator.from_database(database)
    (fit,) = aggregator.fits
    assert fit.samples.model.prior_count == 5
    assert fit.instance[2].normalization == pytest.approx(
        result.instance[2].normalization
    )
    # A drawn variable has no analysis, so nothing to save.
    assert _identifiers(fit.children) == [f"{fit.id}_2", f"{fit.id}_3"]


def test__same_rows_as_an_output_folder_added_to_a_database(
    fit_with_session, database, session, output_directory, monkeypatch
):
    monkeypatch.setitem(conf.instance["general"]["output"], "samples_to_csv", True)
    monkeypatch.setitem(conf.instance["general"]["output"], "remove_files", False)

    graph = _graph()
    result = fit_with_session(graph)
    aggregator = af.Aggregator.from_database(database)
    (fit,) = aggregator.fits

    search = af.DynestyStatic(name="graph_folder", nlive=30, maxcall=300, seed=1)
    search.fit(model=graph.global_prior_model, analysis=graph)

    added = af.Aggregator(session)
    added.add_directory(str(output_directory / "graph_folder"))
    (scraped,) = added.fits

    assert scraped.id == fit.id
    assert _identifiers(scraped.children) == _identifiers(fit.children)
    for child in fit.children:
        factor = graph.model_factors[int(child.id[-1])]
        assert child["data"] == pytest.approx(factor.analysis.data)
    assert scraped.instance[1].normalization == pytest.approx(
        result.instance[1].normalization
    )


def test__paths_of_an_analysis_which_is_a_search_of_its_own(session):
    """Sensitivity mapping fits its sub-analyses with searches, which need their own rows."""
    paths = af.DatabasePaths(session=session, name="parent")
    paths.model = af.Model(af.ex.Gaussian)

    assert isinstance(
        paths.for_sub_analysis("analyses/analysis_12"), DatabaseAnalysisPaths
    )
    assert type(paths.for_sub_analysis("[base]")) is af.DatabasePaths


def _assert_loads_as_a_graph(fit, best):
    """
    The model of a graph, and every instance made from it, hold one entry per factor and
    then the graph. Downstream aggregators pair ``instance[0:-1]`` with the children.
    """
    names = ["0", "1", "factor"]

    model = fit.model
    assert [name for name, _ in model.items()] == names
    assert len(model) == 3
    assert model.prior_count == 3

    samples = fit.samples
    assert [name for name, _ in samples.model.items()] == names

    for instance in (
        fit.instance,
        samples.max_log_likelihood(),
        samples.draw_randomly_via_pdf(),
        model.instance_from_prior_medians(),
    ):
        assert list(instance.child_items) == names
        assert len(instance) == len(list(instance)) == 3
        *gaussians, graph = instance
        assert [type(gaussian) for gaussian in gaussians] == [af.ex.Gaussian] * 2
        # Without its factors, which hold the data.
        assert isinstance(graph, af.FactorGraphModel)
        assert graph.model_factors == []

    assert len(fit.children) == 2
    for loaded, fitted in zip(fit.instance[0:-1], best):
        assert loaded.normalization == pytest.approx(fitted.normalization)


@pytest.mark.parametrize("route", ["written directly", "added from a folder"])
def test__instance_and_model_have_an_entry_for_each_factor_and_the_graph(
    route, fit_with_session, database, session, output_directory, monkeypatch
):
    graph = _graph()

    if route == "written directly":
        result = fit_with_session(graph)
        aggregator = af.Aggregator.from_database(database)
    else:
        monkeypatch.setitem(conf.instance["general"]["output"], "samples_to_csv", True)
        monkeypatch.setitem(conf.instance["general"]["output"], "remove_files", False)
        search = af.DynestyStatic(name="graph_folder", nlive=30, maxcall=300, seed=1)
        result = search.fit(model=graph.global_prior_model, analysis=graph)
        aggregator = af.Aggregator(session)
        aggregator.add_directory(str(output_directory / "graph_folder"))

    (fit,) = aggregator.fits
    _assert_loads_as_a_graph(fit, best=result.instance[0:-1])

    # Storing the fit does not take the factors from the graph being fitted.
    assert len(graph.model_factors) == 2


def test__one_factor_fitted_as_a_graph(fit_with_session, database):
    factor = af.AnalysisFactor(
        prior_model=_factor(3.0, af.UniformPrior(10.0, 20.0)).prior_model,
        analysis=af.ex.Analysis(
            data=np.ones(30), noise_map=np.full(30, 0.5), use_jax=False
        ),
    )

    result = fit_with_session(factor)

    (fit,) = af.Aggregator.from_database(database).fits
    assert fit.instance[0].centre == pytest.approx(result.instance[0].centre)
    assert fit.model[0].prior_count == 2


def test__search_used_for_a_second_graph(database, output_directory):
    """Each graph has its own row, with its own factors."""
    session = db.open_database(database)
    search = af.DynestyStatic(name="graph", nlive=30, maxcall=300, seed=1, session=session)

    results = []
    for normalizations in ((3.0, 6.0), (8.0, 5.0)):
        centre = af.UniformPrior(lower_limit=10.0, upper_limit=20.0)
        # Another model too, so that the fits have different identifiers.
        graph = af.FactorGraphModel(
            *[_factor(normalization, centre) for normalization in normalizations]
        )
        if results:
            graph.model_factors[0].prior_model.sigma = 2.5
        results.append(search.fit(model=graph.global_prior_model, analysis=graph))
    session.commit()

    assert results[1].instance[0].normalization > results[1].instance[1].normalization

    aggregator = af.Aggregator.from_database(database)
    fits = aggregator.fits
    assert len(fits) == 2
    for fit in fits:
        result = results[int(fit.instance[0].sigma == 2.5)]
        assert fit.instance[0].normalization == pytest.approx(
            result.instance[0].normalization
        )
        assert [
            child.get_json("best_normalization") for child in fit.children
        ] == pytest.approx([result[index].instance.normalization for index in range(2)])


def test__more_than_ten_factors_keep_their_order(
    fit_with_session, database, session, output_directory, monkeypatch
):
    monkeypatch.setitem(conf.instance["general"]["output"], "remove_files", False)

    centre = af.UniformPrior(lower_limit=10.0, upper_limit=20.0)

    def graph():
        return af.FactorGraphModel(
            *[_factor(1.0 + 0.5 * index, centre) for index in range(12)]
        )

    fit_with_session(graph())
    aggregator = af.Aggregator.from_database(database)
    (written,) = aggregator.fits

    search = af.DynestyStatic(name="many_factors", nlive=30, maxcall=100, seed=1)
    fitted = graph()
    search.fit(model=fitted.global_prior_model, analysis=fitted)
    folder = str(output_directory / "many_factors")

    # Whatever the order the file system lists the folders in.
    glob = Path.glob
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, *args, **kwargs: iter(
            sorted(glob(self, *args, **kwargs), reverse=True)
        ),
    )

    added = af.Aggregator(session)
    added.add_directory(folder)
    (scraped,) = added.fits
    (output,) = Aggregator.from_directory(folder)

    data = [factor.analysis.data for factor in fitted.model_factors]
    for loaded in (
        written.child_values("data"),
        scraped.child_values("dataset.data"),
        output.child_values("dataset.data"),
    ):
        assert np.array(loaded) == pytest.approx(np.array(data))
