"""
Queries on the model of fits loaded from a folder. They compare the maximum log
likelihood instance, so they find the same fits as the same query on a database.
"""
import json

import pytest

import autofit as af
from autofit.aggregator import Aggregator
from autofit.aggregator.search_output import SearchOutput
from autofit.non_linear.samples.summary import SamplesSummary
from autonerves.dictable import to_dict

Gaussian = af.ex.Gaussian
Exponential = af.ex.Exponential

SEARCH = {
    "type": "instance",
    "class_path": "autofit.non_linear.search.nest.dynesty.search.static.DynestyStatic",
    "arguments": {},
}


def write_fit(directory, model, vector=None):
    files = directory / "files"
    files.mkdir(parents=True)
    (files / "search.json").write_text(
        json.dumps({**SEARCH, "arguments": {"unique_tag": directory.name}})
    )
    (files / "model.json").write_text(json.dumps(to_dict(model)))
    if vector is None:
        return
    sample = af.Sample.from_lists(
        model=model,
        parameter_lists=[vector],
        log_likelihood_list=[1.0],
        log_prior_list=[0.0],
        weight_list=[1.0],
    )[0]
    summary = SamplesSummary(max_log_likelihood_sample=sample)
    (files / "samples_summary.json").write_text(json.dumps(to_dict(summary)))


@pytest.fixture(name="directory")
def make_directory(tmp_path):
    directory = tmp_path / "results"

    def gaussian(**kwargs):
        return af.Collection(gaussian=af.Model(Gaussian, **kwargs))

    write_fit(directory / "narrow", gaussian(), [50.0, 25.0, 1.0])
    write_fit(directory / "wide", gaussian(), [50.0, 25.0, 10.0])
    write_fit(directory / "fixed", gaussian(sigma=2.0), [50.0, 25.0])
    write_fit(
        directory / "exponential",
        af.Collection(exponential=Exponential),
        [50.0, 25.0, 0.1],
    )
    write_fit(directory / "unfinished", gaussian())
    return directory


@pytest.fixture(name="aggregator")
def make_aggregator(directory):
    return Aggregator.from_directory(directory)


def tags(aggregator):
    return {fit.unique_tag for fit in aggregator}


@pytest.mark.parametrize(
    "query, expected",
    [
        (lambda m: m.gaussian == Gaussian, {"narrow", "wide", "fixed"}),
        (lambda m: m.gaussian == Exponential, set()),
        (lambda m: m.gaussian != Gaussian, {"exponential", "unfinished"}),
        (lambda m: m.gaussian.sigma < 3.0, {"narrow", "fixed"}),
        (lambda m: m.gaussian.sigma > 3.0, {"wide"}),
        (lambda m: m.gaussian.sigma <= 2.0, {"narrow", "fixed"}),
        (lambda m: m.gaussian.sigma >= 2.0, {"wide", "fixed"}),
        (lambda m: m.gaussian.sigma == 2.0, {"fixed"}),
        (lambda m: ~(m.gaussian.sigma < 3.0), {"wide", "exponential", "unfinished"}),
        (lambda m: m.exponential.rate < 1.0, {"exponential"}),
        (lambda m: m.gaussian > 1.0, set()),
        (lambda m: m.missing.component == 1.0, set()),
        (lambda m: (m.gaussian == Gaussian) & (m.gaussian.sigma < 3.0), {"narrow", "fixed"}),
        (lambda m: (m.gaussian.sigma > 3.0) | (m.exponential == Exponential), {"wide", "exponential"}),
    ],
)
def test_same_fits_as_the_database(aggregator, directory, session, query, expected):
    assert tags(aggregator.query(query(aggregator.model))) == expected

    database = af.Aggregator(session)
    database.add_directory(str(directory))
    assert tags(database.query(query(database.model))) == expected


def test_attributes_only_the_model_has(aggregator):
    assert tags(aggregator.query(aggregator.model.prior_count == 2)) == {"fixed"}
    assert tags(aggregator.query(aggregator.model.gaussian.cls == Gaussian)) == {
        "narrow", "wide", "fixed", "unfinished",
    }


def test_samples_are_not_loaded(aggregator, monkeypatch):
    """The samples of many large fits are slow to load, and the summary is enough."""

    def fail(*_, **__):
        raise AssertionError("samples loaded")

    monkeypatch.setattr(SearchOutput, "_load_samples", fail)
    finished = Aggregator(
        [fit for fit in aggregator if fit.unique_tag != "unfinished"], []
    )

    query = finished.model.gaussian.sigma < 3.0
    assert tags(finished.query(query)) == {"narrow", "fixed"}


def test_type_errors_outside_the_model_are_raised(aggregator):
    with pytest.raises(TypeError):
        aggregator.query(aggregator.unique_tag < 1.0)


def test_an_error_loading_a_result_is_raised(aggregator, monkeypatch):
    """A fit which cannot be loaded is not the same as a fit which does not match."""

    def fail(self):
        raise TypeError("cannot load")

    monkeypatch.setattr(SearchOutput, "samples_summary", property(fail))
    with pytest.raises(TypeError, match="cannot load"):
        aggregator.query(aggregator.model.gaussian.sigma < 3.0)
