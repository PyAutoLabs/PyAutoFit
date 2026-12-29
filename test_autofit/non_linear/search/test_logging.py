import logging
import shutil

import pytest

import autofit as af
from autonerves.conf import with_config
from autofit.non_linear.search import runtime
from test_autofit.conftest import remove_log_files


class Analysis(af.mock.MockAnalysis):
    def log_likelihood_function(self, instance):
        logging.warning("Loud logging")
        return super().log_likelihood_function(instance)


@pytest.fixture(name="run_search")
def make_run_search():
    def run_search():
        search = af.mock.MockSearch("name", fit_fast=False)
        search.paths.remove_files = False
        analysis = Analysis()
        model = af.Model(af.ex.Gaussian)
        search.fit(model, analysis)
        return search

    return run_search


def test_logging(run_search):
    search = run_search()
    assert (search.paths.output_path / "search.log").exists()


def test_the_log_outlives_a_worker_which_ends(run_search, monkeypatch):
    """
    A pytest-xdist worker removes log files when it has no more tests, while the fit of a test
    in another worker still runs.
    """
    log_likelihood_function = Analysis.log_likelihood_function

    def function(self, instance):
        remove_log_files()
        return log_likelihood_function(self, instance)

    monkeypatch.setattr(Analysis, "log_likelihood_function", function)

    search = run_search()
    assert (search.paths.output_path / "search.log").exists()


def test_a_log_which_cannot_be_opened_is_named(run_search, monkeypatch):
    def handler(*args, **kwargs):
        raise AttributeError("the cause")

    warnings = []
    monkeypatch.setattr(runtime.logging, "FileHandler", handler)
    monkeypatch.setattr(runtime.logger, "warning", warnings.append)

    search = run_search()

    assert not (search.paths.output_path / "search.log").exists()
    (warning,) = warnings
    assert "search.log" in warning
    assert "the cause" in warning


@with_config("output", "search_log", value=False)
def test_logging_off(run_search, output_directory):
    shutil.rmtree(output_directory)
    search = run_search()
    assert not (search.paths.output_path / "search.log").exists()
