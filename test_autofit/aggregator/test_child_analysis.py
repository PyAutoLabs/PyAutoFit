import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from autofit import SearchOutput
from autofit.aggregator import Aggregator
import autofit as af


# `astropy` ships via the `[optional]` extras. Envs installed without them
# must skip rather than fail with `No module named 'astropy'`.
requires_astropy = pytest.mark.skipif(
    importlib.util.find_spec("astropy") is None,
    reason="requires astropy (installed via the [optional] extras)",
)


@pytest.fixture(name="directory")
def make_directory():
    return Path(__file__).parent


@pytest.fixture(name="search_output")
def make_search_output(directory):
    return SearchOutput(directory / "search_output")


@pytest.fixture(name="child_analyses")
def make_child_analyses(search_output):
    return search_output.children


def test_child_analysis(child_analyses):
    assert len(child_analyses) == 2


def test_child_analysis_pickles(child_analyses):
    assert child_analyses[0].example == "hello world"


def test_child_analysis_values(directory):
    aggregator = Aggregator.from_directory(
        directory,
        completed_only=True,
    )

    assert list(aggregator.child_values("example")) == [["hello world", "hello world"]]
    assert list(aggregator)[0].child_values("example") == ["hello world", "hello world"]


@pytest.fixture(name="aggregator")
def make_aggregator(session, directory):
    aggregator = af.Aggregator(session)
    aggregator.add_directory(
        directory,
        completed_only=True,
    )
    return aggregator


@requires_astropy
def test_database_aggregator(aggregator):
    assert list(aggregator.child_values("example")) == [
        ["hello world", "hello world"],
    ]


@requires_astropy
def test_child_values(aggregator):
    fit, *_ = list(aggregator)
    assert fit.child_values("example") == ["hello world", "hello world"]


@pytest.fixture(name="output_directory_copy")
def make_output_directory_copy(directory, tmp_path):
    """
    A copy of the search output whose own samples load.
    """
    copy = tmp_path / "search_output"
    shutil.copytree(directory / "search_output", copy)
    _write_samples(copy / "files")
    return copy


def _write_samples(files, info=True, table=True):
    files.mkdir(parents=True, exist_ok=True)
    if info:
        (files / "samples_info.json").write_text(
            json.dumps({"class_path": "autofit.non_linear.samples.samples.Samples"})
        )
    if table:
        (files / "samples.csv").write_text(
            "centre,normalization,sigma,log_likelihood,log_prior,log_posterior,weight\n"
            "1.0,2.0,3.0,-1.0,0.0,-1.0,1.0\n"
        )


def _scrape(session, output, caplog):
    af.Aggregator(session).add_directory(output.parent, completed_only=True)
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "autofit.database.aggregator.scrape"
        and record.levelname == "WARNING"
    ]


@requires_astropy
def test_absent_latents_and_child_samples_are_not_warned_about(
    session, output_directory_copy, caplog
):
    """
    An analysis need not define latent variables, and a child analysis has no samples
    of its own (they are its parent's): neither file being absent is a failed load.
    """
    assert _scrape(session, output_directory_copy, caplog) == []


@requires_astropy
def test_absent_samples_of_a_search_are_warned_about(
    session, output_directory_copy, caplog
):
    for name in ("samples.csv", "samples_info.json"):
        (output_directory_copy / "files" / name).unlink()

    (message,) = _scrape(session, output_directory_copy, caplog)
    assert message.startswith("Failed to load samples for ")
    assert message.endswith(
        f": there is no samples_info.json or samples.csv in {output_directory_copy / 'files'}"
    )


@requires_astropy
@pytest.mark.parametrize("info, table", [(True, False), (False, True)])
def test_half_written_latents_are_warned_about(
    session, output_directory_copy, caplog, info, table
):
    """
    A search writes the table and its info together, so one alone is a damaged output.
    """
    _write_samples(output_directory_copy / "files" / "latent", info=info, table=table)

    (message,) = _scrape(session, output_directory_copy, caplog)
    assert message.startswith("Failed to load latent variables for ")
    missing = "samples.csv" if info else "samples_info.json"
    assert f": there is no {missing} in " in message


@requires_astropy
def test_half_written_child_samples_are_warned_about(
    session, output_directory_copy, caplog
):
    _write_samples(
        output_directory_copy / "analyses" / "analysis_0" / "files", table=False
    )

    (message,) = _scrape(session, output_directory_copy, caplog)
    assert message.startswith("Failed to load samples for ")
