"""
The name and path prefix of a search are not part of its identifier, under which an output
folder is added to a database. Two fits which only differ by these must not share a row.
"""

import shutil
from pathlib import Path

import pytest

from autonerves import conf

import autofit as af
from autofit import exc
from autofit.database.aggregator.scrape import Scraper


@pytest.fixture(autouse=True)
def write_everything(monkeypatch):
    monkeypatch.setenv("PYAUTO_SKIP_VISUALIZATION", "1")
    monkeypatch.setitem(conf.instance["general"]["output"], "samples_to_csv", True)
    monkeypatch.setitem(conf.instance["general"]["output"], "remove_files", False)


class Analysis(af.Analysis):
    """The best log likelihood is within 25 of ``offset``, so it tells the data apart."""

    def __init__(self, offset):
        super().__init__(use_jax=False)
        self.offset = offset

    def log_likelihood_function(self, instance):
        return self.offset - (instance.centre - 1.0) ** 2

    def save_results(self, paths, result):
        """Without a file, the folder of a child analysis is not written."""
        paths.save_json("offset", self.offset)


def _model(upper_limit=10.0):
    return af.Model(
        af.ex.Gaussian,
        centre=af.UniformPrior(lower_limit=0.0, upper_limit=upper_limit),
        normalization=1.0,
        sigma=1.0,
    )


def _fit(offset=10.0, upper_limit=10.0, session=None, **kwargs):
    search = af.Drawer(**{"name": "a", "total_draws": 3, "session": session, **kwargs})
    result = search.fit(model=_model(upper_limit), analysis=Analysis(offset))
    return max(result.samples.log_likelihood_list)


def _forget_search(folder):
    """Make the output in the folder one whose name and path prefix are not known."""
    (search_json,) = folder.rglob("search.json")
    search_json.unlink()
    (search_json.parent.parent / "metadata").write_text("name=a")


def _add(session, folder):
    af.Aggregator(session).add_directory(str(folder))


def _rows(session):
    """The name, path prefix, and the best log likelihood of the row and of its samples."""
    return {
        (
            row.name,
            row.path_prefix,
            row.max_log_likelihood,
            max(row.samples.log_likelihood_list),
        )
        for row in session.query(af.db.Fit).all()
    }


def _is_clean(session):
    return not (session.new or session.dirty or session.deleted)


def _is_of(offset):
    return pytest.approx(offset, abs=26.0)


@pytest.mark.parametrize(
    "first, second",
    [
        (dict(path_prefix="lens_0"), dict(path_prefix="lens_1")),
        (dict(name="a"), dict(name="b")),
        (dict(path_prefix="lens_0"), dict()),
        (dict(name=None, path_prefix="lens_0"), dict(name=None, path_prefix="lens_1")),
        (
            dict(path_prefix="", unique_tag="t"),
            dict(path_prefix="lens", unique_tag="t"),
        ),
    ],
)
@pytest.mark.parametrize("together", [True, False])
def test__another_name_is_refused(session, output_directory, first, second, together):
    # A fit with a row of its own, which is not to be added without the others.
    _fit(upper_limit=9.0, path_prefix="other")
    _fit(10.0, **first)
    if not together:
        _add(session, output_directory)
    before = _rows(session)
    _fit(110.0, **second)

    with pytest.raises(exc.AggregatorException, match="unique_tag") as error:
        _add(session, output_directory)

    for kwargs in (first, second):
        path = Path(kwargs.get("path_prefix", "")) / (kwargs.get("name", "a") or "")
        assert path.as_posix() in str(error.value)

    assert _is_clean(session)
    assert _rows(session) == before
    assert len(before) == (0 if together else 2)


@pytest.mark.parametrize("name", ["a", "z"])
def test__path_prefix_which_is_the_unique_tag(session, output_directory, name):
    """
    It is only the old form of a path prefix (below) in a row of the database. The name
    changes which of the two folders is read first.
    """
    _fit(10.0, name=name, unique_tag="t")
    _fit(110.0, name=name, unique_tag="t", path_prefix="t")

    with pytest.raises(exc.AggregatorException):
        _add(session, output_directory)
    assert _rows(session) == set()


def test__zipped_outputs(session, output_directory, monkeypatch):
    monkeypatch.setitem(conf.instance["general"]["output"], "remove_files", True)
    for i in range(2):
        _fit(path_prefix=f"lens_{i}")
    assert len(list(output_directory.rglob("*.zip"))) == 2

    with pytest.raises(exc.AggregatorException):
        _add(session, output_directory)
    assert _rows(session) == set()


def test__unique_tags_tell_them_apart(session, output_directory):
    for i, offset in enumerate((10.0, 110.0)):
        _fit(offset, path_prefix=f"lens_{i}", unique_tag=f"lens_{i}")
    _add(session, output_directory)

    rows = {prefix: values for _, prefix, *values in _rows(session)}
    assert rows == {"lens_0": [_is_of(10.0)] * 2, "lens_1": [_is_of(110.0)] * 2}


def test__the_same_folder_twice(session, output_directory):
    _fit(path_prefix="lens")
    _add(session, output_directory)
    before = _rows(session)

    _add(session, output_directory)
    assert _rows(session) == before


def test__samples_file_which_was_deleted(session, output_directory):
    """The samples in the database are kept."""
    _fit(path_prefix="lens")
    _add(session, output_directory)
    before = _rows(session)

    (samples_csv,) = output_directory.rglob("samples.csv")
    samples_csv.unlink()
    _add(session, output_directory)
    session.expire_all()
    assert _rows(session) == before


def test__unfinished_copy_of_a_finished_fit(session, output_directory):
    """It does not replace the finished fit."""
    _fit(10.0, path_prefix="lens")
    _add(session, output_directory)
    before = _rows(session)

    shutil.rmtree(output_directory / "lens")
    _fit(110.0, path_prefix="lens")
    (completed,) = output_directory.rglob(".completed")
    completed.unlink()
    for archive in output_directory.rglob("*.zip"):
        archive.unlink()

    _add(session, output_directory)
    assert _rows(session) == before
    assert session.query(af.db.Fit).one().is_complete


def test__later_fit_with_a_session(session, output_directory):
    _fit(path_prefix="lens_0")
    _add(session, output_directory)

    with pytest.raises(exc.FitNameMismatch):
        _fit(110.0, path_prefix="lens_1", session=session)

    assert _fit(110.0, path_prefix="lens_0", session=session) == _is_of(10.0)


def test__row_without_a_path_prefix(session, output_directory):
    """
    It was added before the prefix was recorded. It gets that of its folder.
    """
    _fit(path_prefix="lens_0")
    _add(session, output_directory)
    (row,) = session.query(af.db.Fit).all()
    row.path_prefix = None
    session.commit()

    _add(session, output_directory)
    assert [prefix for _, prefix, *_ in _rows(session)] == ["lens_0"]

    row.path_prefix = None
    session.commit()
    before = _rows(session)
    _fit(110.0, path_prefix="lens_1")

    with pytest.raises(exc.AggregatorException):
        _add(session, output_directory)
    assert _rows(session) == before


@pytest.mark.parametrize("path_prefix", ["lens", ""])
def test__row_with_the_unique_tag_in_its_path_prefix(
    session, output_directory, path_prefix
):
    """Releases until 2024 stored it like this."""
    _fit(path_prefix=path_prefix, unique_tag="tag")
    _add(session, output_directory)
    (row,) = session.query(af.db.Fit).all()
    row.path_prefix = str(Path(path_prefix) / "tag")
    session.commit()

    _add(session, output_directory)


def test__output_with_the_unique_tag_in_its_path_prefix(session, output_directory):
    """The output of an old release, of a fit which was made again with a session."""
    _fit(path_prefix="lens/tag", unique_tag="tag")
    _add(session, output_directory)
    (row,) = session.query(af.db.Fit).all()
    row.path_prefix = "lens"
    session.commit()

    _add(session, output_directory)


def test__grid_search(session, output_directory):
    model = _model()
    af.SearchGridSearch(
        search=af.Drawer(name="grid", total_draws=3), number_of_steps=2
    ).fit(model=model, analysis=Analysis(10.0), grid_priors=[model.centre])
    Scraper(output_directory, session).scrape()
    session.commit()

    assert session.query(af.db.Fit).filter(af.db.Fit.name.like("grid%")).count() == 2


def test__custom_identifiers(session, output_directory):
    """Nothing is added if one is refused."""
    for i in range(2):
        search = af.Drawer(name="a", total_draws=3)
        search.paths = af.DirectoryPaths(
            name="a", path_prefix=f"lens_{i}", identifier="run"
        )
        search.fit(model=_model(), analysis=Analysis(10.0))

    with pytest.raises(exc.AggregatorException, match="custom identifier"):
        _add(session, output_directory)

    assert _is_clean(session)
    assert session.query(af.db.Fit).count() == 0


def test__row_without_a_path_prefix_and_another_fit(session, output_directory):
    """It cannot be told that this is another fit. The row is not of both, and says which."""
    _fit(path_prefix="lens_0")
    _add(session, output_directory / "lens_0")
    (row,) = session.query(af.db.Fit).all()
    row.path_prefix = None
    session.commit()
    _fit(110.0, path_prefix="lens_1")

    _add(session, output_directory / "lens_1")
    ((_, path_prefix, *values),) = _rows(session)
    assert path_prefix == "lens_1"
    assert values == [_is_of(110.0)] * 2

    with pytest.raises(exc.AggregatorException):
        _add(session, output_directory / "lens_0")


@pytest.mark.parametrize("path_prefix", ["lens", None])
def test__output_whose_search_cannot_be_loaded(session, output_directory, path_prefix):
    """Its name is not known, so it is not refused."""
    _fit(path_prefix="lens")
    _add(session, output_directory)
    (row,) = session.query(af.db.Fit).all()
    row.path_prefix = path_prefix
    session.commit()

    _forget_search(output_directory)

    _add(session, output_directory)
    assert row.path_prefix == path_prefix


@pytest.mark.parametrize("unknown", range(3))
def test__output_whose_search_cannot_be_loaded_does_not_hide_others(
    session, output_directory, unknown
):
    for i in range(3):
        _fit(10.0 + 100.0 * i, path_prefix=f"lens_{i}")
    _forget_search(output_directory / f"lens_{unknown}")

    with pytest.raises(exc.AggregatorException):
        _add(session, output_directory)
    assert session.query(af.db.Fit).count() == 0


@pytest.mark.parametrize("folders", [("a", "b"), ("b", "a")])
def test__custom_identifier_of_a_child_analysis(session, output_directory, folders):
    """Child 0 of the graph fit ``run`` has the identifier ``run_0``."""

    def fit(folder, identifier, model, analysis):
        search = af.Drawer(name="a", total_draws=3)
        search.paths = af.DirectoryPaths(
            name="a", path_prefix=folder, identifier=identifier
        )
        search.fit(model=model, analysis=analysis)

    graph = af.FactorGraphModel(
        *(af.AnalysisFactor(_model(), Analysis(10.0)) for _ in range(2)), use_jax=False
    )
    fit(folders[0], "run", graph.global_prior_model, graph)
    assert list(output_directory.rglob("analyses/analysis_0"))
    fit(folders[1], "run_0", _model(), Analysis(10.0))

    with pytest.raises(exc.AggregatorException, match="run_0"):
        _add(session, output_directory)
    assert _is_clean(session)
    assert session.query(af.db.Fit).count() == 0
