"""
The name and path prefix of a search are not part of its identifier, under which an output
folder is added to a database. Two fits which only differ by these must not share a row.
"""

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


def test__later_fit_with_a_session(session, output_directory):
    _fit(path_prefix="lens_0")
    _add(session, output_directory)

    with pytest.raises(exc.FitNameMismatch):
        _fit(110.0, path_prefix="lens_1", session=session)

    assert _fit(110.0, path_prefix="lens_0", session=session) == _is_of(10.0)


def test__row_without_a_path_prefix(session, output_directory):
    """It was added before the prefix was recorded. It gets that of its folder."""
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


def test__grid_search(session, output_directory):
    model = _model()
    af.SearchGridSearch(
        search=af.Drawer(name="grid", total_draws=3), number_of_steps=2
    ).fit(model=model, analysis=Analysis(10.0), grid_priors=[model.centre])
    Scraper(output_directory, session).scrape()
    session.commit()

    assert session.query(af.db.Fit).filter(af.db.Fit.name.like("grid%")).count() == 2


def test__folders_which_do_not_record_a_name(session, output_directory):
    """
    The fits of sensitivity mapping and of expectation propagation do not, and the user
    cannot give them a unique tag. They are not refused.
    """
    for i in range(2):
        paths = af.DirectoryPaths(name="mapping").for_sub_analysis(f"cell_{i}")
        search = af.Drawer(paths=paths, total_draws=3)
        search.fit(model=_model(), analysis=Analysis(10.0))
    _add(session, output_directory)

    (row,) = session.query(af.db.Fit).all()
    assert (row.name, row.path_prefix) == ("", "")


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
