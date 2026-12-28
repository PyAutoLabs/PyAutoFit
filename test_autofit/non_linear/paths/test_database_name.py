"""
The name and path prefix of a search are not part of its identifier, under which the row of a
fit is found in a database. Another name is another fit, so it must not be given that row.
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


def _model():
    return af.Model(
        af.ex.Gaussian,
        centre=af.UniformPrior(lower_limit=0.0, upper_limit=10.0),
        normalization=1.0,
        sigma=1.0,
    )


def _search(session, name="a", **kwargs):
    return af.Drawer(name=name, total_draws=3, session=session, **kwargs)


def _fit(search, offset=10.0):
    result = search.fit(model=_model(), analysis=Analysis(offset))
    return max(result.samples.log_likelihood_list)


def _grid_fit(search, offset=10.0, number_of_steps=2):
    model = _model()
    return af.SearchGridSearch(search=search, number_of_steps=number_of_steps).fit(
        model=model, analysis=Analysis(offset), grid_priors=[model.centre]
    )


def _rows(session):
    return {
        row.id: (row.name, row.path_prefix, row.max_log_likelihood)
        for row in session.query(af.db.Fit).all()
    }


@pytest.mark.parametrize(
    "first, second",
    [
        (dict(name="a"), dict(name="b")),
        (dict(name=None), dict(name="b")),
        (dict(path_prefix="lens_0"), dict(path_prefix="lens_1")),
        (dict(), dict(path_prefix=Path("lens_1"))),
    ],
)
def test__another_name_is_refused(session, output_directory, first, second):
    assert _fit(_search(session, **first)) == pytest.approx(10.0, abs=26.0)
    before = _rows(session)

    with pytest.raises(exc.FitNameMismatch, match="unique_tag"):
        _fit(_search(session, **second), offset=110.0)

    assert _rows(session) == before
    # The first is still found by its own name.
    assert _fit(_search(session, **first)) == pytest.approx(10.0, abs=26.0)


def test__unfinished_row_of_another_name_is_refused(session, output_directory):
    search = _search(session)
    search.paths.model = _model()
    search.paths.search = search
    search.paths.save_all(info={})
    assert not search.paths.is_complete

    with pytest.raises(exc.FitNameMismatch):
        _fit(_search(session, name="b"))


def test__unique_tags_tell_them_apart(session, output_directory):
    first = _fit(_search(session, name="a", unique_tag="lens_0"), offset=10.0)
    second = _fit(_search(session, name="b", unique_tag="lens_1"), offset=110.0)

    assert first == pytest.approx(10.0, abs=26.0)
    assert second == pytest.approx(110.0, abs=26.0)


@pytest.mark.parametrize("path_prefix", [Path("folder") / "lens", "folder/lens/"])
def test__the_same_fit_is_loaded(session, output_directory, path_prefix):
    _fit(_search(session, path_prefix="folder/lens"))

    # Not fitted again, so this is the first result.
    again = _fit(_search(session, path_prefix=path_prefix), offset=110.0)
    assert again == pytest.approx(10.0, abs=26.0)


@pytest.mark.parametrize("name", ["a", "folder/a", None])
def test__fit_scraped_from_its_folder_is_loaded(session, output_directory, name):
    _fit(_search(None, name=name, path_prefix="lens"))
    Scraper(directory=output_directory, session=session).scrape()
    session.commit()

    again = _fit(_search(session, name=name, path_prefix="lens"), offset=110.0)
    assert again == pytest.approx(10.0, abs=26.0)


@pytest.mark.parametrize("number_of_steps", [1, 2])
def test__grid_searches(session, output_directory, number_of_steps):
    def fit(name):
        return _grid_fit(_search(session, name=name), number_of_steps=number_of_steps)

    fit("a")
    fit("a")
    before = _rows(session)

    with pytest.raises(exc.FitNameMismatch):
        fit("b")

    assert _rows(session) == before


@pytest.mark.parametrize("unique_tag", [None, "tag"])
def test__cell_with_the_model_of_another_fit(session, output_directory, unique_tag):
    """The second cell is the ordinary fit. This is found before the first is fitted."""
    model = _model()
    model.centre = af.UniformPrior(lower_limit=5.0, upper_limit=10.0)
    _search(session, name="a").fit(model=model, analysis=Analysis(10.0))
    before = _rows(session)

    search = _search(session, name="a", unique_tag=unique_tag)

    if unique_tag is not None:
        assert len(_grid_fit(search).samples) == 2
        return

    with pytest.raises(exc.FitNameMismatch, match="cell of this grid search") as error:
        _grid_fit(search)

    assert "of the row" not in str(error.value)
    assert _rows(session) == before
    assert not session.new and not session.dirty


@pytest.mark.parametrize("path_prefix", ["lens", ""])
def test__row_with_the_unique_tag_in_its_path_prefix(
    session, output_directory, path_prefix
):
    """Releases until 2024 stored it like this."""
    kwargs = dict(path_prefix=path_prefix, unique_tag="tag")
    _fit(_search(session, **kwargs))

    (row,) = session.query(af.db.Fit).all()
    row.path_prefix = str(Path(path_prefix) / "tag")
    session.commit()

    again = _fit(_search(session, **kwargs), offset=110.0)
    assert again == pytest.approx(10.0, abs=26.0)


@pytest.mark.parametrize(
    "first, second",
    [
        (dict(name="a/"), dict(name="a")),
        (dict(name="f/a"), dict(name="a", path_prefix="f")),
    ],
)
def test__the_same_folder_is_the_same_fit(session, output_directory, first, second):
    _fit(_search(session, **first))

    again = _fit(_search(session, **second), offset=110.0)
    assert again == pytest.approx(10.0, abs=26.0)


def test__names_do_not_matter_without_a_session(output_directory):
    assert _fit(_search(None, name="a"), offset=10.0) == pytest.approx(10.0, abs=26.0)
    assert _fit(_search(None, name="b"), offset=110.0) == pytest.approx(110.0, abs=26.0)
