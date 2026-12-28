"""
An output folder can be added to a database again, e.g. for the new fits in it. The fits, grid
searches and child analyses which are there keep their rows.
"""

import json
import shutil

import pytest

from autonerves import conf

import autofit as af
from autofit import exc
from test_autofit.database.test_graph_fit import _graph
from test_autofit.database.test_scrape_name import Analysis, _model
from test_autofit.database.test_scrape_sub_fits import _add, _map


@pytest.fixture(autouse=True)
def write_everything(monkeypatch):
    monkeypatch.setenv("PYAUTO_SKIP_VISUALIZATION", "1")
    monkeypatch.setitem(conf.instance["general"]["output"], "samples_to_csv", True)
    monkeypatch.setitem(conf.instance["general"]["output"], "remove_files", False)


def _grid(path_prefix=None, offset=10.0, upper_limit=10.0, session=None, **kwargs):
    model = _model(upper_limit)
    af.SearchGridSearch(
        search=af.Drawer(
            name="grid",
            path_prefix=path_prefix,
            total_draws=3,
            session=session,
            **kwargs,
        ),
        number_of_steps=2,
    ).fit(model=model, analysis=Analysis(offset), grid_priors=[model.centre])


def _first_cell(folder):
    """The folder of a cell, without the archives of the cells."""
    for archive in folder.rglob("centre_*.zip"):
        archive.unlink()
    return min(path for path in folder.rglob("centre_*") if path.is_dir())


def _fit_graph(**kwargs):
    graph = _graph()
    search = af.DynestyStatic(nlive=30, maxcall=300, **{"name": "graph", **kwargs})
    search.fit(model=graph.global_prior_model, analysis=graph)


def _delete_cells(folder):
    for path in list(folder.rglob("centre_*")):
        shutil.rmtree(path) if path.is_dir() else path.unlink()


def _all(session):
    """What is stored for every row, its number of children and its parent."""
    session.expire_all()
    return sorted(
        (
            row.id,
            row.parent_id,
            len(row.children),
            row.max_log_likelihood,
            row.is_complete,
            sorted(file.name for file in row.jsons),
        )
        for row in session.query(af.db.Fit)
    )


def _grids(session):
    return session.query(af.db.Fit).filter(af.db.Fit.is_grid_search).all()


@pytest.mark.parametrize("unique_tag", [None, "tag"])
@pytest.mark.parametrize("make", [_grid, _map, _fit_graph])
def test__folder_is_added_twice(session, output_directory, make, unique_tag):
    make(path_prefix="lens", unique_tag=unique_tag)
    _add(session, output_directory)
    before = _all(session)
    assert any(number_of_children for _, _, number_of_children, *_ in before)

    _add(session, output_directory)
    assert _all(session) == before


@pytest.mark.parametrize("make", [_grid, _map])
def test__copy_of_the_folder(session, output_directory, tmp_path, make):
    make(path_prefix="lens")
    _add(session, output_directory)
    before = _all(session)

    shutil.copytree(output_directory, tmp_path / "copy")
    _add(session, tmp_path / "copy")
    assert _all(session) == before


@pytest.mark.parametrize("unique_tag", [None, "tag"])
def test__different_grid_searches_with_one_unique_tag(
    session, output_directory, unique_tag
):
    _grid("lens_0", unique_tag=unique_tag)
    _add(session, output_directory)
    before = _all(session)

    _grid("lens_1", offset=110.0, upper_limit=20.0, unique_tag=unique_tag)
    _add(session, output_directory)

    first, second = _grids(session)
    assert first.unique_tag == second.unique_tag
    assert len(first.children) == len(second.children) == 2
    assert {cell.path_prefix for cell in first.children} == {"lens_0"}
    assert {cell.path_prefix for cell in second.children} == {"lens_1"}
    assert second.best_fit.max_log_likelihood > 20.0 > first.best_fit.max_log_likelihood
    after = _all(session)
    assert all(row in after for row in before)

    _add(session, output_directory)
    assert _all(session) == after


def test__a_mapping_and_a_grid_search(session, output_directory):
    _map("lens")
    _grid("lens")
    _add(session, output_directory)
    _add(session, output_directory)
    assert sorted(len(grid.children) for grid in _grids(session)) == [2, 4]


def test__grid_search_which_was_made_again(session, output_directory):
    _grid("lens")
    _add(session, output_directory)
    ids = {cell.id for cell in _grids(session)[0].children}

    shutil.rmtree(output_directory / "lens")
    _grid("lens", offset=110.0)
    _add(session, output_directory)
    (grid,) = _grids(session)
    assert {cell.id for cell in grid.children} == ids
    assert all(cell.max_log_likelihood > 20.0 for cell in grid.children)


def test__grid_search_which_was_not_finished(session, output_directory):
    """The cell and the end of the grid search are added to its row."""
    _grid("lens")
    cell = _first_cell(output_directory)
    kept = output_directory.parent / "kept"
    shutil.move(cell, kept)
    completed = cell.parent / ".completed"
    completed.unlink()
    _add(session, output_directory)
    (grid,) = _grids(session)
    assert len(grid.children) == 1 and not grid.is_complete

    shutil.move(kept, cell)
    completed.touch()
    _add(session, output_directory)
    (grid,) = _grids(session)
    assert len(grid.children) == 2 and grid.is_complete

    # An unfinished copy does not replace it.
    completed.unlink()
    _add(session, output_directory)
    assert _grids(session)[0].is_complete


def test__cell_which_was_added_alone(session, output_directory):
    _grid("lens")
    cell = _first_cell(output_directory)
    _add(session, cell)
    assert not _grids(session)

    _add(session, output_directory)
    (grid,) = _grids(session)
    assert len(grid.children) == 2


def test__grid_search_whose_cells_were_deleted(session, output_directory):
    """It cannot be told whether it is the one in the database, which is not changed."""
    _grid("lens_0")
    _add(session, output_directory)
    before = _all(session)
    (grid,) = _grids(session)
    results = [file.dict for file in grid.jsons]
    assert results

    shutil.rmtree(output_directory / "lens_0")
    _grid("lens_1", offset=110.0, upper_limit=20.0)
    _delete_cells(output_directory)
    _add(session, output_directory)
    assert _all(session) == before
    assert [file.dict for file in _grids(session)[0].jsons] == results


@pytest.mark.parametrize("is_added_before", [True, False])
def test__grid_search_in_the_folder_of_another(
    session, output_directory, is_added_before
):
    """The cells are those of the inner one only."""
    _grid("lens_0", unique_tag="outer")
    _grid("lens_1", offset=110.0, upper_limit=20.0, unique_tag="inner")
    if is_added_before:
        _add(session, output_directory)
    (outer,) = (output_directory / "lens_0").rglob(".is_grid_search")
    shutil.move(output_directory / "lens_1", outer.parent / "lens_1")

    for _ in range(2):
        _add(session, output_directory)
        cells = {
            grid.unique_tag: {cell.path_prefix for cell in grid.children}
            for grid in _grids(session)
        }
        assert cells == {"outer": {"lens_0"}, "inner": {"lens_1"}}
        assert all(len(grid.children) == 2 for grid in _grids(session))


def test__finished_grid_search_is_being_made_again(session, output_directory):
    """One of its cells is new, so what is stored for the finished one is not right."""
    _grid("lens")
    _add(session, output_directory)
    (grid,) = _grids(session)
    old = grid.get_json("result")

    shutil.rmtree(output_directory / "lens")
    _grid("lens", offset=110.0)
    cell = _first_cell(output_directory)
    (cell.parent / ".completed").unlink()
    shutil.rmtree(cell)
    (new,) = cell.parent.rglob("result.json")
    _add(session, output_directory)
    (grid,) = _grids(session)
    assert not grid.is_complete
    assert grid.get_json("result") != old

    new.unlink()
    shutil.rmtree(output_directory / "lens")
    _grid("lens", offset=210.0)
    (cell.parent / ".completed").unlink()
    (new,) = cell.parent.rglob("result.json")
    new.unlink()
    _add(session, output_directory)
    assert "result" not in _grids(session)[0]


@pytest.mark.parametrize("is_complete", [True, False])
def test__another_without_cells_is_there(session, output_directory, is_complete):
    """One with a result keeps its row. One which only began has nothing to keep."""
    _grid("lens_0")
    _delete_cells(output_directory)
    if not is_complete:
        for name in (".completed", "result.json"):
            for path in output_directory.rglob(name):
                path.unlink()
    _add(session, output_directory)
    before = _all(session)
    assert len(before) == 1

    shutil.rmtree(output_directory / "lens_0")
    _grid("lens_1", offset=110.0, upper_limit=20.0)
    _add(session, output_directory)
    grids = _grids(session)
    assert sorted(len(grid.children) for grid in grids) == [0, 2][not is_complete :]
    assert all(row in _all(session) for row in before) is is_complete


def test__mapping_without_cells_keeps_its_result(session, output_directory):
    """A mapping is never marked as finished."""
    _map("lens_0")
    _delete_cells(output_directory)
    _add(session, output_directory)
    before = _all(session)
    assert len(before) == 1

    _grid("lens_1")
    _add(session, output_directory)
    assert before[0] in _all(session)
    assert len(_grids(session)) == 2


def test__finished_and_unfinished_copy_in_one_folder(session, output_directory):
    """The unfinished copy has no cells which are finished."""
    _grid("lens")
    _add(session, output_directory)
    shutil.rmtree(output_directory / "lens")

    _grid("lens", offset=110.0)
    shutil.move(output_directory / "lens", output_directory / "1")
    _grid("lens", offset=210.0)
    for archive in (output_directory / "lens").rglob("*.zip"):
        archive.unlink()
    for completed in (output_directory / "lens").rglob(".completed"):
        completed.unlink()
    (result,) = (output_directory / "1").rglob("result.json")

    _add(session, output_directory)
    (grid,) = _grids(session)
    assert grid.is_complete
    assert grid.get_json("result") == json.loads(result.read_text())
    assert all(20.0 < cell.max_log_likelihood < 120.0 for cell in grid.children)


def test__two_without_cells(session, output_directory):
    _grid("lens_0")
    _grid("lens_1", offset=110.0, upper_limit=20.0)
    _delete_cells(output_directory)
    _add(session, output_directory / "lens_0")
    result = _grids(session)[0].get_json("result")
    _add(session, output_directory / "lens_1")
    (grid,) = _grids(session)
    assert grid.get_json("result") == result


@pytest.mark.parametrize("graph_first", [True, False])
def test__fit_with_the_identifier_of_a_child_analysis(
    session, output_directory, graph_first
):
    """Only a custom identifier can be that. Nothing is added if it is refused."""

    def fit_graph():
        graph = _graph()
        search = af.DynestyStatic(name="graph", nlive=30, maxcall=300)
        search.paths = af.DirectoryPaths(name="graph", identifier="run")
        search.fit(model=graph.global_prior_model, analysis=graph)

    def fit():
        search = af.Drawer(name="a", total_draws=3)
        search.paths = af.DirectoryPaths(name="a", identifier="run_0")
        search.fit(model=_model(), analysis=Analysis(10.0))

    first, second = (fit_graph, fit) if graph_first else (fit, fit_graph)
    first()
    _add(session, output_directory)
    before = _all(session)
    shutil.rmtree(output_directory)
    second()

    with pytest.raises(exc.AggregatorException, match="custom identifier"):
        _add(session, output_directory)
    assert _all(session) == before


def test__unique_tag_which_is_the_identifier_of_a_fit(session, output_directory):
    """The row of the fit is not that of the grid search."""
    search = af.Drawer(name="a", total_draws=3)
    search.paths = af.DirectoryPaths(name="a", identifier="tag")
    search.fit(model=_model(), analysis=Analysis(10.0))
    _grid("lens", unique_tag="tag")

    _add(session, output_directory)
    before = _all(session)
    (grid,) = _grids(session)
    assert grid.id != "tag" and len(grid.children) == 2

    _add(session, output_directory)
    assert _all(session) == before

    _delete_cells(output_directory)
    _add(session, output_directory)
    assert _all(session) == before
