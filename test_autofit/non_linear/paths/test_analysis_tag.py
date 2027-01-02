"""
``Analysis.identifier_tag``: an opt-in, opaque tag an analysis adds to the fit
identifier, recorded in ``files/analysis_tag.json`` and checked when a fit resumes or
reloads an output, so fits with different tags never share an output silently.
"""
import json
import zipfile
from pathlib import Path

import pytest

import autofit as af
from autofit import exc
from autofit.non_linear.analysis import identifier_tag_of
from autofit.non_linear.paths.abstract import NOT_RECORDED
from autofit.non_linear.paths.sub_directory_paths import SubDirectoryPaths
from autofit.non_linear.status.identity import dataset_identity_document


class TaggedAnalysis(af.m.MockAnalysis):
    def __init__(self, tag=None):
        super().__init__()
        self.tag = tag

    def identifier_tag(self):
        return self.tag


def _paths(**kwargs):
    paths = af.DirectoryPaths(name="analysis_tag", **kwargs)
    paths.model = af.Model(af.ex.Gaussian)
    # The default when the identifiers below were pinned.
    paths.search = af.DynestyStatic(walks=5)
    return paths


# --- identifier ------------------------------------------------------------------------


def test__no_tag__identifier_is_unchanged():
    """
    Pinned on main before the tag existed: an untagged fit keeps its output folder.
    """
    assert _paths().identifier == "e67aeedcce033d4c5a28d2578d746dab"
    assert _paths(unique_tag="obj").identifier == "69b3fe323dc74ea9c486f567888a1c18"


def test__tag__changes_identifier():
    untagged = _paths()

    tagged = _paths()
    tagged.analysis_tag = "tag_a"

    other = _paths()
    other.analysis_tag = "tag_b"

    assert len({untagged.identifier, tagged.identifier, other.identifier}) == 3
    assert tagged.identifier in str(tagged.output_path)


def test__tag__never_hashes_like_a_unique_tag_of_the_same_text():
    unique = _paths(unique_tag="same")

    tagged = _paths()
    tagged.analysis_tag = "same"

    assert unique.identifier != tagged.identifier


def test__setting_tag__resets_cached_identifier():
    paths = _paths()
    before = paths.identifier
    paths.analysis_tag = "tag_a"
    assert paths.identifier != before
    paths.analysis_tag = None
    assert paths.identifier == before


def test__default_analysis__has_no_tag():
    assert af.m.MockAnalysis().identifier_tag() is None
    assert identifier_tag_of(af.m.MockAnalysis()) is None
    assert identifier_tag_of(object()) is None


def test__non_string_tag__raises():
    with pytest.raises(TypeError, match="must return a str or None"):
        identifier_tag_of(TaggedAnalysis(tag=1))


# --- record ----------------------------------------------------------------------------


def test__save_all__records_tag_only_when_set():
    paths = _paths()
    paths.analysis_tag = "tag_a"
    paths.save_all()

    record = Path(paths.output_path) / "files" / "analysis_tag.json"
    assert json.loads(record.read_text()) == {"analysis_tag": "tag_a"}
    assert paths.recorded_analysis_tag() == "tag_a"

    untagged = _paths()
    untagged.save_all()
    assert not (Path(untagged.output_path) / "files" / "analysis_tag.json").exists()
    assert untagged.recorded_analysis_tag() is NOT_RECORDED


def test__dataset_identity__echoes_tag_only_when_set():
    assert dataset_identity_document(None, unique_tag="obj")["object_id"] == "obj"
    assert "analysis_tag" not in dataset_identity_document(None, unique_tag="obj")

    document = dataset_identity_document(None, unique_tag="obj", analysis_tag="tag_a")
    assert document["analysis_tag"] == "tag_a"


# --- resume / reload check -------------------------------------------------------------


def _snapshot(directory: Path):
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _incomplete_tagged_output(paths, tag):
    """
    An incomplete output folder written by a fit whose analysis had tag ``tag``.
    """
    files = Path(paths.output_path) / "files"
    files.mkdir(parents=True)
    (files / "analysis_tag.json").write_text(json.dumps({"analysis_tag": tag}))
    (files / "model.json").write_text('{"sentinel": "first fit"}')
    (files / "search.json").write_text('{"sentinel": "first fit"}')
    return Path(paths.output_path)


@pytest.mark.parametrize(
    "paths_kwargs",
    [
        {"identifier": "custom_identifier"},
        {"is_identifier_in_paths": False},
    ],
    ids=["custom_identifier", "identifier_not_in_paths"],
)
@pytest.mark.parametrize("resume_tag", ["tag_b", None])
def test__resume_with_other_tag__raises_before_anything_is_written(
    paths_kwargs, resume_tag
):
    """
    A custom ``identifier=`` and ``is_identifier_in_paths=False`` bypass the hash, so
    the recorded tag is what keeps a fit of another tag out of the folder.
    """
    search = af.m.MockSearch(name="tag_resume")
    search.paths = af.DirectoryPaths(name="tag_resume", **paths_kwargs)
    search.paths.model = af.Model(af.m.MockClassx2)

    output = _incomplete_tagged_output(search.paths, tag="tag_a")
    before = _snapshot(output)

    with pytest.raises(exc.SearchException, match="'tag_a'"):
        search.fit(
            model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag=resume_tag)
        )

    assert _snapshot(output) == before


def test__no_record__is_not_checked():
    """
    An output with no record (untagged, or written before the tag existed) resumes.
    """
    paths = af.DirectoryPaths(name="tag_resume", identifier="legacy_identifier")
    paths.analysis_tag = "tag_a"
    paths.check_analysis_tag("tag_a")
    paths.check_analysis_tag(None)


def test__matching_record__is_accepted():
    paths = af.DirectoryPaths(name="tag_resume", identifier="matching_identifier")
    paths.analysis_tag = "tag_a"
    paths.save_analysis_tag()
    paths.check_analysis_tag("tag_a")
    with pytest.raises(exc.SearchException):
        paths.check_analysis_tag("tag_b")


def test__completed_fit_reloaded_with_other_tag__raises(monkeypatch):
    """
    A completed (zipped) fit reloaded under another tag raises after ``restore``
    extracts it; the same tag reloads it.
    """
    monkeypatch.setenv("PYAUTO_TEST_MODE", "3")

    def search():
        search = af.DynestyStatic(name="tag_completed")
        # Not a custom ``identifier=``: on main a fit with one cannot write its
        # ``.identifier`` file (``save_identifier`` expects an ``Identifier``).
        search.paths = af.DirectoryPaths(
            name="tag_completed", is_identifier_in_paths=False
        )
        return search

    first = search()
    first.fit(model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag="tag_a"))
    assert first.paths.is_complete

    with pytest.raises(exc.SearchException, match="'tag_b'"):
        search().fit(
            model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag="tag_b")
        )

    reloaded = search()

    def _poison(*args, **kwargs):
        raise AssertionError("start_resume_fit taken: the fit was not reloaded")

    monkeypatch.setattr(reloaded, "start_resume_fit", _poison)
    result = reloaded.fit(
        model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag="tag_a")
    )
    assert result is not None


# --- factor graphs ---------------------------------------------------------------------


def _graph(*tags):
    return af.FactorGraphModel(
        *[
            af.AnalysisFactor(af.Model(af.m.MockClassx2), TaggedAnalysis(tag=tag))
            for tag in tags
        ]
    )


def test__factor_graph__agreeing_tags():
    assert _graph(None, None).identifier_tag() is None
    assert _graph("tag_a", "tag_a").identifier_tag() == "tag_a"
    assert identifier_tag_of(_graph("tag_a", "tag_a")) == "tag_a"


@pytest.mark.parametrize("tags", [("tag_a", "tag_b"), ("tag_a", None)])
def test__factor_graph__disagreeing_tags_raise(tags):
    with pytest.raises(exc.SearchException, match="different identifier tags"):
        _graph(*tags).identifier_tag()


def test__factor_graph__disagreeing_tags_raise_on_fit():
    graph = _graph("tag_a", "tag_b")
    search = af.m.MockSearch(name="tag_graph")

    with pytest.raises(exc.SearchException, match="different identifier tags"):
        search.fit(model=graph.global_prior_model, analysis=graph)


# --- child paths -----------------------------------------------------------------------


def test__directory_child__carries_tag():
    paths = _paths()
    paths.analysis_tag = "tag_a"

    child = paths.create_child(name="child")
    assert child.analysis_tag == "tag_a"

    sub = SubDirectoryPaths(parent=paths, analysis_name="sub")
    assert sub.analysis_tag == "tag_a"


def test__grid_search_cell__carries_tag():
    grid_search = af.SearchGridSearch(
        search=af.m.MockSearch(name="tag_grid"), number_of_steps=2
    )
    grid_search.paths.model = af.Model(af.m.MockClassx2)
    grid_search.paths.analysis_tag = "tag_a"

    cell = grid_search.search_instance(name_path="cell")
    assert cell.paths.analysis_tag == "tag_a"


def test__database_paths__carry_record_and_check_tag(session):
    def paths():
        paths = af.DatabasePaths(session, name="tag_database")
        paths.model = af.Model(af.ex.Gaussian)
        paths.search = af.DynestyStatic()
        return paths

    untagged = paths()

    tagged = paths()
    tagged.analysis_tag = "tag_a"
    assert tagged.identifier != untagged.identifier

    child = tagged.create_child(name="child")
    assert child.analysis_tag == "tag_a"

    sub = SubDirectoryPaths(parent=tagged, analysis_name="sub")
    assert sub.analysis_tag == "tag_a"

    assert tagged.recorded_analysis_tag() is NOT_RECORDED
    tagged.save_all(info=None)
    assert tagged.recorded_analysis_tag() == "tag_a"
    tagged.check_analysis_tag("tag_a")
    with pytest.raises(exc.SearchException):
        tagged.check_analysis_tag("tag_b")

    untagged.save_all(info=None)
    assert untagged.recorded_analysis_tag() is NOT_RECORDED


# --- review fixes (PyAutoFit#1857) -----------------------------------------------------


def test__with_model__forwards_tag():
    """
    ``with_model`` wraps the analysis in a ``ModelAnalysis``, whose inherited
    ``identifier_tag`` must not shadow the wrapped analysis's tag.
    """
    model = af.Model(af.m.MockClassx2)

    wrapped = TaggedAnalysis(tag="north").with_model(model)
    assert wrapped.identifier_tag() == "north"
    assert identifier_tag_of(wrapped) == "north"

    assert identifier_tag_of(TaggedAnalysis(tag=None).with_model(model)) is None


def test__with_model__wrapped_in_a_graph_is_checked():
    model = af.Model(af.m.MockClassx2)
    graph = af.FactorGraphModel(
        af.AnalysisFactor(model, TaggedAnalysis(tag="north").with_model(model)),
        af.AnalysisFactor(af.Model(af.m.MockClassx2), TaggedAnalysis(tag=None)),
    )
    with pytest.raises(exc.SearchException, match="different identifier tags"):
        graph.identifier_tag()

    with pytest.raises(exc.SearchException, match="different identifier tags"):
        identifier_tag_of(graph.with_model(graph.global_prior_model))


def test__with_model__tagged_fit_gets_tagged_identifier():
    model = af.Model(af.m.MockClassx2)

    def identifier(analysis):
        search = af.m.MockSearch(name="tag_with_model")
        search.paths = af.DirectoryPaths(name="tag_with_model")
        search.fit(model=model, analysis=analysis)
        return search.paths.identifier

    assert identifier(TaggedAnalysis(tag="north").with_model(model)) == identifier(
        TaggedAnalysis(tag="north")
    )
    assert identifier(TaggedAnalysis(tag="north").with_model(model)) != identifier(
        TaggedAnalysis(tag=None)
    )


def test__factor_graph__duplicate_names_are_all_compared():
    graph = af.FactorGraphModel(
        af.AnalysisFactor(
            af.Model(af.m.MockClassx2), TaggedAnalysis(tag="north"), name="same"
        ),
        af.AnalysisFactor(
            af.Model(af.m.MockClassx2), TaggedAnalysis(tag=None), name="same"
        ),
    )
    with pytest.raises(exc.SearchException, match="different identifier tags"):
        graph.identifier_tag()


def test__tagged_hash__unambiguous_with_unique_tag_text():
    """
    A ``unique_tag`` spelling the tagged hash input must not produce the tagged
    identifier (dot-joining a keyed tag would flatten it into ordinary text).
    """
    tagged = _paths()
    tagged.analysis_tag = "north"

    for unique_tag in ("analysis_tag.north", "north", "analysis_tag"):
        assert _paths(unique_tag=unique_tag).identifier != tagged.identifier

    tagged_unique = _paths(unique_tag="obj")
    tagged_unique.analysis_tag = "north"
    assert tagged_unique.identifier != _paths(unique_tag="obj.analysis_tag.north").identifier
    assert tagged_unique.identifier != _paths(unique_tag="obj.north").identifier


def test__persisted_identifier__reconstructs_tagged_and_untagged():
    from autofit.aggregator.search_output import SearchOutput
    from autofit.mapper.identifier import identifier_from_description

    for tag in (None, "north"):
        paths = _paths(unique_tag="obj")
        paths.analysis_tag = tag
        paths.save_all()
        assert identifier_from_description(paths._identifier.description) == (
            paths.identifier
        )
        assert SearchOutput(Path(paths.output_path)).persisted_identifier == (
            paths.identifier
        )


def _fit_completed(name, tag, monkeypatch):
    monkeypatch.setenv("PYAUTO_TEST_MODE", "3")
    search = af.DynestyStatic(name=name)
    search.paths = af.DirectoryPaths(name=name, is_identifier_in_paths=False)
    search.fit(model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag=tag))
    assert search.paths.is_complete
    return search


def test__refusal__is_not_recorded_as_a_failed_attempt(monkeypatch):
    """
    The status record, its history and traceback sit beside the output: a refused
    reload must leave every one of them (and the output) as it was.
    """
    first = _fit_completed("tag_status", "tag_a", monkeypatch)
    parent = Path(first.paths.output_path).parent
    before = _snapshot(parent)
    assert any(name.endswith(".status.json") for name in before)

    search = af.DynestyStatic(name="tag_status")
    search.paths = af.DirectoryPaths(name="tag_status", is_identifier_in_paths=False)
    with pytest.raises(exc.AnalysisTagMismatch):
        search.fit(
            model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag="tag_b")
        )

    assert _snapshot(parent) == before


def _zip_tagged(paths, tag):
    """
    A completed zip at ``paths``'s zip path recording ``tag``.
    """
    import zipfile

    Path(paths._zip_path).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(paths._zip_path, "w") as f:
        f.writestr("files/analysis_tag.json", json.dumps({"analysis_tag": tag}))
        f.writestr("files/model.json", '{"sentinel": "zipped fit"}')
        f.writestr(".completed", "")


def _search_on(identifier):
    search = af.m.MockSearch(name="tag_stores")
    search.paths = af.DirectoryPaths(name="tag_stores", identifier=identifier)
    search.paths.model = af.Model(af.m.MockClassx2)
    return search


@pytest.mark.parametrize("resume_tag", ["tag_a", "tag_b"])
def test__stale_zip_beside_interrupted_output__refused_untouched(resume_tag):
    """
    An interrupted output tagged A beside a stale zip tagged B: whichever tag
    resumes, one store disagrees, and the refusal happens before ``restore`` could
    replace A's folder with the zip's contents or delete the zip.
    """
    search = _search_on("stores_both")
    output = _incomplete_tagged_output(search.paths, tag="tag_a")
    _zip_tagged(search.paths, "tag_b")
    parent = output.parent
    before = _snapshot(parent)

    with pytest.raises(exc.AnalysisTagMismatch):
        search.fit(
            model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag=resume_tag)
        )

    assert _snapshot(parent) == before


def test__refused_reload_of_zip__leaves_no_extracted_directory():
    search = _search_on("stores_zip_only")
    output = Path(search.paths.output_path)
    _zip_tagged(search.paths, "tag_b")
    zip_bytes = Path(search.paths._zip_path).read_bytes()

    with pytest.raises(exc.AnalysisTagMismatch):
        search.fit(
            model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag="tag_a")
        )

    assert not output.exists()
    assert Path(search.paths._zip_path).read_bytes() == zip_bytes


def test__database__check_creates_no_row(session):
    from autofit.database.model import Fit

    for tag in (None, "tag_a"):
        parent = af.DatabasePaths(session, name="tag_db_parent")
        parent.model = af.Model(af.ex.Gaussian)
        parent.search = af.DynestyStatic()

        paths = af.DatabasePaths(session, name="tag_db_check", parent=parent)
        paths.model = af.Model(af.ex.Gaussian)
        paths.search = af.DynestyStatic()
        paths.analysis_tag = tag

        paths.check_analysis_tag()

        assert paths._fit is None
        assert parent._fit is None
        assert not session.new
        assert session.query(Fit).count() == 0


def test__database__stale_cached_row_is_not_checked_or_reused(session):
    paths = af.DatabasePaths(session, name="tag_db_stale")
    paths.model = af.Model(af.ex.Gaussian)
    paths.search = af.DynestyStatic()
    paths.analysis_tag = "tag_a"
    paths.save_all(info=None)
    row_a = paths.fit
    assert paths.recorded_analysis_tag() == "tag_a"

    paths.analysis_tag = "tag_b"
    assert paths.recorded_analysis_tag() is NOT_RECORDED
    paths.check_analysis_tag()
    assert paths.fit is not row_a
    assert paths.fit.id == paths.identifier

    paths.analysis_tag = None
    assert paths.fit is not row_a
    assert paths.fit.id == paths.identifier


# --- grid search -----------------------------------------------------------------------


def _grid(paths):
    from autofit import Sample
    from autofit.non_linear.mock.mock_samples_summary import MockSamplesSummary

    model = af.Collection(component=af.Model(af.m.MockClassx2Tuple))
    grid_search = af.SearchGridSearch(
        search=af.m.MockMLE(
            samples_summary=MockSamplesSummary(
                model=model,
                median_pdf_sample=Sample(
                    log_likelihood=1.0,
                    log_prior=0.0,
                    weight=0.0,
                    kwargs={
                        "component.one_tuple.one_tuple_0": 0,
                        "component.one_tuple.one_tuple_1": 1,
                    },
                ),
            )
        ),
        number_of_steps=2,
    )
    grid_search.search.paths = paths
    return grid_search, model


def _fit_grid(paths, tag):
    grid_search, model = _grid(paths)
    grid_search.fit(
        model=model,
        analysis=TaggedAnalysis(tag=tag),
        grid_priors=[model.component.one_tuple.one_tuple_0],
    )
    return grid_search


def test__grid__parent_with_other_tag_refused_before_jobs():
    paths = af.DirectoryPaths(name="tag_grid_refuse", identifier="shared_grid")
    output = _incomplete_tagged_output(paths, tag="tag_a")
    before = _snapshot(output)

    with pytest.raises(exc.AnalysisTagMismatch):
        _fit_grid(paths, "tag_b")

    assert _snapshot(output) == before
    assert sorted(p.name for p in output.iterdir()) == ["files"]


def test__grid__tagged_parent_records_tag_and_scrapes_by_identifier(session):
    from autofit.aggregator.aggregator import Aggregator
    from autofit.database.aggregator.scrape import Scraper
    from autofit.database.model import Fit

    grids = {
        tag: _fit_grid(af.DirectoryPaths(name="tag_grid", unique_tag="obj"), tag)
        for tag in ("tag_a", "tag_b", None)
    }

    for tag, grid_search in grids.items():
        record = Path(grid_search.paths.output_path) / "files" / "analysis_tag.json"
        assert record.exists() == (tag is not None)
    assert not (Path(grids[None].paths.output_path) / ".identifier").exists()

    root = Path(grids["tag_a"].paths.output_path).parent
    outputs = Aggregator.from_directory(root).grid_search_outputs
    ids = {output.recorded_analysis_tag: output.id for output in outputs}

    assert ids[None] == "obj"
    for tag in ("tag_a", "tag_b"):
        assert ids[tag] == grids[tag].paths.identifier
    assert len(set(ids.values())) == 3

    Scraper(root, session).scrape()
    session.flush()
    rows = session.query(Fit).filter(Fit.is_grid_search == True).all()  # noqa: E712
    assert sorted(row.id for row in rows) == sorted(ids.values())


@pytest.mark.parametrize("tag", [None, "tag_a"])
def test__check__creates_no_folder(tag):
    """
    Checking an output that does not exist yet (tagged or untagged) creates nothing.
    """
    paths = af.DirectoryPaths(name="tag_no_folder", identifier=f"no_folder_{tag}")
    paths.analysis_tag = tag
    paths.check_analysis_tag(archive=True)
    assert not Path(paths.output_path).exists()
    assert not Path(paths.output_path).parent.exists()


# --- untagged output resumed by a tagged analysis (2b, PyAutoGalaxy#851) ---------------


def _untagged_fit_marker(output: Path, marker: str):
    """
    Give the untagged output at ``output`` the trace of a fit named by ``marker``.
    """
    files = output / "files"
    files.mkdir(parents=True, exist_ok=True)
    (files / "model.json").write_text('{"sentinel": "untagged fit"}')
    if marker == ".completed":
        (output / ".completed").write_text("")
    elif marker == "samples.csv":
        (files / "samples.csv").write_text("log_likelihood\n1.0\n")
    elif marker == "search_internal":
        (files / "search_internal").mkdir()


@pytest.mark.parametrize("marker", [".completed", "samples.csv", "search_internal"])
@pytest.mark.parametrize(
    "paths_kwargs",
    [{"identifier": "untagged_custom"}, {"is_identifier_in_paths": False}],
    ids=["custom_identifier", "identifier_not_in_paths"],
)
def test__untagged_output_holding_a_fit__refused_for_tagged_analysis(
    marker, paths_kwargs
):
    """
    An output with no tag record that already holds a fit, resumed by a tagged
    analysis, would become a mixed fit labelled tagged: refused, untouched.
    """
    search = af.m.MockSearch(name="untagged_resume")
    search.paths = af.DirectoryPaths(name="untagged_resume", **paths_kwargs)
    search.paths.model = af.Model(af.m.MockClassx2)
    output = Path(search.paths.output_path)
    _untagged_fit_marker(output, marker)
    before = _snapshot(output)

    with pytest.raises(exc.AnalysisTagMismatch, match="None"):
        search.fit(
            model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag="tag_a")
        )

    assert _snapshot(output) == before


def test__untagged_zip__refused_for_tagged_analysis():
    import zipfile

    search = _search_on("untagged_zip")
    Path(search.paths._zip_path).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(search.paths._zip_path, "w") as f:
        f.writestr("files/model.json", '{"sentinel": "untagged zipped fit"}')
        f.writestr(".completed", "")
    zip_bytes = Path(search.paths._zip_path).read_bytes()

    with pytest.raises(exc.AnalysisTagMismatch):
        search.fit(
            model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag="tag_a")
        )

    assert not Path(search.paths.output_path).exists()
    assert Path(search.paths._zip_path).read_bytes() == zip_bytes


@pytest.mark.parametrize("marker", [None, "metadata"])
def test__untagged_empty_or_metadata_only_output__allowed_for_tagged_analysis(marker):
    paths = af.DirectoryPaths(name="untagged_empty", identifier=f"empty_{marker}")
    paths.analysis_tag = "tag_a"
    if marker == "metadata":
        _untagged_fit_marker(Path(paths.output_path), marker)
    paths.check_analysis_tag(archive=True)


@pytest.mark.parametrize("marker", [".completed", "samples.csv", "search_internal"])
def test__untagged_output_holding_a_fit__still_resumes_untagged(marker):
    paths = af.DirectoryPaths(name="untagged_untagged", identifier=f"uu_{marker}")
    _untagged_fit_marker(Path(paths.output_path), marker)
    paths.check_analysis_tag(None, archive=True)


def test__database__untagged_row_holding_a_fit__refused_for_tagged_analysis(session):
    """
    A database row with no tag record: metadata only is allowed, a completed fit is
    refused for a tagged analysis (and still accepted untagged).
    """
    paths = af.DatabasePaths(session, name="untagged_db")
    paths.model = af.Model(af.ex.Gaussian)
    paths.search = af.DynestyStatic()
    paths.save_all(info=None)
    session.commit()

    paths.check_analysis_tag("tag_a", archive=True)

    paths.completed()
    session.commit()

    with pytest.raises(exc.AnalysisTagMismatch):
        paths.check_analysis_tag("tag_a", archive=True)
    paths.check_analysis_tag(None, archive=True)


# --- custom ``identifier=`` string (pre-existing, 2b) ----------------------------------


@pytest.mark.parametrize("tag", [None, "tag_a"])
def test__custom_identifier__fit_completes_save_all(tag, monkeypatch):
    """
    ``save_identifier`` expected an ``Identifier``; a custom ``identifier=`` string
    failed in ``save_all``. It has no description, so no ``.identifier`` is written;
    the literal string is recorded in ``.custom_identifier`` instead.
    """
    monkeypatch.setenv("PYAUTO_TEST_MODE", "3")
    search = af.DynestyStatic(name="custom_identifier_fit")
    search.paths = af.DirectoryPaths(
        name="custom_identifier_fit", identifier=f"custom_{tag}"
    )
    search.fit(model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis(tag=tag))

    assert search.paths.is_complete
    assert not (Path(search.paths.output_path) / ".identifier").exists()
    import zipfile

    with zipfile.ZipFile(search.paths._zip_path) as f:
        assert ".identifier" not in f.namelist()
        assert f.read(".custom_identifier").decode() == f"custom_{tag}"


def test__custom_identifiers__same_search_and_model__scrape_to_two_rows(
    session, monkeypatch
):
    """
    Two custom ``identifier=`` strings with the same search, model and tags: each
    output keeps its literal identifier (``.custom_identifier``), so the aggregator
    and the scraper give two outputs and two rows, not one shared fallback hash.
    """
    from autofit.aggregator.aggregator import Aggregator
    from autofit.database.aggregator.scrape import Scraper
    from autofit.database.model import Fit

    monkeypatch.setenv("PYAUTO_TEST_MODE", "3")
    outputs = []
    for identifier in ("custom_scrape_one", "custom_scrape_two"):
        search = af.DynestyStatic(name="custom_scrape")
        search.paths = af.DirectoryPaths(
            name="custom_scrape", path_prefix="custom_scrape", identifier=identifier
        )
        search.fit(model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis())
        outputs.append(Path(search.paths.output_path))

    root = outputs[0].parent
    ids = sorted(output.id for output in Aggregator.from_directory(root))
    assert ids == ["custom_scrape_one", "custom_scrape_two"]

    Scraper(root, session).scrape()
    session.flush()
    assert sorted(row.id for row in session.query(Fit).all()) == ids


def test__database__pending_untagged_row_holding_a_fit__refused_for_tagged_analysis(
    session,
):
    """
    A completed untagged ``Fit`` staged in the session (``session.new``) under the
    incoming tagged identifier, not yet flushed, is seen by the check: the query
    suppresses autoflush, so pending rows are inspected first.
    """
    from autofit.database.model import Fit

    paths = af.DatabasePaths(session, name="pending_untagged_db")
    paths.model = af.Model(af.ex.Gaussian)
    paths.search = af.DynestyStatic()
    paths.analysis_tag = "tag_a"

    pending = Fit(id=paths.identifier, is_complete=True)
    session.add(pending)
    assert pending in session.new

    with pytest.raises(exc.AnalysisTagMismatch):
        paths.check_analysis_tag(archive=True)

    assert pending in session.new


# --- custom identifier markers (re-review) ---------------------------------------------


def _mode_paths(identifier=None):
    paths = af.DirectoryPaths(
        name="identifier_mode", is_identifier_in_paths=False, identifier=identifier
    )
    paths.model = af.Model(af.ex.Gaussian)
    paths.search = af.DynestyStatic()
    return paths


def test__identifier_mode_switch__removes_the_other_marker():
    """
    Runs in one identifier-free output that switch between a custom ``identifier=``
    and automatic identification keep only the current mode's marker, so a stale
    ``.custom_identifier`` cannot outrank the new ``.identifier`` (and the reverse).
    """
    from autofit.aggregator.search_output import SearchOutput

    custom = _mode_paths(identifier="mode_custom")
    custom.save_identifier()
    output = Path(custom.output_path)
    assert (output / ".custom_identifier").read_text() == "mode_custom"

    automatic = _mode_paths()
    assert Path(automatic.output_path) == output
    automatic.save_identifier()
    assert not (output / ".custom_identifier").exists()
    assert SearchOutput(output).persisted_identifier == automatic.identifier

    _mode_paths(identifier="mode_custom").save_identifier()
    assert not (output / ".identifier").exists()
    assert SearchOutput(output).persisted_identifier == "mode_custom"


def test__create_child__custom_identifier__writes_marker():
    """
    ``create_child(identifier=...)`` passes the identifier through the constructor,
    so ``save_identifier`` records it in ``.custom_identifier``.
    """
    parent = _paths()
    child = parent.create_child(name="custom_child", identifier="child_custom")
    child.model = parent.model
    child.save_identifier()

    assert child.identifier == "child_custom"
    assert (
        Path(child.output_path) / ".custom_identifier"
    ).read_text() == "child_custom"


def test__custom_identifier__literal_not_stripped(tmp_path):
    """
    A custom identifier is read back exactly as given: ``" run"`` is not ``"run"``.
    """
    from autofit.aggregator.search_output import SearchOutput
    from autofit.results import classify

    output = tmp_path / "results" / "literal"
    (output / "files").mkdir(parents=True)
    (output / ".custom_identifier").write_text(" run ")

    assert SearchOutput(output).persisted_identifier == " run "
    assert classify(output, root=tmp_path / "results").identifier == " run "


def test__results_fingerprint__sees_identifier_marker_edits(tmp_path):
    """
    Rewriting ``.identifier`` or ``.custom_identifier`` in place touches neither
    ``files/`` nor the zip, so both files are fingerprinted for the results index.
    """
    from autofit.results.classify import stat_fingerprint

    output = tmp_path / "fingerprint"
    (output / "files").mkdir(parents=True)
    for name in (".identifier", ".custom_identifier"):
        (output / name).write_text("a")
        before = stat_fingerprint(output)
        (output / name).write_text("ab")
        assert stat_fingerprint(output) != before


def _custom_output(identifier, monkeypatch, name="custom_collide"):
    monkeypatch.setenv("PYAUTO_TEST_MODE", "3")
    search = af.DynestyStatic(name=name)
    search.paths = af.DirectoryPaths(
        name=name, path_prefix="custom_collide", identifier=identifier
    )
    search.fit(model=af.Model(af.m.MockClassx2), analysis=TaggedAnalysis())
    return Path(search.paths.output_path).parent


@pytest.mark.parametrize(
    "rows",
    [
        lambda Fit: [Fit(id="collide_run", name="other_fit")],
        # Child ``0`` of the fit ``collide``, the row a custom ``collide_run`` meets
        # when the generated id is ``collide_0``: here named for the custom id.
        lambda Fit: [Fit(id="collide", children=[Fit(id="collide_run")])],
    ],
    ids=["other_named_row", "generated_child_row"],
)
def test__scrape__custom_identifier_colliding_with_other_row__raises(
    session, monkeypatch, rows
):
    """
    A custom identifier already naming a different database fit (another search, or
    a generated child row) is refused rather than merged into that row.
    """
    from autofit.database.aggregator.scrape import Scraper
    from autofit.database.model import Fit

    root = _custom_output("collide_run", monkeypatch)
    for row in rows(Fit):
        session.add(row)
    session.flush()

    with pytest.raises(exc.AggregatorException, match="collide_run"):
        Scraper(root, session).scrape()


def test__scrape__custom_identifier__rescrape_reuses_own_row(session, monkeypatch):
    from autofit.database.aggregator.scrape import Scraper
    from autofit.database.model import Fit

    root = _custom_output("rescrape_run", monkeypatch)
    Scraper(root, session).scrape()
    session.flush()
    Scraper(root, session).scrape()
    session.flush()

    assert [row.id for row in session.query(Fit).all()] == ["rescrape_run"]


# --- a tag for some models only ----------------------------------------------------------


class ModelTaggedAnalysis(TaggedAnalysis):
    """
    Tags fits of ``MockClassx2``, whose likelihood was corrected.
    """

    def identifier_tag_for_model(self, model):
        return "corrected" if model.cls is af.m.MockClassx2 else None


CORRECTED, OTHER = af.m.MockClassx2, af.ex.Gaussian


def _identifier_of(model, analysis):
    search = af.m.MockSearch(name="tag_for_model")
    search.paths = af.DirectoryPaths(name="tag_for_model")
    search.fit(model=model, analysis=analysis)
    return search.paths.identifier


def test__tag_for_model__only_this_model_has_another_identifier():
    for cls, is_same in ((CORRECTED, False), (OTHER, True)):
        model = af.Model(cls)
        identifier = _identifier_of(model, TaggedAnalysis())
        assert (
            _identifier_of(model, ModelTaggedAnalysis()) == identifier
        ) == is_same
        assert (
            _identifier_of(model, ModelTaggedAnalysis().with_model(model))
            == identifier
        ) == is_same


def test__tag_for_model__is_added_to_the_other_tag():
    model = af.Model(CORRECTED)

    assert identifier_tag_of(ModelTaggedAnalysis("north")) == "north"
    assert identifier_tag_of(ModelTaggedAnalysis("north"), model) == "north,corrected"
    assert identifier_tag_of(ModelTaggedAnalysis(), model) == "corrected"
    assert identifier_tag_of(ModelTaggedAnalysis("north"), af.Model(OTHER)) == "north"
    assert identifier_tag_of(object(), model) is None


@pytest.mark.parametrize(
    "classes, tag",
    [
        ((CORRECTED, OTHER), "corrected"),
        ((CORRECTED, CORRECTED), "corrected"),
        ((OTHER, OTHER), None),
    ],
)
def test__tag_for_model__factor_graph_has_that_of_any_factor(classes, tag):
    graph = af.FactorGraphModel(
        *[af.AnalysisFactor(af.Model(cls), ModelTaggedAnalysis()) for cls in classes]
    )
    model = graph.global_prior_model

    assert identifier_tag_of(graph, model) == tag
    assert identifier_tag_of(graph.with_model(model), model) == tag


def test__tag_for_model__expectation_propagation():
    from autofit.graphical.expectation_propagation.identity import analysis_tag_from

    def tag_of(*classes):
        return analysis_tag_from(
            [af.AnalysisFactor(af.Model(cls), ModelTaggedAnalysis()) for cls in classes]
        )

    assert tag_of(CORRECTED, CORRECTED) == "corrected"
    assert tag_of(OTHER, OTHER) is None
    assert json.loads(tag_of(CORRECTED, OTHER)) == ["corrected", None]


def test__tag_for_model__grid_search_and_its_cells():
    class GridAnalysis(TaggedAnalysis):
        def identifier_tag_for_model(self, model):
            return "corrected"

    grid_search, model = _grid(af.DirectoryPaths(name="tag_for_model_grid"))
    grid_search.fit(
        model=model,
        analysis=GridAnalysis(),
        grid_priors=[model.component.one_tuple.one_tuple_0],
    )

    root = Path(grid_search.paths.output_path)
    record = json.loads((root / "files" / "analysis_tag.json").read_text())
    assert record == {"analysis_tag": "corrected"}

    # The output of a finished cell is only its zip.
    cells = list(root.rglob("*.zip"))
    assert len(cells) == 2
    for cell in cells:
        with zipfile.ZipFile(cell) as archive:
            assert json.loads(archive.read("files/analysis_tag.json")) == record
