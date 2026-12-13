"""
``Analysis.identifier_tag``: an opt-in, opaque tag an analysis adds to the fit
identifier, recorded in ``files/analysis_tag.json`` and checked when a fit resumes or
reloads an output, so fits with different tags never share an output silently.
"""
import json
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
    paths.search = af.DynestyStatic()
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
