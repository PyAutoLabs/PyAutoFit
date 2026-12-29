"""
A `FactorGraphModel` forwards `prepare_for_model`, `modify_after_fit` and `dataset_identity` to its factors' analyses,
as `modify_before_fit` is. Without it the base `Analysis` versions ran, which do nothing.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from autonerves.conf import with_config

import autofit as af
from autofit import exc


class _Setup:
    def __init__(self, setup_id):
        self.setup_id = setup_id


class _Analysis(af.ex.Analysis):
    """Records the hooks called on it; `modify_after_fit` returns a new analysis."""

    def __init__(self, value=1.0, identity=None, setup_id=None, use_jax=False, returns_none=False):
        super().__init__(
            data=np.asarray(af.ex.Gaussian(centre=5.0, normalization=value, sigma=1.0)(np.arange(10))),
            noise_map=np.full(10, 0.1),
            use_jax=use_jax,
        )
        self.value = value
        self.identity = identity
        self.setup_id = setup_id
        self.returns_none = returns_none
        self.prepared = []
        self.after = []

    def prepare_for_model(self, model):
        self.prepared.append(model)
        if self.setup_id is not None:
            self.setup = _Setup(self.setup_id)

    def modify_after_fit(self, paths, model, result):
        self.after.append((paths, model, result))
        if self.returns_none:
            return None
        new = _Analysis(self.value)
        new.replaced = self
        return new

    def dataset_identity(self):
        return self.identity


def _factor(analysis):
    model = af.Model(
        af.ex.Gaussian,
        centre=af.UniformPrior(lower_limit=0.0, upper_limit=10.0),
        normalization=analysis.value,
        sigma=1.0,
    )
    return af.AnalysisFactor(prior_model=model, analysis=analysis)


def _hierarchical(*factors):
    parent = af.HierarchicalFactor(
        af.GaussianPrior,
        mean=af.GaussianPrior(mean=5.0, sigma=1.0),
        sigma=af.GaussianPrior(mean=5.0, sigma=0.1),
    )
    for factor in factors:
        parent.add_drawn_variable(factor.prior_model.centre)
    return parent


def _fit(name, graph):
    return af.Drawer(name=name, total_draws=3).fit(
        model=graph.global_prior_model, analysis=graph
    )


# ===== prepare_for_model =====


def test__prepare_for_model__each_analysis_prepares_from_its_own_model():
    analyses = [_Analysis(1.0, setup_id="a"), _Analysis(2.0, setup_id="a")]
    factors = [_factor(analysis) for analysis in analyses]
    graph = af.FactorGraphModel(factors[0], _hierarchical(*factors), factors[1])
    model = graph.global_prior_model

    graph.print_vram_use(model=model, batch_size=1)

    assert [len(analysis.prepared) for analysis in analyses] == [1, 1]
    # Factors 1 and 2 are the hierarchical ones.
    assert analyses[0].prepared[0] is model[0]
    assert analyses[1].prepared[0] is model[3]
    assert analyses[1].prepared[0].normalization == 2.0


def test__prepare_for_model__refuses_a_graph_a_fit_would_refuse():
    graph = af.FactorGraphModel(
        _factor(_Analysis(setup_id="a")), _factor(_Analysis(setup_id="b"))
    )
    with pytest.raises(exc.SearchException, match="different compute setups"):
        graph.prepare_for_model(graph.global_prior_model)


def test__prepare_for_model__refuses_a_jax_graph_of_numpy_analyses():
    # Without JAX installed `use_jax=True` falls back to NumPy, so the graph matches its analyses.
    pytest.importorskip("jax")

    graph = af.FactorGraphModel(_factor(_Analysis()), _factor(_Analysis()), use_jax=True)
    with pytest.raises(exc.SearchException, match="is_jax"):
        graph.prepare_for_model(graph.global_prior_model)


# ===== modify_after_fit =====


@with_config("general", "output", "remove_files", value=False)
def test__modify_after_fit__own_paths_model_and_result__returned_analysis_kept(
    output_directory,
):
    analyses = [_Analysis(1.0), _Analysis(2.0, returns_none=True)]
    factors = [_factor(analysis) for analysis in analyses]
    graph = af.FactorGraphModel(_hierarchical(*factors), *factors)
    model = graph.global_prior_model

    result = _fit("after_fit", graph)

    for index, analysis in zip((2, 3), analyses):
        ((paths, child_model, child_result),) = analysis.after
        assert paths.output_path == (
            Path(result.paths.output_path) / f"analyses/analysis_{index}"
        )
        assert child_model.normalization == model[index].normalization
        assert child_result is result[index]

    # Both references of the factor are the returned analysis, ...
    assert factors[0].analysis.replaced is analyses[0]
    assert factors[0]._factor.analysis is factors[0].analysis
    # ... unless the hook returned nothing.
    assert factors[1].analysis is analyses[1]


# ===== dataset_identity =====


def _identity(*identities):
    factors = [_factor(_Analysis(identity=identity)) for identity in identities]
    return af.FactorGraphModel(*factors).dataset_identity()


def test__dataset_identity__merged():
    merged = _identity(
        {
            "object_id": "J1",
            "centre": (1.0, 2.0),
            "inputs": {"data": "g/data.fits"},
            "external_ids": {"euclid": 7, "tile": "A"},
        },
        None,
        {
            "object_id": "J1",
            "centre": np.array([1.0, 2.0]),
            "inputs": ["r/data.fits"],
            "external_ids": {"euclid": 7, "tile": "B"},
        },
        {"external_ids": {"alma": "x"}},
    )
    assert merged == {
        "object_id": "J1",
        "centre": (1.0, 2.0),
        "inputs": {"analysis_0.data": "g/data.fits", "analysis_2.data.fits": "r/data.fits"},
        "external_ids": {
            "euclid": 7,
            "analysis_0.tile": "A",
            "analysis_2.tile": "B",
            "alma": "x",
        },
    }


def test__dataset_identity__of_different_objects_names_none():
    merged = _identity(
        {"object_id": "J1", "centre": (1.0, 2.0)}, {"object_id": "J2", "centre": (3.0, 4.0)}
    )
    assert merged == {"inputs": {}, "external_ids": {}}


def test__dataset_identity__none_when_no_analysis_gives_one():
    assert _identity(None, None) is None


def test__dataset_identity__index_counts_hierarchical_factors():
    factor = _factor(_Analysis(identity={"inputs": {"data": "a.fits"}}))
    graph = af.FactorGraphModel(_hierarchical(factor), factor)
    assert graph.dataset_identity()["inputs"] == {"analysis_1.data": "a.fits"}


@with_config("general", "output", "remove_files", value=False)
def test__dataset_identity__written_by_a_fit(output_directory):
    paths = []
    for name in ("g", "r"):
        path = Path(output_directory) / "inputs" / name / "data.txt"
        path.parent.mkdir(parents=True)
        path.write_text(name)
        paths.append(path)

    graph = af.FactorGraphModel(
        *(
            _factor(_Analysis(value, identity={"object_id": "J1", "inputs": {"data": path}}))
            for value, path in zip((1.0, 2.0), paths)
        )
    )
    result = _fit("identity", graph)

    document = json.loads(
        (Path(result.paths.output_path) / "files/dataset_identity.json").read_text()
    )
    assert document["object_id"] == "J1"
    assert list(document["inputs"]) == ["analysis_0.data", "analysis_1.data"]
    hashes = [entry["sha256"] for entry in document["inputs"].values()]
    assert len(set(hashes)) == 2


# ===== save_results_combined =====


class _MarginalizeAnalysis(_Analysis):
    """
    `save_results_combined` as PyAutoCTI writes it: one number for the whole fit, marginalized over the samples of
    the analysis' own model.
    """

    calls = 0

    def save_results_combined(self, paths, result):
        type(self).calls += 1
        samples = result.samples
        centres = [
            sample.instance_for_model(model=samples.model).centre for sample in samples.sample_list
        ]
        with open(paths._files_path / "combined.json", "w") as f:
            json.dump({"value": self.value, "centres": centres}, f)


@with_config("general", "output", "remove_files", value=False)
def test__save_results_combined__called_once_on_the_lead_with_its_own_result(
    output_directory,
):
    _MarginalizeAnalysis.calls = 0
    factors = [_factor(_MarginalizeAnalysis(1.0)), _factor(_MarginalizeAnalysis(2.0))]
    # The hierarchical factors come first, so the lead's result is not `result[0]`.
    graph = af.FactorGraphModel(_hierarchical(*factors), *factors)

    result = _fit("combined", graph)

    assert _MarginalizeAnalysis.calls == 1
    output_path = Path(result.paths.output_path)
    (path,) = output_path.rglob("combined.json")
    assert path == output_path / "files/combined.json"

    document = json.loads(path.read_text())
    assert document["value"] == 1.0
    assert document["centres"] == [
        sample.instance_for_model(model=result[2].samples.model).centre
        for sample in result[2].samples.sample_list
    ]


# ===== output location =====


@with_config("general", "output", "remove_files", value=False)
def test__identifier_and_folders_are_unchanged(output_directory):
    graph = af.FactorGraphModel(
        _factor(_Analysis(1.0, identity={"object_id": "J1"}, setup_id="a")),
        _factor(_Analysis(2.0, identity={"object_id": "J2"}, setup_id="a")),
    )
    result = _fit("x", graph)

    # The identifier of this fit before the hooks were forwarded.
    assert result.paths.identifier == "42b04555f2793323eb690a33ca6a18f4"
    assert sorted(
        path.name for path in (Path(result.paths.output_path) / "analyses").iterdir()
    ) == ["analysis_0", "analysis_1"]


def test_graph_inside_a_graph_cannot_be_fitted(output_directory):
    """The error says so before anything is fitted or written."""

    class Analysis(af.Analysis):
        def __init__(self):
            super().__init__(use_jax=False)

        def log_likelihood_function(self, instance):
            raise AssertionError("fitted")

    def factor():
        return af.AnalysisFactor(prior_model=af.Model(af.ex.Gaussian), analysis=Analysis())

    inner = af.FactorGraphModel(factor(), factor(), name="inner")
    outer = af.FactorGraphModel(factor(), name="outer")
    outer.add(inner)

    search = af.Drawer(name="graph_inside_a_graph", total_draws=5)
    with pytest.raises(af.exc.SearchException, match=r"another FactorGraphModel \(inner\)"):
        search.fit(model=outer.global_prior_model, analysis=outer)
    assert not list(search.paths.output_path.rglob("*.json"))

    with pytest.raises(af.exc.SearchException, match=r"another FactorGraphModel \(inner\)"):
        outer.optimise(af.LaplaceOptimiser())
