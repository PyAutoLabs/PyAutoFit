"""
An EP run names its output folder after the whole fit (PyAutoFit#1870).

EP reloads a factor search that already finished in its folder. The folder once depended on
one search's settings at most, so a run with another prior, graph or data set returned the
first run's posterior without a warning.

Each test runs EP twice in one output folder. A run that differs must match the same run in
an empty folder exactly, which the fixed seed allows.
"""

import re
import shutil
import sys
from pathlib import Path

import pytest

from autonerves import conf

import autofit as af
import autofit.graphical as g
from autofit.graphical.expectation_propagation.identity import (
    analysis_tag_from,
    ep_identity_from,
)
from autofit.mapper.identifier import Identifier

DATA = ((1.6, 0.2), (1.2, 0.4))


@pytest.fixture(autouse=True)
def save_samples(set_config_path):
    """
    A reloaded factor search projects its saved samples, which the test config turns off.
    """
    section = conf.instance["general"]["output"]
    original = section["samples_to_csv"]
    section["samples_to_csv"] = True
    yield
    section["samples_to_csv"] = original


class SharedGaussian(af.Analysis):
    def __init__(self, mean, sigma, tag=None):
        super().__init__()
        self.mean = mean
        self.sigma = sigma
        self.tag = tag
        self.calls = 0

    def identifier_tag(self):
        return self.tag

    def log_likelihood_function(self, instance):
        self.calls += 1
        return (
            -0.5 * ((instance.centre - self.mean) / self.sigma) ** 2
            - 0.5 * (instance.sigma - 5.0) ** 2
        )


def search_from(nlive=30):
    return af.DynestyStatic(nlive=nlive, maxcall=400, seed=1, number_of_cores=1)


def graph_from(
    prior=lambda: af.UniformPrior(0.0, 2.5),
    shared=True,
    first_search=None,
    shift=0.0,
    tags=(None, None),
):
    """
    Two factors. Their names are fixed: automatic names count up within a process, so a
    second run here would otherwise never find the first run's folders.
    """
    centre = prior()
    factors = []
    for i, (mean, sigma) in enumerate(DATA):
        model = af.Model(
            af.ex.Gaussian,
            centre=centre if shared or i == 0 else prior(),
            normalization=1.0,
            sigma=af.UniformPrior(0.0, 10.0),
        )
        factors.append(
            g.AnalysisFactor(
                model,
                analysis=SharedGaussian(mean + shift, sigma, tag=tags[i]),
                optimiser=first_search if i == 0 else None,
                name=f"factor_{i}",
            )
        )
    return g.FactorGraphModel(*factors)


def run(name="ep", nlive=30, updater=None, max_steps=2, **kwargs):
    """
    The moments of every parameter, and how many likelihoods were evaluated.
    """
    graph = graph_from(**kwargs)
    result = graph.optimise(
        search_from(nlive),
        paths=af.DirectoryPaths(name=name) if name else None,
        updater=updater,
        max_steps=max_steps,
        ep_history=af.EPHistory(kl_tol=None, evidence_tol=None),
    )
    mean_field = result.updated_ep_mean_field.mean_field
    moments = [
        float(value)
        for prior in sorted(mean_field, key=lambda prior: prior.id)
        for value in (
            prior.with_message(mean_field[prior]).value_for(0.5),
            prior.with_message(mean_field[prior]).value_for(0.9),
        )
    ]
    return moments, sum(f.analysis.calls for f in graph.model_factors)


CHANGES = {
    "prior": dict(prior=lambda: af.GaussianPrior(1.0, 0.5)),
    "sharing": dict(shared=False),
    "default search": dict(nlive=40),
    "search of one factor": dict(first_search=search_from(40)),
    "updater": dict(updater=g.SimplerUpdater(delta=0.5)),
}


@pytest.mark.parametrize(
    "change, name",
    [(change, "ep") for change in CHANGES] + [("prior", None)],
)
def test_changed_run_is_not_reloaded(change, name, tmp_path):
    kwargs = dict(CHANGES[change])
    conf.instance.output_path = str(tmp_path / "empty")
    if change == "search of one factor":
        # A search counts its steps, so each run needs its own.
        fresh, _ = run(name, first_search=search_from(40))
        kwargs["first_search"] = search_from(40)
    else:
        fresh, _ = run(name, **kwargs)

    conf.instance.output_path = str(tmp_path / "shared")
    first, _ = run(name)
    second, calls = run(name, **kwargs)

    assert calls > 100
    assert second == pytest.approx(fresh, rel=1e-8)
    assert second != pytest.approx(first, rel=1e-4)


@pytest.mark.parametrize("name", ["ep", None], ids=["paths", "no paths"])
def test_unchanged_run_is_reloaded(name):
    first, _ = run(name)
    second, calls = run(name)

    assert calls == 0
    assert second == pytest.approx(first, rel=1e-6)


def test_more_sweeps_continue_the_run():
    _, two_sweeps = run(max_steps=2)
    _, extra = run(max_steps=3)

    assert 0 < extra < two_sweeps


@pytest.fixture(name="check_likelihood")
def make_check_likelihood():
    section = conf.instance["general"]["test"]
    original = section["check_likelihood_function"]
    section["check_likelihood_function"] = True
    yield
    section["check_likelihood_function"] = original


@pytest.mark.parametrize("changed", [0, 1])
def test_changed_data_is_refused(check_likelihood, monkeypatch, changed):
    """
    Deleting the folder which the error names gives the result of a run in an empty folder.
    Deleting that of the factor alone would load its later steps, which are not checked.
    """
    run()

    data = list(DATA)
    data[changed] = (0.8, 0.3)
    monkeypatch.setattr(sys.modules[__name__], "DATA", tuple(data))

    with pytest.raises(af.exc.SearchException, match="Use another output name") as error:
        run()

    folder = Path(re.search(r"or delete (.*) to fit again", str(error.value)).group(1))
    assert (folder / "factor_0").is_dir() and (folder / "factor_1").is_dir()
    shutil.rmtree(folder)

    again, _ = run()
    expected, _ = run(name="empty")
    assert again == expected


def test_unchanged_data_costs_one_likelihood_per_factor(check_likelihood):
    first, _ = run()
    second, calls = run()

    assert calls == len(DATA)
    assert second == pytest.approx(first, rel=1e-6)


def test_tag_has_its_own_folder():
    run()
    _, calls = run(tags=("north", "north"))

    assert calls > 100


# --- the identity itself ---------------------------------------------------------------------


def identity(graph, optimiser=None, updater=None):
    factors = graph.graph.factors
    optimiser = optimiser or af.LaplaceOptimiser()
    return ep_identity_from(
        factors,
        {factor: optimiser for factor in factors},
        updater or g.SimplerUpdater(),
    )


def hierarchical_graph_from(sigma=1.0):
    hierarchical = g.HierarchicalFactor(
        af.GaussianPrior,
        mean=af.GaussianPrior(0.0, sigma),
        sigma=af.TruncatedGaussianPrior(1.0, 0.5, 0.0, 10.0),
        name="parent",
    )
    factors = []
    for i, (mean, width) in enumerate(DATA):
        model = af.Model(
            af.ex.Gaussian,
            centre=af.GaussianPrior(0.0, 5.0),
            normalization=1.0,
            sigma=af.UniformPrior(0.0, 10.0),
        )
        hierarchical.add_drawn_variable(model.centre)
        factors.append(
            g.AnalysisFactor(model, SharedGaussian(mean, width), name=f"factor_{i}")
        )
    return g.FactorGraphModel(*factors, hierarchical)


def test_identity_is_repeatable():
    assert identity(graph_from()) == identity(graph_from())
    assert identity(hierarchical_graph_from()) == identity(hierarchical_graph_from())


def test_identity_of_hierarchical_factor():
    assert identity(hierarchical_graph_from()) != identity(hierarchical_graph_from(2.0))


def test_identity_of_prior_factors():
    without_priors = g.FactorGraphModel(
        *graph_from().model_factors, include_prior_factors=False
    )

    assert identity(graph_from()) != identity(without_priors)


def test_identity_of_laplace_settings():
    assert identity(graph_from(), af.LaplaceOptimiser(projection="mode")) != identity(
        graph_from(), af.LaplaceOptimiser(projection="moments")
    )


def test_identity_of_factor_updater():
    def with_delta(delta):
        graph = graph_from()
        factors = graph.graph.factors
        return ep_identity_from(
            factors,
            {factor: af.LaplaceOptimiser() for factor in factors},
            g.FactorUpdater({factors[0]: delta}),
        )

    assert with_delta(0.5) == with_delta(0.5)
    assert with_delta(0.5) != with_delta(0.6)


def test_identity_is_hashable_into_paths():
    assert str(Identifier(identity(graph_from()))) != str(
        Identifier(identity(graph_from(shared=False)))
    )


def test_analysis_tag():
    def tag(*tags):
        return analysis_tag_from(graph_from(tags=tags).graph.factors)

    assert tag(None, None) is None
    assert tag("north", "north") == "north"
    assert len({tag("north", "south"), tag("south", "north"), tag("north", None)}) == 3
