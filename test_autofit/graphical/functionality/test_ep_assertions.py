"""
The search of an EP factor is given a new model, whose priors are the cavity. It
has to keep the assertions of the factor's own model.
"""
import pytest

import autofit as af
from autofit import exc
from autofit import graphical as graph
from autofit.graphical.expectation_propagation.identity import ep_identity_from
from autofit.graphical.expectation_propagation.optimiser import factor_step
from autofit.graphical.expectation_propagation.search_factor_optimiser import (
    check_assertions_can_be_met,
)
from autofit.graphical.utils import StatusFlag
from autofit.messages.normal import NormalMessage


class Stop(Exception):
    pass


class CapturingSearch(af.DynestyStatic):
    def fit(self, model, analysis, **kwargs):
        self.model = model
        raise Stop()


class Analysis(af.Analysis):
    def log_likelihood_function(self, instance):
        return 0.0


def make_component():
    model = af.Model(
        af.ex.Gaussian,
        centre=af.GaussianPrior(mean=0.0, sigma=1.0),
        normalization=af.GaussianPrior(mean=0.0, sigma=1.0),
        sigma=1.0,
    )
    model.add_assertion(model.centre < model.normalization)
    return model


@pytest.mark.parametrize(
    "make_model", [make_component, lambda: af.Collection(gaussian=make_component())]
)
def test_factor_search_keeps_assertions(make_model):
    model = make_model()
    search = CapturingSearch()
    factor_graph = graph.FactorGraphModel(
        graph.AnalysisFactor(model, analysis=Analysis(), optimiser=search)
    )
    (factor,) = [
        factor
        for factor in factor_graph.graph.factors
        if isinstance(factor, graph.AnalysisFactor)
    ]
    factor_approx = factor_graph.mean_field_approximation().factor_approximation(factor)

    with pytest.raises(Stop):
        factor.optimiser.optimise(factor_approx)

    assert len(search.model.gathered_assertions()) == 1
    search.model.instance_from_vector([1.0, 2.0])
    with pytest.raises(exc.FitException):
        search.model.instance_from_vector([2.0, 1.0])

    # The factor's own model is unchanged
    assert len(model.gathered_assertions()) == 1


def make_contradicted_graph(optimiser):
    """One factor puts x above y, by far, and the other asserts that x < y."""
    x, y = (af.GaussianPrior(mean=0.0, sigma=1.0) for _ in range(2))
    first, second = af.Collection(x=x, y=y), af.Collection(x=x, y=y)
    second.add_assertion(second.x < second.y)
    factor_graph = graph.FactorGraphModel(
        graph.AnalysisFactor(first, analysis=Analysis(), name="first"),
        graph.AnalysisFactor(second, analysis=Analysis(), optimiser=optimiser, name="second"),
    )
    approx = factor_graph.mean_field_approximation()
    factors = {f.name: f for f in factor_graph.graph.factors}
    approx.update_factor_mean_field(
        factors["first"],
        graph.MeanField({x: NormalMessage(5.0, 0.1), y: NormalMessage(-5.0, 0.1)}),
    )
    return factors["second"], approx.factor_approximation(factors["second"])


def test_a_cavity_that_contradicts_the_assertions_is_a_failed_update():
    search = CapturingSearch()
    factor, factor_approx = make_contradicted_graph(search)

    # The search would draw its first points for ever, so it is not started
    dist, status = factor_step(factor_approx, factor.optimiser)

    assert not hasattr(search, "model")
    assert status.flag is StatusFlag.EXCEPTION
    assert "contradict" in status.messages[0]


def test_assertions_change_the_output_folder():
    # Results of versions that ignored them must not be reloaded
    def identity(model):
        factor = graph.AnalysisFactor(model, analysis=Analysis())
        return ep_identity_from([factor], {factor: af.DynestyStatic()}, af.SimplerUpdater())

    without = af.Model(af.ex.Gaussian)
    assert "assertions_enforced" in identity(make_component())
    assert "assertions_enforced" not in identity(without)


def test_assertions_that_few_points_meet_are_not_refused():
    # Seven ordered parameters: one point in 5040
    model = af.Collection([af.UniformPrior(0.0, 10.0) for _ in range(7)])
    for i in range(6):
        model.add_assertion(model[i] < model[i + 1])
    check_assertions_can_be_met(model)
