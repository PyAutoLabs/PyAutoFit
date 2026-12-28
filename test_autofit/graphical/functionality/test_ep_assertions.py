"""
The search of an EP factor is given a new model, whose priors are the cavity. It
has to keep the assertions of the factor's own model.
"""
import pytest

import autofit as af
from autofit import exc
from autofit import graphical as graph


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
