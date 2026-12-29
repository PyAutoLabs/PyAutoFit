"""
A `FactorGraphModel` inside another one cannot be fitted, which is said before the fit starts.
"""

import numpy as np
import pytest

import autofit as af
from autofit import database as db
from autofit import exc


def _factor(centre):
    return af.AnalysisFactor(
        prior_model=af.Model(
            af.ex.Gaussian,
            centre=af.UniformPrior(0.0, 20.0),
            normalization=af.UniformPrior(0.1, 10.0),
            sigma=2.0,
        ),
        analysis=af.ex.Analysis(
            data=af.ex.Gaussian(centre=centre, normalization=5.0, sigma=2.0)(
                np.arange(20)
            ),
            noise_map=np.ones(20),
            use_jax=False,
        ),
    )


@pytest.fixture(name="factors")
def make_factors():
    return [_factor(centre) for centre in (5.0, 10.0, 15.0)]


@pytest.fixture(name="nested")
def make_nested(factors):
    inner = af.FactorGraphModel(*factors[:2], name="inner", use_jax=False)
    return af.FactorGraphModel(inner, factors[2], name="outer", use_jax=False)


def _search(session=None):
    return af.DynestyStatic(
        name="nested", nlive=20, maxcall=100, number_of_cores=1, session=session
    )


@pytest.mark.parametrize("uses_database", [False, True])
def test_a_fit_is_refused_before_it_starts(
    nested, session, output_directory, uses_database
):
    with pytest.raises(
        exc.SearchException, match=r"outer cannot be fitted.*\(inner\).*directly"
    ):
        _search(session if uses_database else None).fit(
            model=nested.global_prior_model, analysis=nested
        )

    assert not list(output_directory.rglob("model.*"))
    assert session.query(db.Fit).count() == 0


def test_a_graph_added_later_is_refused(factors):
    graph = af.FactorGraphModel(factors[0], use_jax=False)
    graph.add(af.FactorGraphModel(factors[1], use_jax=False))

    with pytest.raises(exc.SearchException, match="cannot be fitted"):
        _search().fit(model=graph.global_prior_model, analysis=graph)


def test_a_nested_graph_which_is_the_analysis_of_a_factor_is_refused(nested, factors):
    graph = af.FactorGraphModel(
        af.AnalysisFactor(prior_model=nested.global_prior_model, analysis=nested),
        factors[0],
        use_jax=False,
    )

    with pytest.raises(exc.SearchException, match="outer cannot be fitted"):
        _search().fit(model=graph.global_prior_model, analysis=graph)


def test_a_flat_graph_which_is_the_analysis_of_a_factor_is_fitted(factors):
    flat = af.FactorGraphModel(*factors[:2], use_jax=False)
    graph = af.FactorGraphModel(
        af.AnalysisFactor(prior_model=flat.global_prior_model, analysis=flat),
        factors[2],
        use_jax=False,
    )

    result = _search().fit(model=graph.global_prior_model, analysis=graph)

    assert len(result) == 2


def test_expectation_propagation_is_refused(nested):
    with pytest.raises(exc.SearchException, match="cannot be fitted"):
        nested.optimise(af.LaplaceOptimiser())


def test_the_likelihood_is_that_of_a_flat_graph(nested, factors):
    flat = af.FactorGraphModel(*factors, use_jax=False)
    vector = [4.0, 5.0, 9.0, 5.0, 14.0, 5.0]

    assert nested.log_likelihood_function(
        nested.global_prior_model.instance_from_vector(vector)
    ) == pytest.approx(
        flat.log_likelihood_function(
            flat.global_prior_model.instance_from_vector(vector)
        )
    )
