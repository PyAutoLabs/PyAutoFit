"""
EP does not write factor searches to a database. Those whose models have the same
identifier, as the two here, would share one row and load the result of each other.
"""

import pytest

import autofit as af
from autofit import database as db

from .test_ep_output_identity import graph_from, search_from

HISTORY = dict(kl_tol=None, evidence_tol=None)


def test_factor_searches_are_refused(session):
    with pytest.raises(af.exc.SearchException, match="DynestyStatic.*DirectoryPaths"):
        graph_from().optimise(
            search_from(), paths=af.DatabasePaths(session, name="ep"), max_steps=1
        )

    assert session.query(db.Fit).count() == 0


def test_the_search_of_one_factor_is_refused(session):
    with pytest.raises(af.exc.SearchException, match="DynestyStatic"):
        graph_from(first_search=search_from()).optimise(
            af.LaplaceOptimiser(),
            paths=af.DatabasePaths(session, name="ep"),
            max_steps=1,
        )


def test_an_optimiser_which_writes_no_fit_is_accepted(session):
    result = graph_from().optimise(
        af.LaplaceOptimiser(),
        paths=af.DatabasePaths(session, name="ep"),
        max_steps=1,
        ep_history=af.EPHistory(**HISTORY),
    )
    assert result.updated_ep_mean_field is not None


def test_the_advice_of_the_error_works(session, output_directory):
    paths = af.DirectoryPaths(name="ep")
    graph_from().optimise(
        search_from(), paths=paths, max_steps=1, ep_history=af.EPHistory(**HISTORY)
    )

    aggregator = db.Aggregator(session)
    aggregator.add_directory(str(paths.output_path))

    assert len(aggregator) == 2
    assert all(fit.is_complete for fit in aggregator)
