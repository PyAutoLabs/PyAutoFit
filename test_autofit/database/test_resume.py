"""
A stopped fit with a database resumes from the checkpoint of its backend, which is in the output
folder, as a fit without a database does.
"""

import importlib.util
import shutil

import numpy as np
import pytest

import autofit as af
from autofit import database as db
from autofit.database.sqlalchemy_ import sa
from autofit.non_linear import checkpoint

DYNESTY_STATIC = (af.DynestyStatic, dict(nlive=30, iterations_per_full_update=500))
DYNESTY_DYNAMIC = (
    af.DynestyDynamic,
    dict(nlive_init=30, n_effective=200, iterations_per_full_update=500),
)
NAUTILUS = (
    af.Nautilus,
    dict(n_live=50, n_eff=50, n_networks=0, iterations_per_full_update=500),
)
EMCEE = (af.Emcee, dict(nwalkers=10, nsteps=60, iterations_per_full_update=20))

# With how many likelihood calls each is stopped, late in the fit.
SEARCHES = [
    pytest.param(*DYNESTY_STATIC, 2500, id="DynestyStatic"),
    pytest.param(*DYNESTY_DYNAMIC, 5000, id="DynestyDynamic"),
    pytest.param(
        *NAUTILUS,
        1700,
        id="Nautilus",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("nautilus") is None, reason="requires nautilus"
        ),
    ),
    pytest.param(*EMCEE, 500, id="Emcee"),
]


class Analysis(af.ex.Analysis):
    # Of the class, because Dynesty continues with a copy from its checkpoint.
    calls = 0
    stops_after = None

    def __init__(self, centre=25.0):
        x = np.arange(50.0)
        super().__init__(
            data=10.0 * np.exp(-0.5 * ((x - centre) / 5.0) ** 2),
            noise_map=np.ones(50),
            use_jax=False,
        )

    def log_likelihood_function(self, instance, xp=np):
        Analysis.calls += 1
        if Analysis.calls == Analysis.stops_after:
            raise KeyboardInterrupt
        return super().log_likelihood_function(instance)


@pytest.fixture(name="fit")
def make_fit(monkeypatch):
    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
    monkeypatch.setitem(
        af.conf.instance["general"]["test"], "check_likelihood_function", True
    )
    # A damaged file is looked at twice, this long apart.
    monkeypatch.setattr(checkpoint, "PROBE_INTERVAL", 0.0)

    # Drawing takes most of the time. Dynesty's checkpoint holds the method by its name.
    def plot_results(self, samples):
        pass

    for cls in (af.DynestyStatic, af.DynestyDynamic, af.Nautilus, af.Emcee):
        monkeypatch.setattr(cls, "plot_results", plot_results)

    def fit(
        search_cls, settings, session, name="resume", stops_after=None, centre=25.0
    ):
        search = search_cls(
            name=name, session=session, number_of_cores=1, seed=1, **settings
        )
        # So that what a finished fit leaves behind can be seen.
        search.paths.remove_files = False
        model = af.Model(
            af.ex.Gaussian,
            centre=af.UniformPrior(0.0, 50.0),
            normalization=af.UniformPrior(0.0, 50.0),
            sigma=af.UniformPrior(1.0, 20.0),
        )
        monkeypatch.setattr(Analysis, "calls", 0)
        monkeypatch.setattr(Analysis, "stops_after", stops_after)
        try:
            result = search.fit(model=model, analysis=Analysis(centre=centre))
        except KeyboardInterrupt:
            result = None
        return search, result, Analysis.calls

    return fit


@pytest.fixture(name="uninterrupted_fits", scope="module")
def make_uninterrupted_fits():
    return {}


@pytest.fixture(name="uninterrupted")
def make_uninterrupted(fit, uninterrupted_fits):
    """
    The log likelihood and the number of likelihood calls of a fit which is not stopped, to
    compare the others with. It is seeded, so it is run once for each search.
    """

    def uninterrupted(search_cls, settings):
        if search_cls not in uninterrupted_fits:
            _, result, calls = fit(search_cls, settings, session=None, name="new")
            uninterrupted_fits[search_cls] = result.log_likelihood, calls
        return uninterrupted_fits[search_cls]

    return uninterrupted


def _checkpoint_of(search):
    return search.paths.search_internal_path / search.resume_state.filename


def _moved_aside(search):
    path = _checkpoint_of(search)
    return list(path.parent.parent.glob(f"search_internal.failed_*/{path.name}"))


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
def test_a_stopped_fit_resumes(
    session, fit, uninterrupted, search_cls, settings, stops_after
):
    _, calls = uninterrupted(search_cls, settings)

    stopped, result, _ = fit(search_cls, settings, session, stops_after=stops_after)
    assert result is None
    assert _checkpoint_of(stopped).exists()

    _, result, resumed_calls = fit(search_cls, settings, session)

    assert np.isfinite(result.log_likelihood)
    assert resumed_calls < 0.6 * calls
    assert not _moved_aside(stopped)


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
@pytest.mark.parametrize("is_stopped", [True, False])
def test_a_checkpoint_of_other_data_is_refused(
    session, fit, search_cls, settings, stops_after, is_stopped
):
    """
    The database has no result of the first fit: it was killed, or this database is new.

    The checkpoint is not changed, so the fit can be resumed with its own data.
    """
    other = sa.create_engine("sqlite://")
    db.Base.metadata.create_all(other)

    first, _, _ = fit(
        search_cls, settings, session, stops_after=stops_after if is_stopped else None
    )
    content = _checkpoint_of(first).read_bytes()
    session.rollback()

    with sa.orm.Session(bind=session.get_bind() if is_stopped else other) as second:
        with pytest.raises(af.exc.SearchException) as error:
            fit(search_cls, settings, second, centre=30.0)
        second.rollback()

        path = _checkpoint_of(first)
        assert str(path.parent) in str(error.value)
        assert path.read_bytes() == content
        assert not _moved_aside(first)

        _, resumed, calls = fit(search_cls, settings, second)
        assert np.isfinite(resumed.log_likelihood)
        assert calls < stops_after


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
@pytest.mark.parametrize("has_database", [True, False])
def test_a_fit_without_a_database_refuses_a_checkpoint_of_other_data(
    session, fit, uninterrupted, search_cls, settings, stops_after, has_database
):
    """
    The folder has no result of the first fit which could be compared: that fit had a database,
    or was killed before its first result.
    """
    expected, _ = uninterrupted(search_cls, settings)

    first, _, _ = fit(
        search_cls,
        settings,
        session if has_database else None,
        stops_after=stops_after,
    )
    summary = first.paths.output_path / "files" / "samples_summary.json"
    assert summary.exists() != has_database
    summary.unlink(missing_ok=True)
    path = _checkpoint_of(first)
    content = path.read_bytes()

    with pytest.raises(af.exc.SearchException, match="cannot be resumed"):
        fit(search_cls, settings, session=None, centre=30.0)

    assert path.read_bytes() == content
    assert not _moved_aside(first)

    _, result, calls = fit(search_cls, settings, session=None)
    assert calls < stops_after
    assert result.log_likelihood == pytest.approx(expected, abs=0.5)


@pytest.mark.skipif(
    importlib.util.find_spec("nautilus") is None, reason="requires nautilus"
)
def test_nautilus_ignores_a_checkpoint_it_does_not_resume_from(session, fit):
    search_cls, settings = NAUTILUS
    fit(search_cls, settings, session, stops_after=1700)
    session.rollback()

    _, result, _ = fit(
        search_cls, {**settings, "checkpoint": False}, session, centre=30.0
    )

    expected = Analysis(centre=30.0).log_likelihood_function(result.instance)
    assert result.log_likelihood == pytest.approx(expected)


def test_other_data_are_fitted_from_scratch_without_the_checkpoint(session, fit):
    search_cls, settings = DYNESTY_STATIC
    first, _, _ = fit(search_cls, settings, session, stops_after=2500)
    session.rollback()
    shutil.rmtree(_checkpoint_of(first).parent)

    _, result, _ = fit(search_cls, settings, session, centre=30.0)

    expected = Analysis(centre=30.0).log_likelihood_function(result.instance)
    assert result.log_likelihood == pytest.approx(expected)


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
def test_the_best_point_of_a_checkpoint(
    session, fit, search_cls, settings, stops_after
):
    """
    Its parameters are physical, and its figure of merit is the one the search was given.
    """
    stopped, _, _ = fit(search_cls, settings, session, stops_after=stops_after)
    model = stopped.paths.model

    parameters, figure_of_merit = stopped.best_of_resume_state(model=model)

    Analysis.stops_after = None
    expected = Analysis().log_likelihood_function(
        model.instance_from_vector(vector=list(parameters))
    )
    if search_cls is af.Emcee:
        expected += sum(model.log_prior_list_from_vector(vector=list(parameters)))
    assert figure_of_merit == pytest.approx(expected)


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
def test_a_damaged_checkpoint_is_moved_aside(
    session, fit, search_cls, settings, stops_after
):
    stopped, _, _ = fit(search_cls, settings, session, stops_after=stops_after)

    path = _checkpoint_of(stopped)
    damaged = path.read_bytes()[: path.stat().st_size // 2]
    path.write_bytes(damaged)

    _, result, _ = fit(search_cls, settings, session)

    assert np.isfinite(result.log_likelihood)
    (moved,) = _moved_aside(stopped)
    assert moved.read_bytes() == damaged
