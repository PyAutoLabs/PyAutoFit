"""
A stopped NSS or MultiStart fit with a database resumes from its checkpoint, which is in the
output folder, as a fit without a database does. The other searches are in ``test_resume.py``.
"""

import shutil

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import autofit as af
from autofit import database as db
from autofit.database.sqlalchemy_ import sa
from autofit.non_linear import checkpoint
from autofit.non_linear.paths.null import NullPaths
from autofit.non_linear.search.nest.nss import search as nss

NSS = (
    af.NSS,
    dict(n_live=40, num_mcmc_steps=3, num_delete=10, checkpoint_interval=5),
)
MULTI_START = (
    af.MultiStartAdam,
    dict(n_starts=4, n_steps=60, iterations_per_full_update=10),
)

# After how many checkpoints each is stopped, late in the fit.
SEARCHES = [
    pytest.param(
        *NSS,
        8,
        id="NSS",
        marks=pytest.mark.skipif(not nss._HAS_NSS, reason="requires blackjax >= 1.6"),
    ),
    pytest.param(*MULTI_START, 4, id="MultiStartAdam"),
]


class Analysis(af.ex.Analysis):
    def __init__(self, centre=25.0):
        x = np.arange(50.0)
        super().__init__(
            data=10.0 * np.exp(-0.5 * ((x - centre) / 5.0) ** 2),
            noise_map=np.ones(50),
            use_jax=True,
        )
        self.calls = 0

    def _count(self, _):
        self.calls += 1

    def log_likelihood_function(self, instance, xp=np):
        log_likelihood = super().log_likelihood_function(instance, xp=xp)
        # Called once for every model of a batch.
        jax.debug.callback(self._count, log_likelihood)
        return log_likelihood


@pytest.fixture(name="fit")
def make_fit(monkeypatch):
    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
    monkeypatch.setitem(
        af.conf.instance["general"]["test"], "check_likelihood_function", True
    )
    # A damaged file is looked at twice, this long apart.
    monkeypatch.setattr(checkpoint, "PROBE_INTERVAL", 0.0)

    for cls in (af.NSS, af.MultiStartAdam):
        monkeypatch.setattr(cls, "plot_results", lambda self, samples: None)

    save_nss = nss._save_checkpoint
    update_multi_start = af.MultiStartAdam.perform_update

    def fit(search_cls, settings, session, stops_after=None, centre=25.0, **kwargs):
        search = search_cls(
            **{"name": "resume", "session": session, "seed": 1, **settings, **kwargs}
        )
        # So that what a finished fit leaves behind can be seen.
        search.paths.remove_files = False
        model = af.Model(
            af.ex.Gaussian,
            centre=af.UniformPrior(0.0, 50.0),
            normalization=af.UniformPrior(0.0, 50.0),
            sigma=af.UniformPrior(1.0, 20.0),
        )
        checkpoints = 0

        def count_checkpoint():
            nonlocal checkpoints
            checkpoints += 1
            if checkpoints == stops_after:
                raise KeyboardInterrupt

        def save(*args, **kwargs):
            save_nss(*args, **kwargs)
            count_checkpoint()

        def update(self, *args, during_analysis, **kwargs):
            # The checkpoint has been written just before.
            if during_analysis:
                count_checkpoint()
            return update_multi_start(
                self, *args, during_analysis=during_analysis, **kwargs
            )

        monkeypatch.setattr(nss, "_save_checkpoint", save)
        monkeypatch.setattr(af.MultiStartAdam, "perform_update", update)

        analysis = Analysis(centre=centre)
        try:
            result = search.fit(model=model, analysis=analysis)
        except KeyboardInterrupt:
            result = None
        jax.effects_barrier()
        return search, result, analysis.calls

    return fit


def _checkpoint_of(search):
    return search.paths.search_internal_path / search.resume_state.filename


def _moved_aside(search):
    path = _checkpoint_of(search)
    return list(path.parent.parent.glob(f"search_internal.failed_*/{path.name}"))


@pytest.fixture(name="other_session")
def make_other_session():
    other = sa.create_engine("sqlite://")
    db.Base.metadata.create_all(other)
    with sa.orm.Session(bind=other) as session:
        yield session


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
def test_a_stopped_fit_resumes(session, fit, search_cls, settings, stops_after):
    """
    It ends where a fit which was not stopped does.
    """
    _, expected, calls = fit(search_cls, settings, session=None, name="new")

    stopped, result, _ = fit(search_cls, settings, session, stops_after=stops_after)
    assert result is None
    assert _checkpoint_of(stopped).exists()

    _, result, resumed_calls = fit(search_cls, settings, session)

    assert resumed_calls < 0.6 * calls
    assert result.log_likelihood == pytest.approx(expected.log_likelihood)
    assert not _moved_aside(stopped)


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
def test_a_finished_fit_is_loaded(
    session, other_session, fit, search_cls, settings, stops_after
):
    """
    From the database. With a new database it is continued from what is left of it, which is
    only the checkpoint.
    """
    finished, expected, calls = fit(search_cls, settings, session)
    path = _checkpoint_of(finished)
    assert [file.name for file in path.parent.iterdir()] == [path.name]

    _, result, loaded_calls = fit(search_cls, settings, session)
    # The check that the result is of these data.
    assert loaded_calls == 1
    assert result.log_likelihood == pytest.approx(expected.log_likelihood)

    _, result, continued_calls = fit(search_cls, settings, other_session)
    assert continued_calls < 0.6 * calls
    assert result.log_likelihood == pytest.approx(expected.log_likelihood)


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
def test_two_fits_in_a_database_have_their_own_checkpoints(
    session, fit, search_cls, settings, stops_after
):
    first, _, _ = fit(
        search_cls, settings, session, stops_after=stops_after, unique_tag="first"
    )
    content = _checkpoint_of(first).read_bytes()

    second, result, calls = fit(
        search_cls, settings, session, centre=30.0, unique_tag="second"
    )
    _, expected, new_calls = fit(search_cls, settings, None, centre=30.0, name="new")

    assert _checkpoint_of(second) != _checkpoint_of(first)
    assert _checkpoint_of(first).read_bytes() == content
    assert calls == pytest.approx(new_calls, rel=0.05)
    assert result.log_likelihood == pytest.approx(expected.log_likelihood)


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
@pytest.mark.parametrize("is_stopped", [True, False])
def test_a_checkpoint_of_other_data_is_refused(
    session, other_session, fit, search_cls, settings, stops_after, is_stopped
):
    """
    The database has no result of the first fit: it was killed, or this database is new.
    """
    first, _, _ = fit(
        search_cls, settings, session, stops_after=stops_after if is_stopped else None
    )
    path = _checkpoint_of(first)
    content = path.read_bytes()

    with pytest.raises(af.exc.SearchException, match="cannot be resumed") as error:
        fit(search_cls, settings, other_session, centre=30.0)

    assert str(path.parent) in str(error.value)
    assert path.read_bytes() == content
    assert not _moved_aside(first)


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
@pytest.mark.parametrize("left_by", ["finished database", "stopped database", "folder"])
def test_a_fit_without_a_database_refuses_a_checkpoint_of_other_data(
    session, fit, search_cls, settings, stops_after, left_by
):
    """
    It uses the folder of a fit with a database of the same name, which writes no result there
    that could be compared.
    """
    _, expected, calls = fit(search_cls, settings, session=None, name="new")

    if left_by == "folder":
        # In the first update of MultiStart, before it writes a result. NSS writes none.
        stops_after = 1 if search_cls is af.MultiStartAdam else stops_after
    elif left_by == "finished database":
        stops_after = None
    first, _, _ = fit(
        search_cls,
        settings,
        session=None if left_by == "folder" else session,
        stops_after=stops_after,
    )
    path = _checkpoint_of(first)
    content = path.read_bytes()

    with pytest.raises(af.exc.SearchException, match="cannot be resumed") as error:
        fit(search_cls, settings, session=None, centre=30.0)

    assert str(path.parent) in str(error.value)
    assert path.read_bytes() == content
    assert not _moved_aside(first)

    _, result, resumed_calls = fit(search_cls, settings, session=None)
    assert resumed_calls < calls
    assert result.log_likelihood == pytest.approx(expected.log_likelihood)


def test_an_earlier_result_does_not_vouch_for_the_checkpoint_of_another_fit(
    session, fit
):
    """
    The result in the folder is of the same data, but the checkpoint is of a later fit with a
    database and other data.
    """
    search_cls, settings = MULTI_START
    first, _, _ = fit(search_cls, settings, session=None, stops_after=4)
    assert first.paths.load_samples_summary().max_log_likelihood_sample is not None
    shutil.rmtree(_checkpoint_of(first).parent)

    fit(search_cls, settings, session, stops_after=4, centre=30.0)

    with pytest.raises(af.exc.SearchException, match="cannot be resumed"):
        fit(search_cls, settings, session=None)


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

    expected = Analysis().log_likelihood_function(
        model.instance_from_vector(vector=list(parameters))
    )
    if search_cls is af.MultiStartAdam:
        expected += sum(model.log_prior_list_from_vector(vector=list(parameters)))
        expected *= -2.0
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


def test_a_multi_start_checkpoint_without_its_entries_is_moved_aside(session, fit):
    search_cls, settings = MULTI_START
    stopped, _, _ = fit(search_cls, settings, session, stops_after=4)
    stopped.resume_state.save(stopped.paths, {"params": np.ones((4, 3))})

    _, result, _ = fit(search_cls, settings, session)

    assert np.isfinite(result.log_likelihood)
    assert len(_moved_aside(stopped)) == 1


@pytest.mark.parametrize("search_cls", [af.NSS, af.MultiStartAdam])
def test_nothing_is_stored_without_an_output_folder(search_cls):
    assert search_cls.resume_state.path(NullPaths()) is None
