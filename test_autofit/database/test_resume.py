"""
A stopped fit with a database resumes from the checkpoint of its backend, which is in the output
folder, as a fit without a database does.
"""

import importlib.util

import numpy as np
import pytest

import autofit as af
from autofit.non_linear import checkpoint

DYNESTY_STATIC = (af.DynestyStatic, dict(nlive=30, iterations_per_full_update=500))
DYNESTY_DYNAMIC = (
    af.DynestyDynamic,
    dict(nlive_init=30, nlive_batch=30, n_effective=200, iterations_per_full_update=500),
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

    def __init__(self):
        x = np.arange(50.0)
        super().__init__(
            data=10.0 * np.exp(-0.5 * ((x - 25.0) / 5.0) ** 2),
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
    # A damaged file is looked at twice, this long apart.
    monkeypatch.setattr(checkpoint, "PROBE_INTERVAL", 0.0)

    # Drawing takes most of the time. Dynesty's checkpoint holds the method by its name.
    def plot_results(self, samples):
        pass

    for cls in (af.DynestyStatic, af.DynestyDynamic, af.Nautilus, af.Emcee):
        monkeypatch.setattr(cls, "plot_results", plot_results)

    def fit(search_cls, settings, session, name="resume", stops_after=None):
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
            result = search.fit(model=model, analysis=Analysis())
        except KeyboardInterrupt:
            result = None
        return search, result, Analysis.calls

    return fit


def _checkpoint_of(search):
    return search.paths.search_internal_path / search.resume_state.filename


@pytest.mark.parametrize("search_cls, settings, stops_after", SEARCHES)
def test_a_stopped_fit_resumes(session, fit, search_cls, settings, stops_after):
    _, _, calls = fit(search_cls, settings, session=None, name="new")

    stopped, result, _ = fit(search_cls, settings, session, stops_after=stops_after)
    assert result is None
    assert _checkpoint_of(stopped).exists()

    _, result, resumed_calls = fit(search_cls, settings, session)

    assert np.isfinite(result.log_likelihood)
    assert resumed_calls < 0.6 * calls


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
    (moved,) = path.parent.parent.glob(f"search_internal.failed_*/{path.name}")
    assert moved.read_bytes() == damaged


@pytest.mark.parametrize("is_kept", [True, False])
def test_a_finished_fit_leaves_no_checkpoint(session, fit, is_kept, monkeypatch):
    """
    With and without the ``output.search_internal`` setting, which is about the archive. A
    database has none.
    """
    monkeypatch.setattr(af.DynestyStatic, "retains_search_internal", is_kept)

    search, _, _ = fit(*DYNESTY_STATIC, session)

    assert not _checkpoint_of(search).exists()
    assert not list(search.paths.output_path.rglob("search_internal.dill"))
