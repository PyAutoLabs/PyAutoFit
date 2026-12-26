"""
An interrupted Emcee or Zeus chain stops, when resumed, at the step an uninterrupted one does.
"""
import importlib.util

import numpy as np
import pytest

import autofit as af

SEARCHES = [
    af.Emcee,
    pytest.param(
        af.Zeus,
        marks=pytest.mark.skipif(
            importlib.util.find_spec("zeus") is None,
            reason="requires zeus-mcmc (installed via the [optional] extras)",
        ),
    ),
]

NSTEPS = 90
CHUNK = 30


class Interrupted(Exception):
    pass


class GaussianAnalysis(af.Analysis):
    def log_likelihood_function(self, instance):
        return -0.5 * (
            (instance.centre - 50.0) ** 2 / 25.0
            + (instance.normalization - 5.0) ** 2
            + (instance.sigma - 10.0) ** 2
        )


def fit_steps(search_cls, monkeypatch, settings, interrupt_after=None):
    """
    The number of steps in the chain once the fit's `run` returns, or `None` when it was
    interrupted after `interrupt_after` chunks of `CHUNK` steps.
    """
    np.random.seed(1)

    model = af.Model(
        af.ex.Gaussian,
        centre=af.UniformPrior(lower_limit=0.0, upper_limit=100.0),
        normalization=af.UniformPrior(lower_limit=0.0, upper_limit=10.0),
        sigma=af.UniformPrior(lower_limit=0.0, upper_limit=25.0),
    )
    search = search_cls(
        name="resume",
        nwalkers=12,
        nsteps=NSTEPS,
        seed=1,
        iterations_per_full_update=CHUNK,
        auto_correlation_settings=af.AutoCorrelationsSettings(**settings),
    )

    steps = []
    run = search_cls.run

    def recorded_run(self, ctx):
        chunks = []

        def update(search_internal):
            chunks.append(search_internal)
            if len(chunks) == interrupt_after:
                raise Interrupted()

        ctx.update = update
        search_internal = run(self, ctx)
        steps.append(len(search_internal.get_log_prob()))
        return search_internal

    with monkeypatch.context() as patch:
        patch.setattr(search_cls, "run", recorded_run)
        try:
            search.fit(model=model, analysis=GaussianAnalysis())
        except Interrupted:
            return None

    return steps[0]


# Thresholds any chain longer than `check_size` meets, and ones no chain does.
CONVERGED = dict(check_size=10, required_length=0, change_threshold=1.0e8)
UNCONVERGED = dict(check_size=10, required_length=1.0e8, change_threshold=0.0)


@pytest.mark.parametrize("search_cls", SEARCHES)
@pytest.mark.parametrize("interrupt_after", [1, 2])
@pytest.mark.parametrize(
    "settings",
    [
        dict(check_for_convergence=False, **CONVERGED),
        dict(check_for_convergence=True, **UNCONVERGED),
    ],
)
def test__resumed_chain_takes_all_of_its_steps(
    search_cls, interrupt_after, settings, monkeypatch
):
    assert fit_steps(search_cls, monkeypatch, settings, interrupt_after) is None
    assert fit_steps(search_cls, monkeypatch, settings) == NSTEPS


@pytest.mark.parametrize("search_cls", SEARCHES)
def test__resumed_converged_chain_still_stops(search_cls, monkeypatch):
    settings = dict(check_for_convergence=False, **CONVERGED)
    assert fit_steps(search_cls, monkeypatch, settings, interrupt_after=1) is None

    settings["check_for_convergence"] = True
    assert fit_steps(search_cls, monkeypatch, settings) == CHUNK


@pytest.mark.parametrize("search_cls", SEARCHES)
def test__chain_of_check_size_steps_or_fewer_is_never_stopped(search_cls, monkeypatch):
    """
    `check_size` is compared to the whole chain, not to the last chunk of steps.
    """
    settings = dict(CONVERGED, check_for_convergence=True, check_size=CHUNK)
    assert fit_steps(search_cls, monkeypatch, settings) == 2 * CHUNK
