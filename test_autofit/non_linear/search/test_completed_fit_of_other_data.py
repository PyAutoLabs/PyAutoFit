"""
A completed fit which is run again with other data under the same name loads the result of the
first data, because its identifier does not include the data. It says so in a warning.
"""

import logging
import shutil
from pathlib import Path

import numpy as np
import pytest

import autofit as af
from autofit import database as db
from autofit.database.sqlalchemy_ import sa


class Analysis(af.ex.Analysis):
    calls = 0
    error = None

    def __init__(self, centre=25.0):
        x = np.arange(50.0)
        super().__init__(
            data=10.0 * np.exp(-0.5 * ((x - centre) / 5.0) ** 2),
            noise_map=np.ones(50),
            use_jax=False,
        )

    def log_likelihood_function(self, instance, xp=np):
        Analysis.calls += 1
        if Analysis.error is not None:
            raise Analysis.error
        return super().log_likelihood_function(instance)


@pytest.fixture(name="session", params=["folder", "database"])
def make_session(request):
    if request.param == "folder":
        yield None
        return
    engine = sa.create_engine("sqlite://")
    db.Base.metadata.create_all(engine)
    with sa.orm.Session(bind=engine) as session:
        yield session
    engine.dispose()


@pytest.fixture(name="fit")
def make_fit(monkeypatch, caplog, session):
    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
    monkeypatch.setitem(
        af.conf.instance["general"]["test"], "check_likelihood_function", True
    )
    monkeypatch.setattr(af.Emcee, "plot_results", lambda self, samples: None)
    monkeypatch.setattr(Analysis, "error", None)

    def fit(centre=25.0, unique_tag=None):
        search = af.Emcee(
            name="completed",
            session=session,
            unique_tag=unique_tag,
            number_of_cores=1,
            seed=1,
            nwalkers=10,
            nsteps=60,
        )
        model = af.Model(
            af.ex.Gaussian,
            centre=af.UniformPrior(0.0, 50.0),
            normalization=af.UniformPrior(0.0, 50.0),
            sigma=af.UniformPrior(1.0, 20.0),
        )
        Analysis.calls = 0
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            result = search.fit(model=model, analysis=Analysis(centre=centre))
        warnings = [
            record.getMessage()
            for record in caplog.records
            if "completed fit" in record.getMessage()
        ]
        return search, result, Analysis.calls, warnings

    return fit


def test_other_data_gives_a_warning_and_the_first_result(fit):
    _, first, _, warnings = fit()
    assert warnings == []

    search, result, calls, warnings = fit(centre=30.0)

    assert result.log_likelihood == first.log_likelihood
    assert calls == 1
    (warning,) = warnings
    assert str(search.paths.output_path) in warning
    assert f"Old Log Likelihood = {first.log_likelihood}" in warning
    assert "New Log Likelihood = " in warning
    assert "unique_tag" in warning


def test_the_advice_of_the_warning_gives_a_new_fit(fit, session):
    _, first, new_calls, _ = fit()
    search, _, _, (warning,) = fit(centre=30.0)

    _, result, calls, warnings = fit(centre=30.0, unique_tag="other")
    assert calls > 0.5 * new_calls
    assert warnings == []
    assert result.log_likelihood != first.log_likelihood

    if session is not None:
        assert "delete" not in warning
        return

    folder, archive = Path(search.paths.output_path), Path(search.paths._zip_path)
    assert str(archive) in warning
    assert archive.exists()
    shutil.rmtree(folder, ignore_errors=True)
    archive.unlink()

    _, result, calls, warnings = fit(centre=30.0)
    assert calls > 0.5 * new_calls
    assert warnings == []


def test_the_same_data_gives_no_warning(fit):
    _, first, _, _ = fit()
    _, result, calls, warnings = fit()

    assert result.log_likelihood == first.log_likelihood
    assert calls == 1
    assert warnings == []


def test_the_check_can_be_switched_off(fit, monkeypatch):
    fit()
    monkeypatch.setitem(
        af.conf.instance["general"]["test"], "check_likelihood_function", False
    )
    _, _, calls, warnings = fit(centre=30.0)

    assert calls == 0
    assert warnings == []


def test_a_likelihood_which_fails_does_not_stop_the_result_from_loading(
    fit, monkeypatch
):
    _, first, _, _ = fit()
    monkeypatch.setattr(Analysis, "error", RuntimeError("no such file"))
    _, result, _, warnings = fit()

    assert result.log_likelihood == first.log_likelihood
    (warning,) = warnings
    assert "RuntimeError: no such file" in warning


def test_a_later_step_of_an_ep_factor_is_not_checked(fit, monkeypatch):
    fit()
    monkeypatch.setattr(af.Emcee, "_ep_factor_search", True, raising=False)
    _, _, calls, warnings = fit(centre=30.0)

    assert calls == 0
    assert warnings == []
