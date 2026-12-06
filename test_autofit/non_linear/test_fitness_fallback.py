"""
The fallback-analysis hook: `Analysis.fallback_analysis` and `Fitness.call_wrap`'s re-scoring of
resampled rows.

A primary likelihood that fails closed returns NaN, which `Fitness.call` maps to the resample
figure of merit. When the analysis offers a fallback, `call_wrap` re-scores exactly those rows
through a second `Fitness` built on the fallback analysis, before history and quick updates book
them. These tests pin that contract on numpy (in-process) and on JAX (in a subprocess: building a
JAX `Fitness` registers pytrees that cannot be unregistered, so a fresh interpreter keeps the
checks independent of test order).
"""

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import autofit as af
from autofit.non_linear.fitness import Fitness

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


class FailClosedAnalysis(af.Analysis):
    """
    log L = -centre ** 2, but NaN (a fail-closed primary) when `centre > fail_above`.

    `fallback` is the analysis `fallback_analysis` returns; `None` means no fallback.
    """

    def __init__(self, fail_above, fallback=None, offset=0.0, use_jax=False):
        super().__init__(use_jax=use_jax)
        self.fail_above = fail_above
        self.fallback = fallback
        self.offset = offset
        self.asked = 0

    def log_likelihood_function(self, instance):
        xp = self._xp
        centre = instance.centre
        log_likelihood = -(centre**2) + self.offset
        return xp.where(centre > self.fail_above, xp.nan, log_likelihood)

    def fallback_analysis(self):
        self.asked += 1
        return self.fallback


def _model():
    model = af.Model(af.ex.Gaussian)
    model.centre = af.UniformPrior(lower_limit=-10.0, upper_limit=10.0)
    model.normalization = 1.0
    model.sigma = 1.0
    return model


#: centre values: 0 and 0.5 pass the primary (fails above 1), 2 and 3 are rescued by the fallback
#: (fails above 3.5), 4 fails both.
CENTRES = np.array([[0.0], [2.0], [0.5], [3.0], [4.0]])


def _fitness(primary, batched=True, **kwargs):
    return Fitness(
        model=_model(),
        analysis=primary,
        resample_figure_of_merit=-1.0e99,
        batched=batched,
        **kwargs,
    )


def test_default_hook_changes_nothing():
    """
    No fallback: identical values, the analysis is asked once, and no second objective is built.
    """
    primary = FailClosedAnalysis(fail_above=1.0)
    fitness = _fitness(primary, store_history=True)

    plain = Fitness(
        model=_model(),
        analysis=FailClosedAnalysis(fail_above=1.0),
        resample_figure_of_merit=-1.0e99,
        batched=True,
    )

    values = fitness.call_wrap(CENTRES)
    fitness.call_wrap(CENTRES)

    assert np.array_equal(values, plain._call(CENTRES))
    assert primary.asked == 1
    assert fitness.fallback_fitness is None
    assert fitness._fallback_fitness is None
    assert fitness.fallback_counts == {
        "evaluated": 0,
        "sent": 0,
        "rescued": 0,
        "resampled": 0,
    }


def test_base_analysis_offers_no_fallback():
    assert af.Analysis().fallback_analysis() is None


def test_sentinel_rows_are_rescored_and_booked():
    fallback = FailClosedAnalysis(fail_above=3.5, offset=-1.0)
    primary = FailClosedAnalysis(fail_above=1.0, fallback=fallback)
    fitness = _fitness(primary, store_history=True)

    values = fitness.call_wrap(CENTRES)

    assert values[0] == 0.0
    assert values[2] == -0.25
    assert values[1] == -5.0  # the fallback's value (-4 - 1), not the sentinel
    assert values[3] == -10.0
    assert values[4] == -1.0e99  # fails in both: stays resampled

    # History books the rescued values, not the sentinels.
    assert np.array_equal(fitness.log_likelihood_history_list[-1], values)

    assert fitness.fallback_counts == {
        "evaluated": 5,
        "sent": 3,
        "rescued": 2,
        "resampled": 1,
    }

    # One level only: the fallback's own fallback is never asked for.
    assert fitness.fallback_fitness._fallback_analysis() is None
    assert fitness.fallback_fitness.analysis is fallback


def test_quick_update_sees_the_rescued_maximum():
    """
    The rescued row is the batch's best: the quick-update maximum must be it, not a sentinel.
    """
    fallback = FailClosedAnalysis(fail_above=10.0, offset=100.0)
    primary = FailClosedAnalysis(fail_above=1.0, fallback=fallback)
    fitness = _fitness(primary, iterations_per_quick_update=1e6)

    fitness.call_wrap(np.array([[0.5], [2.0]]))

    assert fitness.quick_update_max_lh == 96.0
    assert np.array_equal(fitness.quick_update_max_lh_parameters, [2.0])


def test_scalar_path_rescues_one_row():
    fallback = FailClosedAnalysis(fail_above=3.5)
    primary = FailClosedAnalysis(fail_above=1.0, fallback=fallback)
    fitness = _fitness(primary, batched=False)

    assert fitness.call_wrap([0.5]) == -0.25
    assert fitness.call_wrap([2.0]) == -4.0
    assert fitness.call_wrap([4.0]) == -1.0e99
    assert fitness.fallback_counts == {
        "evaluated": 3,
        "sent": 2,
        "rescued": 1,
        "resampled": 1,
    }


def test_chi_squared_sentinel_is_recognised():
    """
    A chi-squared search sees the sentinel multiplied by -2; the hook must still find it.
    """
    fallback = FailClosedAnalysis(fail_above=3.5)
    primary = FailClosedAnalysis(fail_above=1.0, fallback=fallback)
    fitness = _fitness(primary, convert_to_chi_squared=True)

    values = fitness.call_wrap(np.array([[0.5], [2.0], [4.0]]))

    assert values[0] == 0.5
    assert values[1] == 8.0
    assert values[2] == 2.0e99


def test_chi_squared_unmultiplied_sentinel_is_recognised():
    """
    The numpy `FitException` path returns the sentinel without the -2 multiply; it is found too.
    """

    class Raises(FailClosedAnalysis):
        def log_likelihood_function(self, instance):
            if instance.centre > self.fail_above:
                raise af.exc.FitException()
            return -(instance.centre**2)

    primary = Raises(fail_above=1.0, fallback=FailClosedAnalysis(fail_above=3.5))
    fitness = _fitness(primary, convert_to_chi_squared=True)

    values = fitness.call_wrap(np.array([[0.5], [2.0]]))

    assert values.tolist() == [0.5, 8.0]


def test_pickle_drops_the_compiled_fallback_and_keeps_the_counts():
    fallback = FailClosedAnalysis(fail_above=3.5)
    primary = FailClosedAnalysis(fail_above=1.0, fallback=fallback)
    fitness = _fitness(primary)

    fitness.call_wrap(CENTRES)
    assert fitness._fallback_fitness is not None

    restored = pickle.loads(pickle.dumps(fitness))

    assert restored._fallback_fitness is None
    assert restored.fallback_counts == fitness.fallback_counts
    assert np.array_equal(restored.call_wrap(CENTRES), fitness.call_wrap(CENTRES))
    assert restored._fallback_fitness is not None


def test_log_fallback_counts(caplog):
    fallback = FailClosedAnalysis(fail_above=3.5)
    primary = FailClosedAnalysis(fail_above=1.0, fallback=fallback)
    fitness = _fitness(primary)

    with caplog.at_level("INFO", logger="autofit.non_linear.fitness"):
        fitness.log_fallback_counts(final=True)
        assert "Fallback analysis" not in caplog.text

        fitness.call_wrap(CENTRES)
        fitness.log_fallback_counts(final=True)

    assert "3 of 5" in caplog.text
    assert "rescued 2" in caplog.text


def test_shutdown_logs_the_final_counts(caplog):
    fallback = FailClosedAnalysis(fail_above=3.5)
    primary = FailClosedAnalysis(fail_above=1.0, fallback=fallback)
    fitness = _fitness(primary)
    fitness.call_wrap(CENTRES)

    with caplog.at_level("INFO", logger="autofit.non_linear.fitness"):
        fitness.shutdown_quick_update()

    assert "Fallback analysis (end of search)" in caplog.text


@pytest.mark.parametrize("search_cls, noticed", [(af.NSS, True), (af.Nautilus, False)])
def test_device_loop_search_notices_an_unused_fallback(search_cls, noticed, caplog):
    from autofit.non_linear.search.preflight import notice_device_loop_fallback

    with_fallback = FailClosedAnalysis(
        fail_above=1.0, fallback=FailClosedAnalysis(fail_above=3.5)
    )

    with caplog.at_level("INFO", logger="autofit.non_linear.search.preflight"):
        notice_device_loop_fallback(search_cls, with_fallback)
        notice_device_loop_fallback(search_cls, FailClosedAnalysis(fail_above=1.0))

    assert ("does not use it" in caplog.text) is noticed
    assert caplog.text.count("does not use it") == int(noticed)


# ------------------------------------------------------------------------------------- JAX


def _jax_check():
    """
    The JAX half, run in a fresh interpreter (`python <this file> jax`): batched rows padded to
    the fixed widths, the scalar path, and value-and-grad.
    """
    import jax

    jax.config.update("jax_enable_x64", True)

    from autofit.non_linear.fitness import FALLBACK_WIDTHS

    fallback = FailClosedAnalysis(fail_above=3.5, offset=-1.0, use_jax=True)
    primary = FailClosedAnalysis(fail_above=1.0, fallback=fallback, use_jax=True)
    fitness = _fitness(primary, store_history=True)

    values = np.asarray(fitness.call_wrap(CENTRES))
    assert values.tolist() == [0.0, -5.0, -0.25, -10.0, -1.0e99], values
    assert np.array_equal(fitness.log_likelihood_history_list[-1], values)
    assert fitness.fallback_counts["rescued"] == 2

    # 3 flagged rows pad to width 4; 70 flagged rows run as chunks of 64. No other width compiles.
    fitness.call_wrap(np.full((70, 1), 2.0))
    compiled = fitness.fallback_fitness._call.__wrapped__._cache_size()
    assert compiled == 2, compiled
    assert FALLBACK_WIDTHS == (1, 4, 16, 64)

    # No fallback: the primary's own values, nothing else built.
    plain = _fitness(FailClosedAnalysis(fail_above=1.0, use_jax=True))
    plain_values = plain.call_wrap(CENTRES)
    assert np.asarray(plain_values).tolist() == [0.0, -1.0e99, -0.25, -1.0e99, -1.0e99]
    assert plain._fallback_fitness is None

    scalar = _fitness(primary, batched=False)
    assert scalar.call_wrap(np.array([2.0])) == -5.0
    assert scalar.call_wrap(np.array([4.0])) == -1.0e99

    value, gradient = scalar.call_wrap_value_and_grad(np.array([2.0]))
    assert value == -5.0 and np.allclose(gradient, [-4.0]), (value, gradient)
    value, gradient = scalar.call_wrap_value_and_grad(np.array([0.5]))
    assert value == -0.25 and np.allclose(gradient, [-1.0]), (value, gradient)
    print("JAX_FALLBACK_OK")


def test_jax_fallback_in_subprocess():
    pytest.importorskip("jax")

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2])] + sys.path
    )
    env.setdefault("JAX_PLATFORMS", "cpu")

    result = subprocess.run(
        [sys.executable, __file__, "jax"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert "JAX_FALLBACK_OK" in result.stdout, result.stdout + result.stderr


if __name__ == "__main__" and sys.argv[1:] == ["jax"]:
    _jax_check()
