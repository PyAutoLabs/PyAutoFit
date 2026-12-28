"""
A factor whose finite-difference step is lost to 32-bit precision (PyAutoFit#1823).
"""
import logging

import numpy as np
import pytest

import autofit as af
from autofit import graphical as graph
from autofit.graphical.utils import StatusFlag
from autofit.messages.normal import NormalMessage
from autofit.messages.truncated_normal import TruncatedNormalMessage

DATA = np.linspace(4.0, 6.0, 20)
LOGGER = "autofit.graphical.laplace.optimiser"

# The posterior of the centre under a N(3, 2^2) prior
PRECISION = 0.25 + 20.0
MEAN = (0.75 + DATA.sum()) / PRECISION
STD = PRECISION**-0.5


def _output_32(x):
    """32-bit throughout."""
    return np.float32(-0.5) * np.sum((DATA.astype(np.float32) - np.float32(x)) ** 2)


def _hidden_32(x):
    """32-bit inside, but returns a Python float."""
    return float(_output_32(x))


def _input_32(x):
    """The input is rounded to 32-bit, the rest is 64-bit."""
    return -0.5 * np.sum((DATA - float(np.float32(x))) ** 2)


def _likelihood_64(x):
    return -0.5 * np.sum((DATA - x) ** 2)


def _approx(likelihood, mean=3.0, sigma=2.0, **kwargs):
    x = graph.Variable("x")
    factor = graph.Factor(likelihood, x, name="likelihood", **kwargs)
    message = NormalMessage(mean, sigma)
    prior = message.as_factor(x, name="prior")
    model_approx = graph.EPMeanField.from_approx_dists(
        prior * factor, {x: message}
    )
    return model_approx, factor, x


def _optimise(likelihood, optimiser=None, **kwargs):
    model_approx, factor, x = _approx(likelihood, **kwargs)
    optimiser = optimiser or af.LaplaceOptimiser()
    result, status = optimiser.optimise(model_approx.factor_approximation(factor))
    return result[x], status


@pytest.mark.parametrize("likelihood", [_output_32, _hidden_32, _input_32])
def test__lost_step_is_a_failure(likelihood, caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, status = _optimise(likelihood)

    assert not status.success
    assert not status.updated
    assert status.flag is StatusFlag.FAILURE
    assert "eps=1e-08 is lost" in status.messages[-1]
    assert len([r for r in caplog.records if "eps=1e-08" in r.message]) == 1


def test__same_likelihood_in_64_bit():
    message, status = _optimise(_likelihood_64)

    assert status.flag is StatusFlag.SUCCESS
    assert message.mean == pytest.approx(MEAN, abs=1e-5)
    assert message.sigma == pytest.approx(STD, rel=1e-3)


@pytest.mark.parametrize("likelihood", [_output_32, _hidden_32])
def test__suggested_remedy_works(likelihood):
    # The step and tolerances the warning names
    message, status = _optimise(
        likelihood,
        eps=1e-3 * 2.0,
        optimiser=af.LaplaceOptimiser(
            stop_kws=dict(gtol=1e-2, ftol=1e-3, xtol=1e-4)
        ),
    )

    assert status.success
    assert message.mean == pytest.approx(MEAN, abs=0.05 * STD)
    assert message.sigma == pytest.approx(STD, rel=0.02)


def _skewed_32(x):
    # log-gamma: its mode is at 0, about which it is not symmetric
    z = np.float32(x)
    return np.float32(100.0) * (z - np.exp(z) + np.float32(1.0))


@pytest.mark.parametrize(
    "likelihood, mean",
    [
        (_likelihood_64, DATA.mean()),
        (_output_32, DATA.mean()),
        (_skewed_32, 0.0),
        (lambda x: 2.0, 1.0),
        (lambda x: np.float32(2.0e6), 1.0),
    ],
    ids=["64-bit", "32-bit", "skewed", "constant", "large-constant"],
)
def test__stationary_start_stays_a_success(likelihood, mean, caplog):
    # A genuine optimum at the start point is NO_CHANGE and updates (PyAutoFit#1711)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, status = _optimise(likelihood, mean=mean)

    assert status.success and status.updated
    assert status.flag is StatusFlag.NO_CHANGE
    assert not caplog.records


def test__lost_step_of_a_narrow_likelihood():
    # 15 widths from the mode, where rounding at a small step looks like curvature
    def likelihood(x):
        return np.float32(-0.5) * ((np.float32(x) + np.float32(1.0)) / np.float32(0.07)) ** 2

    _, status = _optimise(likelihood, mean=0.05, sigma=1.0)
    assert status.flag is StatusFlag.FAILURE


@pytest.mark.parametrize(
    "likelihood",
    [
        lambda x: -57.3 - 3.0 * max(float(x) - 1.0, 0.0) ** 2,
        lambda x: -57.3 - 3.0 * max(float(x) - 1.0, 0.0),
        lambda x: -57.3 if x < 1.0 else -80.0,
    ],
    ids=["hinge", "linear-hinge", "edge"],
)
def test__flat_region_beside_an_edge_is_stationary(likelihood):
    # 64-bit, and flat at the mode of the prior, which is the mode of the product
    message, status = _optimise(likelihood, mean=0.5, sigma=1.5)

    assert status.flag is StatusFlag.NO_CHANGE
    assert message.mean == pytest.approx(0.5)
    assert message.sigma == pytest.approx(1.5, rel=1e-3)


def test__factor_that_cannot_be_evaluated_beside_the_start():
    table = np.linspace(-9.0, 0.0, 10)

    # An index beyond the table raises an IndexError
    message, status = _optimise(
        lambda x: table[int(np.floor(x))], mean=9.2, sigma=1.5
    )
    assert status.flag is StatusFlag.NO_CHANGE
    assert message.mean == pytest.approx(9.2)


def test__own_gradient_is_not_checked():
    calls = []

    def likelihood(x):
        calls.append(x)
        return _output_32(x)

    def jacobian(x):
        return likelihood(x), (np.zeros_like(x),)

    _, status = _optimise(likelihood, factor_jacobian=jacobian)
    assert status.flag is StatusFlag.NO_CHANGE


@pytest.mark.parametrize(
    "message",
    [
        TruncatedNormalMessage(0.05, 2.0, lower_limit=0.0, upper_limit=10.0),
        # The physical mean is 0.13, with a width of 0.44
        af.UniformPrior(lower_limit=0.0, upper_limit=100.0).message(-3.0, 1.0),
    ],
    ids=["truncated", "uniform"],
)
def test__support_is_respected(message):
    # Larger steps would leave the support before the slope shows
    evaluated = []

    def likelihood(x):
        evaluated.append(float(x))
        return np.float32(1e6) + np.float32(x)

    x = graph.Variable("x")
    dist = graph.MeanField({x: message})
    factor_approx = graph.FactorApproximation(
        graph.Factor(likelihood, x), dist, dist, dist
    )
    _, status = af.LaplaceOptimiser().optimise(factor_approx)

    assert status.flag is StatusFlag.NO_CHANGE
    assert len(evaluated) > 4
    assert min(evaluated) >= 0.0


def test__ep_names_the_factor(caplog):
    model_approx, factor, x = _approx(_hidden_32)
    optimiser = graph.EPOptimiser(
        model_approx.factor_graph, default_optimiser=af.LaplaceOptimiser(), paths=False
    )
    with caplog.at_level(logging.WARNING):
        optimiser.run(model_approx, max_steps=3)

    # Once for the lost step, whatever the number of sweeps
    assert len([r for r in caplog.records if "eps=1e-08" in r.message]) == 1
    assert any(
        "STALE FACTORS: likelihood" in r.message for r in caplog.records
    )
