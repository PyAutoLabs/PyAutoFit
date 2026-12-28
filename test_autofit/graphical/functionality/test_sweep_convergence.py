"""
``EPHistory(residual_tol=...)`` ends a run after a sweep whose largest undamped
residual is small (PyAutoFit#1823). It is off by default.
"""
import logging

import numpy as np
import pytest

from autofit import graphical as graph
from autofit.graphical.expectation_propagation.factor_optimiser import ExactFactorFit
from autofit.graphical.expectation_propagation.history import (
    EPHistory,
    FactorHistory,
    _divergence,
)
from autofit.messages.normal import NormalMessage
from autofit.messages.truncated_normal import TruncatedNormalMessage

from .test_ep_scaling import LinkOptimiser, make_star


def run(delta=1.0, max_steps=60, optimiser=None, n=6, approx=None, **history):
    approx = approx or make_star(n)
    optimiser = graph.EPOptimiser(
        approx.factor_graph,
        default_optimiser=optimiser or LinkOptimiser(),
        updater=graph.SimplerUpdater(delta=delta),
        ep_history=EPHistory(**history),
        paths=False,
    )
    return optimiser, optimiser.run(approx, max_steps=max_steps)


def exact_posterior(approx):
    """
    Mean and standard deviation of each variable of ``make_star``, a linear model
    with Gaussian noise. EP is exact for it, as its graph is a tree.
    """
    variables = sorted(approx.all_variables, key=lambda v: v.id)
    index = {v: i for i, v in enumerate(variables)}
    precision = np.zeros((len(variables),) * 2)
    linear = np.zeros(len(variables))
    for factor in approx.factor_graph.factors:
        positions = [index[v] for v in factor.args]
        if len(positions) == 2:
            precision[np.ix_(positions, positions)] += [[1.0, -1.0], [-1.0, 1.0]]
        else:
            message = factor._factor
            precision[positions[0], positions[0]] += 1 / message.sigma ** 2
            linear[positions[0]] += message.mean / message.sigma ** 2
    covariance = np.linalg.inv(precision)
    return variables, covariance @ linear, np.sqrt(np.diag(covariance))


def n_sweeps(optimiser):
    return len(optimiser.diagnostics.factor_rows) / len(optimiser.factors)


@pytest.mark.parametrize("delta", [1.0, 0.5])
def test_converges_on_the_exact_posterior(delta):
    optimiser, result = run(delta=delta, kl_tol=None, residual_tol=1e-16)
    assert 2 <= n_sweeps(optimiser) < 60

    variables, means, sigmas = exact_posterior(result)
    mean_field = result.mean_field
    assert [mean_field[v].mean for v in variables] == pytest.approx(means, abs=1e-6)
    assert [mean_field[v].sigma for v in variables] == pytest.approx(sigmas, rel=1e-6)

    values = [residual.value for residual in optimiser.ep_history.sweep_residuals]
    assert values[-1] < 1e-16 < min(values[:-1])


def test_no_termination_in_the_first_sweep():
    optimiser, _ = run(kl_tol=None, residual_tol=1e10)
    assert n_sweeps(optimiser) == 2


def test_starting_at_the_fixed_point_still_takes_a_second_sweep():
    _, result = run(kl_tol=None, residual_tol=1e-16)
    optimiser, _ = run(approx=result, kl_tol=None, residual_tol=1e-10)
    assert n_sweeps(optimiser) == 2


def test_damping_does_not_make_convergence():
    """
    With delta = 1/n the mean field creeps, so its KL divergence between sweeps
    drops below the tolerance while the fits still disagree with it.
    """
    n = 30
    tol = 0.02
    by_kl, result = run(delta=1 / n, n=n, kl_tol=tol)
    assert n_sweeps(by_kl) < 60

    by_residual, _ = run(
        delta=1 / n, n=n, kl_tol=None, residual_tol=tol, max_steps=int(n_sweeps(by_kl))
    )
    residuals = by_residual.ep_history.sweep_residuals
    assert len(residuals) == int(n_sweeps(by_kl))
    assert residuals[-1].value > tol


def test_a_rejected_projection_is_not_converged(caplog):
    """
    An optimiser whose fit of one factor is always wider than the cavity: the
    message is reverted every time, so its variable never moves again.
    """

    class Wide(LinkOptimiser):
        def optimise(self, factor_approx, status=graph.Status()):
            dist, status = super().optimise(factor_approx, status)
            if factor_approx.factor.name == "pop_theta_0":
                theta = factor_approx.factor.args[0]
                cavity = factor_approx.cavity_dist[theta]
                dist[theta] = NormalMessage(cavity.mean, 2 * cavity.sigma)
            return dist, status

    # Library loggers may not propagate, so the handler is added by hand.
    history_logger = logging.getLogger(
        "autofit.graphical.expectation_propagation.history"
    )
    history_logger.addHandler(caplog.handler)
    try:
        optimiser, _ = run(
            optimiser=Wide(), kl_tol=None, residual_tol=1e-6, max_steps=12
        )
    finally:
        history_logger.removeHandler(caplog.handler)
    assert n_sweeps(optimiser) == 12
    last = optimiser.ep_history.sweep_residuals[-1]
    assert last.rejected == [("pop_theta_0", "theta_0")]
    assert last.value < 1e-6
    assert "theta_0 of pop_theta_0" in caplog.text


def test_a_failed_fit_is_not_converged():
    class FailsLast(LinkOptimiser):
        def optimise(self, factor_approx, status=graph.Status()):
            if factor_approx.factor.name == "prior_mu":
                return factor_approx.model_dist, graph.Status(
                    success=False, updated=False, flag=graph.utils.StatusFlag.FAILURE
                )
            return super().optimise(factor_approx, status)

    optimiser, _ = run(
        optimiser=FailsLast(), kl_tol=None, residual_tol=1e-6, max_steps=12
    )
    assert n_sweeps(optimiser) == 12
    last = optimiser.ep_history.sweep_residuals[-1]
    assert last.rejected == [("prior_mu", "mu")]


def test_a_second_run_starts_again():
    approx = make_star()
    optimiser, _ = run(approx=approx, kl_tol=None, residual_tol=1e-10)
    optimiser.run(approx, max_steps=1)
    assert len(optimiser.ep_history.sweep_residuals) == 1


def test_off_by_default():
    optimiser, _ = run()
    assert optimiser.ep_history.residual_tol is None
    assert optimiser.ep_history.sweep_residuals == []


def test_stochastic_optimiser_refuses_it():
    approx = make_star()
    optimiser = graph.StochasticEPOptimiser(
        approx.factor_graph,
        default_optimiser=LinkOptimiser(),
        ep_history=EPHistory(residual_tol=1e-3),
        paths=False,
    )
    with pytest.raises(ValueError, match="residual_tol"):
        optimiser.run(approx, [])


def _truncated_run(**history):
    """
    Two truncated factors at zero, from a start far below the lower limit, where
    `TruncatedNormalMessage.kl` can return minus infinity. Each sweep moves little.
    """
    x = graph.Variable("x")
    limits = dict(lower_limit=0.0, upper_limit=np.inf)
    factors = [
        TruncatedNormalMessage(0.0, 1.0, **limits).as_factor(x, name=name)
        for name in ("a", "b")
    ]
    start = TruncatedNormalMessage(-9.0, 1.0, **limits)
    approx = graph.EPMeanField.from_approx_dists(graph.FactorGraph(factors), {x: start})
    optimiser = graph.EPOptimiser(
        approx.factor_graph,
        default_optimiser=ExactFactorFit(),
        updater=graph.SimplerUpdater(delta=0.1),
        ep_history=EPHistory(**history),
        paths=False,
    )
    result = optimiser.run(approx, max_steps=200)
    return optimiser, result.mean_field[x]


def test_truncated_messages_outside_their_limits():
    optimiser, message = _truncated_run(kl_tol=None, residual_tol=1e-8)
    assert message.mean == pytest.approx(0.0, abs=1e-3)
    values = [residual.value for residual in optimiser.ep_history.sweep_residuals]
    assert min(values) >= -1e-6


class _FixedDivergence(NormalMessage):
    def kl(self, dist):
        return self.divergence


@pytest.mark.parametrize("divergence", [np.nan, -np.inf, -0.05])
def test_an_untrustworthy_divergence_is_not_small(divergence):
    message = _FixedDivergence(0.0, 1.0)
    message.divergence = np.array([0.0, divergence])
    assert _divergence(message, NormalMessage(0.0, 1.0)) == np.inf
    message.divergence = np.array([0.0, 2.0])
    assert _divergence(message, NormalMessage(0.0, 1.0)) == 2.0


def test_minus_infinity_does_not_meet_kl_tol(monkeypatch):
    history = EPHistory()
    monkeypatch.setattr(FactorHistory, "kl_divergence", lambda self: -np.inf)
    assert not history.is_kl_converged(make_star(2).factor_graph.factors[0])


@pytest.mark.parametrize("mode", ["revert", "flat", "damp"])
def test_a_replaced_projection_is_not_converged(mode):
    """
    One fit is always a little wider than its cavity, by less than the tolerance.
    """

    class Wide(LinkOptimiser):
        def optimise(self, factor_approx, status=graph.Status()):
            dist, status = super().optimise(factor_approx, status)
            if factor_approx.factor.name == "pop_theta_0":
                theta = factor_approx.factor.args[0]
                cavity = factor_approx.cavity_dist[theta]
                dist[theta] = NormalMessage(cavity.mean, 1.0001 * cavity.sigma)
            return dist, status

    approx = make_star(3)
    optimiser = graph.EPOptimiser(
        approx.factor_graph,
        default_optimiser=Wide(),
        updater=graph.SimplerUpdater(invalid_projection=mode),
        ep_history=EPHistory(kl_tol=None, residual_tol=1e-4),
        paths=False,
    )
    optimiser.run(approx, max_steps=8)
    assert n_sweeps(optimiser) == 8


def test_kl_tol_stops_a_run_that_starts_far_outside_the_limits():
    # The KL of the truncated messages was wrong, then NaN, there, and never small
    x = graph.Variable("x")
    limits = dict(lower_limit=0.0, upper_limit=np.inf)
    factors = [
        TruncatedNormalMessage(mean, 1.0, **limits).as_factor(x, name=f"f{i}")
        for i, mean in enumerate((-30.0, -20.0, -25.0))
    ]
    approx = graph.EPMeanField.from_approx_dists(
        graph.FactorGraph(factors), {x: TruncatedNormalMessage(-50.0, 3.0, **limits)}
    )
    optimiser = graph.EPOptimiser(
        approx.factor_graph,
        default_optimiser=ExactFactorFit(),
        ep_history=EPHistory(kl_tol=1e-6),
        paths=False,
    )
    result = optimiser.run(approx, max_steps=20)

    assert len(optimiser.diagnostics.factor_rows) <= 9
    assert result.mean_field[x].mean == pytest.approx(-25.0, abs=1e-3)
