"""
Updaters are told the index of each sweep, and ``ScheduledUpdater`` damps by it
(PyAutoFit#1823).
"""
import numpy as np
import pytest

import autofit as af
from autofit import graphical as graph
from autofit.graphical.expectation_propagation.factor_optimiser import (
    AbstractFactorOptimiser,
    ExactFactorFit,
)
from autofit.graphical.expectation_propagation.history import EPHistory
from autofit.graphical.expectation_propagation.identity import ep_identity_from
from autofit.messages.normal import NormalMessage

from .test_ep_scaling import LinkOptimiser, make_star


class Failing(AbstractFactorOptimiser):
    def __init__(self, failures):
        """Raises on the calls whose indices are given, and is exact otherwise."""
        super().__init__()
        self.failures = failures
        self.n_calls = 0

    def optimise(self, factor_approx, status=graph.Status()):
        self.n_calls += 1
        if self.n_calls - 1 in self.failures:
            raise ValueError("no fit")
        return self.exact_fit(factor_approx, status)


class Recording:
    """A constant schedule which records the sweeps it is asked for."""

    def __init__(self):
        self.sweeps = []

    def __call__(self, sweep):
        self.sweeps.append(sweep)
        return 0.5


def make_optimiser(updater, first_optimiser=None):
    x = graph.Variable("x")
    factors = [
        NormalMessage(1.0, 2.0).as_factor(x, name="prior_x"),
        NormalMessage(3.0, 0.5).as_factor(x, name="like_x"),
    ]
    approx = graph.EPMeanField.from_approx_dists(
        graph.FactorGraph(factors), {x: NormalMessage(0.0, 10.0)}
    )
    optimiser = graph.EPOptimiser(
        approx.factor_graph,
        factor_optimisers={
            factors[0]: first_optimiser or ExactFactorFit(),
            factors[1]: ExactFactorFit(),
        },
        ep_history=EPHistory(kl_tol=None),
        updater=updater,
        paths=False,
    )
    return optimiser, approx


def rows(optimiser):
    return [
        (row["mean"], row["std"], row["factor"])
        for row in optimiser.diagnostics.variable_rows
    ]


@pytest.mark.parametrize("failures", [(), (1,), (0, 2)])
def test_schedule_sees_each_sweep_once(failures):
    schedule = Recording()
    optimiser, approx = make_optimiser(
        af.ScheduledUpdater(schedule), Failing(failures)
    )
    optimiser.run(approx, max_steps=4)
    assert schedule.sweeps == [0, 1, 2, 3]


def test_a_run_that_is_abandoned_mid_sweep_restarts_from_zero():
    schedule = Recording()
    optimiser, approx = make_optimiser(
        af.ScheduledUpdater(schedule), Failing(range(1, 4))
    )
    optimiser.run(approx, max_steps=10)
    assert schedule.sweeps == [0, 1, 2, 3]
    optimiser.run(approx, max_steps=2)
    assert schedule.sweeps == [0, 1, 2, 3, 0, 1]


def test_reusing_the_updater_restarts_the_schedule():
    updater = af.ScheduledUpdater([0.2, 0.7, 1.0])
    first, approx = make_optimiser(updater)
    first.run(approx, max_steps=5)
    second, approx = make_optimiser(updater)
    second.run(approx, max_steps=5)
    assert rows(first) == rows(second)


def test_schedule_sets_the_damping_of_each_sweep():
    """The first sweep is that of a constant 0.2, and the second is not."""
    scheduled, approx = make_optimiser(af.ScheduledUpdater([0.2, 1.0]))
    scheduled.run(approx, max_steps=2)
    constant, approx = make_optimiser(af.SimplerUpdater(delta=0.2))
    constant.run(approx, max_steps=2)

    assert rows(scheduled)[:2] == rows(constant)[:2]
    assert rows(scheduled)[2] != rows(constant)[2]


def test_constant_schedule_is_a_simpler_updater():
    scheduled, approx = make_optimiser(af.ScheduledUpdater(lambda sweep: 0.5))
    scheduled.run(approx, max_steps=3)
    constant, approx = make_optimiser(af.SimplerUpdater(delta=0.5))
    constant.run(approx, max_steps=3)
    assert rows(scheduled) == rows(constant)


class Analysis(af.Analysis):
    def log_likelihood_function(self, instance):
        return -((instance.centre - 1.0) ** 2)


def test_decomposed_hierarchical_factors_are_one_sweep():
    """
    A ``HierarchicalFactor`` becomes one factor per drawn variable, all of one name,
    so a count of calls per factor would run ahead of the sweeps.
    """
    hierarchical = graph.HierarchicalFactor(
        af.GaussianPrior,
        mean=af.GaussianPrior(mean=1.0, sigma=5.0),
        sigma=af.TruncatedGaussianPrior(
            mean=2.0, sigma=1.0, lower_limit=0.0, upper_limit=np.inf
        ),
    )
    factors = []
    for _ in range(3):
        centre = af.GaussianPrior(mean=2.0, sigma=5.0)
        hierarchical.add_drawn_variable(centre)
        model = af.Model(af.ex.Gaussian, centre=centre, normalization=1.0, sigma=1.0)
        factors.append(graph.AnalysisFactor(model, analysis=Analysis(use_jax=False)))

    class Deltas(af.ScheduledUpdater):
        used = []

        def delta(self, factor, model_approx):
            self.used.append(super().delta(factor, model_approx))
            return self.used[-1]

    schedule = [0.3, 0.6]
    graph.FactorGraphModel(*factors, hierarchical).optimise(
        af.LaplaceOptimiser(),
        paths=False,
        ep_history=EPHistory(kl_tol=None),
        updater=Deltas(schedule),
        max_steps=2,
    )
    n = len(Deltas.used) // 2
    assert n >= 6
    assert Deltas.used == [0.3] * n + [0.6] * n


def test_stochastic_batches_are_sweeps():
    schedule = Recording()
    plate = graph.Plate(name="obs")
    x = graph.Variable("x", plate)
    factor = NormalMessage(np.zeros(4), np.ones(4)).as_factor(x, name="like")
    approx = graph.EPMeanField.from_approx_dists(
        graph.FactorGraph([factor]), {x: NormalMessage(np.ones(4), np.ones(4))}
    )
    optimiser = graph.StochasticEPOptimiser(
        approx.factor_graph,
        factor_optimisers={factor: ExactFactorFit()},
        ep_history=EPHistory(kl_tol=None),
        updater=af.ScheduledUpdater(schedule),
        paths=False,
    )
    optimiser.visualiser = lambda *_: None
    optimiser.run(approx, [{plate: [0, 1]}, {plate: [2, 3]}, {plate: [0, 2]}])
    assert schedule.sweeps == [0, 1, 2]


def test_updaters_with_only_delta_still_work():
    class Mine(af.ApproxUpdater):
        def delta(self, factor, model_approx):
            return 0.5

    mine, approx = make_optimiser(Mine())
    mine.run(approx, max_steps=3)
    constant, approx = make_optimiser(af.SimplerUpdater(delta=0.5))
    constant.run(approx, max_steps=3)
    assert rows(mine) == rows(constant)


def test_delta_outside_of_a_run_is_that_of_the_first_sweep():
    assert af.ScheduledUpdater([0.2, 1.0]).delta(None, None) == 0.2


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan"), None, [0.5]])
def test_invalid_deltas(bad):
    optimiser, approx = make_optimiser(af.ScheduledUpdater(lambda sweep: bad))
    with pytest.raises(ValueError, match="sweep 0"):
        optimiser.run(approx, max_steps=1)


def test_empty_schedule():
    with pytest.raises(ValueError, match="empty"):
        af.ScheduledUpdater([])


def test_identity():
    def identity(schedule):
        return ep_identity_from([], {}, af.ScheduledUpdater(schedule))

    assert identity([0.2, 1.0]) == identity([0.2, 1.0])
    assert identity([0.2, 1.0]) != identity([0.3, 1.0])
    assert identity([0.2, 1.0]) != identity([0.2, 0.2, 1.0])
    # The same deltas give the same run, however they are written.
    assert identity([0.2, 1.0]) == identity(lambda sweep: 1.0 if sweep else 0.2)
    assert identity(lambda sweep: [0.2, 0.5][sweep])[1:] == ["0.2", "0.5"]
    assert identity([1.0]) != ep_identity_from([], {}, af.SimplerUpdater(1.0))


def test_invalid_projection():
    default = af.ScheduledUpdater([0.5, 1.0])
    flat = af.ScheduledUpdater([0.5, 1.0], invalid_projection="flat")

    assert default.invalid_projection == "revert"
    assert flat.invalid_projection == "flat"
    assert default.identity_from([]) != flat.identity_from([])

    with pytest.raises(ValueError, match="invalid_projection"):
        af.ScheduledUpdater([1.0], invalid_projection="zero")


@pytest.mark.parametrize("mode", ["revert", "flat", "damp"])
@pytest.mark.parametrize(
    "make_updater",
    [
        lambda factors, mode: af.ScheduledUpdater([1.0, 1.0, 0.0], mode),
        lambda factors, mode: af.FactorUpdater(
            {f: 0.0 for f in factors}, invalid_projection=mode
        ),
    ],
    ids=["scheduled", "factor"],
)
def test_a_delta_of_zero_keeps_every_message(make_updater, mode):
    optimiser, approx = make_optimiser(None)
    optimiser.updater = make_updater(approx.factor_graph.factors, mode)
    result = optimiser.run(approx, max_steps=2)
    held = optimiser.run(result, max_steps=5)

    flags = {row["flag"] for row in optimiser.diagnostics.factor_rows}
    assert "BAD_PROJECTION" not in flags
    for before, after in zip(result.mean_field.values(), held.mean_field.values()):
        assert after.mean == pytest.approx(before.mean, rel=1e-12)
        assert after.sigma == pytest.approx(before.sigma, rel=1e-12)


def test_integer_deltas_name_the_same_folder():
    assert af.ScheduledUpdater([0, 1]).identity_from([]) == af.ScheduledUpdater(
        [0.0, 1.0]
    ).identity_from([])


@pytest.mark.parametrize("schedule", [[0, 0, 1], [1, 0, 1]])
def test_a_sweep_with_a_delta_of_zero_is_not_convergence(schedule):
    approx = make_star(6)

    def run(updater, max_steps):
        return graph.EPOptimiser(
            approx.factor_graph,
            default_optimiser=LinkOptimiser(),
            updater=updater,
            ep_history=EPHistory(kl_tol=1e-8),
            paths=False,
        ).run(approx, max_steps=max_steps).mean_field

    exact = run(None, 60)
    result = run(af.ScheduledUpdater(schedule), 60)
    for variable, message in exact.items():
        assert result[variable].mean == pytest.approx(message.mean, abs=1e-3)
        assert result[variable].sigma == pytest.approx(message.sigma, rel=1e-3)


def test_the_residual_rule_stops_with_a_factor_that_is_held():
    optimiser, approx = make_optimiser(None)
    held = approx.factor_graph.factors[0]
    optimiser.updater = af.FactorUpdater({held: 0.0})
    optimiser.ep_history = EPHistory(kl_tol=None, residual_tol=1e6)
    optimiser.run(approx, max_steps=10)
    assert len(optimiser.ep_history.sweep_residuals) == 2


def test_a_delta_for_each_element():
    x = graph.Variable("x")
    delta = np.array([0.2, 0.5, 0.9])
    cavity, last, tilted = (
        graph.MeanField({x: NormalMessage(np.full(3, m), np.full(3, s))})
        for m, s in ((0.0, 2.0), (1.0, 3.0), (0.5, 1.0))
    )
    new, status = tilted.update_factor_mean_field(
        cavity, last, delta=graph.MeanField({x: delta})
    )
    precision = delta * (1 - 0.25) + (1 - delta) / 9
    assert status.success
    assert new[x].sigma == pytest.approx(precision**-0.5)


def test_a_held_factor_keeps_its_result_and_the_evidence_is_right():
    approx = make_star(6)
    held = approx.factor_graph.factors[0]

    def run(updater, start):
        optimiser = graph.EPOptimiser(
            approx.factor_graph,
            default_optimiser=LinkOptimiser(),
            updater=updater,
            ep_history=EPHistory(kl_tol=1e-8),
            paths=False,
        )
        return optimiser, optimiser.run(start, max_steps=60)

    _, converged = run(None, approx)
    optimiser, result = run(af.FactorUpdater({held: 0.0}), converged)
    assert result.log_evidence == pytest.approx(converged.log_evidence, abs=1e-6)
    history = optimiser.ep_history[held]
    assert len(history.successes) == len(history.history)
    assert history.updates == []


def test_a_variable_with_a_delta_of_zero_is_not_convergence():
    x, y = graph.variables("x, y")
    messages = {x: NormalMessage(0.0, 1.0), y: NormalMessage(0.0, 1.0)}
    cavity = graph.MeanField({v: NormalMessage(0.0, 2.0) for v in messages})
    delta = graph.MeanField({x: 0.0, y: 1.0})
    last = graph.MeanField({v: NormalMessage(1.0, 3.0) for v in messages})
    new, status = graph.MeanField(messages).update_factor_mean_field(
        cavity, last, delta=delta
    )
    assert status.success and status.held
    assert new[x] == last[x]
