"""
The `invalid_projection` policies of the EP updaters (PyAutoFit#1823).
"""
import numpy as np
import pytest

import autofit as af
from autofit import graphical as graph
from autofit.graphical.expectation_propagation.factor_optimiser import (
    AbstractFactorOptimiser,
    ExactFactorFit,
)
from autofit.graphical.expectation_propagation.identity import ep_identity_from
from autofit.graphical.mean_field import MeanField
from autofit.graphical.utils import Status, StatusFlag
from autofit.messages.beta import BetaMessage
from autofit.messages.gamma import GammaMessage
from autofit.messages.normal import LogNormalMessage, NormalMessage
from autofit.messages.truncated_normal import TruncatedNormalMessage

MODES = ("revert", "flat", "damp")


def _truncated(mean, sigma):
    return TruncatedNormalMessage(mean, sigma, lower_limit=0.0, upper_limit=10.0)


def _uniform(mean, sigma):
    return af.UniformPrior(lower_limit=0.0, upper_limit=10.0).message(mean, sigma)


FAMILIES = pytest.mark.parametrize(
    "family",
    [NormalMessage, _truncated, LogNormalMessage, _uniform],
    ids=["normal", "truncated", "log-normal", "uniform"],
)


def _update(family, mode, tilted_sigma=1.2, delta=1.0, log_z=-3.0):
    """
    One update whose projection is wider than the cavity, N(1, 1), so that its
    quotient has a negative precision. The previous message is N(2, 1).
    """
    x = graph.Variable("x")
    cavity = MeanField({x: family(1.0, 1.0)})
    last = MeanField({x: family(2.0, 1.0)})
    tilted = MeanField({x: family(1.1, tilted_sigma)}, log_norm=log_z)
    new, status = tilted.update_factor_mean_field(
        cavity, last, delta=delta, invalid_projection=mode
    )
    return x, cavity, last, tilted, new, status


@FAMILIES
def test__revert_keeps_the_previous_message(family):
    x, _, last, _, new, status = _update(family, "revert")

    np.testing.assert_array_equal(
        new[x].natural_parameters(), last[x].natural_parameters()
    )
    assert not status.updated
    assert not status.changed[x]
    assert status.flag is StatusFlag.BAD_PROJECTION
    assert "previous message kept" in " ".join(status.messages)


@FAMILIES
def test__flat_carries_no_information(family):
    x, cavity, _, _, new, status = _update(family, "flat")

    assert new.is_valid
    assert type(new[x]) is type(cavity[x])
    # The posterior is the cavity
    np.testing.assert_allclose(
        (new[x] * cavity[x]).natural_parameters(),
        cavity[x].natural_parameters(),
        rtol=1e-11,
    )
    assert status.updated and status.changed[x]
    assert not status.success
    assert status.flag is StatusFlag.BAD_PROJECTION
    assert "replaced by a flat message" in " ".join(status.messages)


@FAMILIES
@pytest.mark.parametrize("mode", MODES)
def test__message_scale_integrates_to_the_tilted_evidence(family, mode):
    # s_a q_a integrates against the cavity to the evidence of the tilted fit
    x, cavity, _, tilted, new, _ = _update(family, mode)
    log_z = new.log_norm + new[x].log_normalisation(cavity[x])
    assert log_z == pytest.approx(tilted.log_norm, abs=1e-6)


@FAMILIES
def test__damp_halves_delta_until_valid(family):
    x, cavity, last, tilted, new, status = _update(family, "damp")

    # precision(q*) - precision(cavity) = 1.2^-2 - 1 = -0.31, against 1 for the last
    # message: (1 - delta) - 0.31 delta > 0 needs delta < 0.77
    expected, _ = tilted.update_factor_mean_field(cavity, last, delta=0.5)
    np.testing.assert_allclose(
        new[x].natural_parameters(), expected[x].natural_parameters()
    )
    assert new.is_valid
    assert status.updated and status.changed[x]
    assert not status.success
    assert status.flag is StatusFlag.BAD_PROJECTION
    assert "damped to delta=0.5" in " ".join(status.messages)


def test__damp_starts_from_the_updater_delta():
    # precision 0.2 - 0.8 * 0.94 < 0 at delta = 0.8, and 0.6 - 0.4 * 0.94 > 0 at 0.4
    x, cavity, last, tilted, new, status = _update(
        NormalMessage, "damp", tilted_sigma=4.0, delta=0.8
    )
    expected, _ = tilted.update_factor_mean_field(cavity, last, delta=0.4)
    np.testing.assert_allclose(
        new[x].natural_parameters(), expected[x].natural_parameters()
    )
    assert "damped to delta=0.4" in " ".join(status.messages)


def test__damp_reverts_after_the_last_halving():
    # The previous message is too flat for any damped update to be valid
    x = graph.Variable("x")
    cavity = MeanField({x: NormalMessage(1.0, 1.0)})
    last = MeanField({x: NormalMessage(2.0, 1e3)})
    tilted = MeanField({x: NormalMessage(1.1, 1.2)})
    new, status = tilted.update_factor_mean_field(
        cavity, last, invalid_projection="damp"
    )

    np.testing.assert_array_equal(
        new[x].natural_parameters(), last[x].natural_parameters()
    )
    assert not status.updated
    assert not status.changed[x]
    assert "previous message kept after 10 halvings" in " ".join(status.messages)
    assert "every parameter reverted" in status.messages[-1]


@pytest.mark.parametrize("mode", ["flat", "damp"])
def test__only_the_invalid_elements_of_an_array_are_replaced(mode):
    x, y = graph.variables("x, y")
    cavity = MeanField(
        {x: NormalMessage(np.zeros(3), np.ones(3)), y: NormalMessage(0.0, 1.0)}
    )
    last = MeanField(
        {x: NormalMessage(np.ones(3), np.ones(3)), y: NormalMessage(0.0, 1.0)}
    )
    tilted = MeanField(
        {
            x: NormalMessage(np.full(3, 0.5), np.array([0.5, 1.2, 0.6])),
            y: NormalMessage(0.2, 0.5),
        }
    )
    new, status = tilted.update_factor_mean_field(
        cavity, last, invalid_projection=mode
    )
    undamped = tilted / cavity

    assert new.is_valid
    np.testing.assert_array_equal(new[x].sigma[[0, 2]], undamped[x].sigma[[0, 2]])
    assert new[y].sigma == undamped[y].sigma
    precision = 0.0 if mode == "flat" else 0.5 + 0.5 * (1.2**-2 - 1.0)
    assert new[x].sigma[1] ** -2 == pytest.approx(precision, abs=1e-9)
    assert status.changed[x] and status.changed[y]


@pytest.mark.parametrize("mode", ["flat", "damp"])
def test__other_families(mode):
    for cavity, last, tilted in (
        (GammaMessage(3.0, 2.0), GammaMessage(2.0, 1.0), GammaMessage(2.5, 1.5)),
        (BetaMessage(3.0, 3.0), BetaMessage(2.0, 2.0), BetaMessage(1.5, 1.5)),
    ):
        x = graph.Variable("x")
        new, status = MeanField({x: tilted}).update_factor_mean_field(
            MeanField({x: cavity}), MeanField({x: last}), invalid_projection=mode
        )
        assert new.is_valid


def test__a_message_that_cannot_be_flat_reverts(monkeypatch):
    def no_power(self, other):
        raise NotImplementedError

    monkeypatch.setattr(NormalMessage, "__pow__", no_power)
    x, _, last, _, new, status = _update(NormalMessage, "flat")

    assert new[x].mean == last[x].mean and new[x].sigma == last[x].sigma
    assert not status.updated
    assert not status.changed[x]
    assert "cannot be made flat" in " ".join(status.messages)


@pytest.mark.parametrize("mode", MODES)
def test__valid_projection_does_not_depend_on_the_mode(mode):
    x, cavity, last, tilted, new, status = _update(
        NormalMessage, mode, tilted_sigma=0.5, delta=0.7
    )
    expected, _ = tilted.update_factor_mean_field(cavity, last, delta=0.7)

    assert new[x].mean == expected[x].mean and new[x].sigma == expected[x].sigma
    assert status.success and status.flag is StatusFlag.SUCCESS


class WideFit(AbstractFactorOptimiser):
    """A fit whose projection is always wider than the cavity."""

    log_z = -3.0

    def optimise(self, factor_approx, status=Status()):
        (x,) = factor_approx.variables
        natural = factor_approx.cavity_dist[x].natural_parameters()
        message = factor_approx.cavity_dist[x].from_natural_parameters(0.8 * natural)
        return MeanField({x: message}, log_norm=self.log_z), Status()


def _run(family, updater, n_factors=3):
    """EP on one variable with a prior and factors that `WideFit` cannot update."""
    x = graph.Variable("x")
    message = family(1.0, 1.0)
    factors = [
        graph.Factor(lambda x: 0.0, x, name=f"factor_{i}") for i in range(n_factors)
    ]
    prior = graph.Factor(lambda x: 0.0, x, name="prior")
    model_approx = graph.EPMeanField(
        graph.FactorGraph([prior, *factors]),
        {f: MeanField({x: message}) for f in (prior, *factors)},
    )
    optimiser = graph.EPOptimiser(
        model_approx.factor_graph,
        factor_optimisers={f: WideFit() for f in factors},
        default_optimiser=WideFit(),
        factor_order=factors,
        updater=updater,
        paths=False,
    )
    return x, message, optimiser, optimiser.run(model_approx, max_steps=3)


@FAMILIES
def test__run_with_every_likelihood_flat(family):
    x, prior, optimiser, result = _run(
        family, af.SimplerUpdater(invalid_projection="flat")
    )

    # Several flat messages multiply: the posterior is the prior, and each factor
    # contributes its own evidence
    np.testing.assert_allclose(
        result.mean_field[x].natural_parameters(),
        prior.natural_parameters(),
        rtol=1e-10,
    )
    assert result.log_evidence == pytest.approx(3 * WideFit.log_z, abs=1e-5)
    assert optimiser._stale_factor_warnings() == []


@FAMILIES
def test__run_with_revert_is_stale(family):
    _, _, optimiser, _ = _run(family, None)
    assert "never completed a single update" in optimiser._stale_factor_warnings()[0]


@pytest.mark.parametrize(
    "updater",
    [
        af.SimplerUpdater,
        lambda **kwargs: af.FactorUpdater({}, **kwargs),
        af.DynamicUpdater,
    ],
)
def test__updater_setting(updater):
    default = updater()
    assert default.invalid_projection == "revert"
    # The default's output folder keeps its name
    assert default.identity_from([]) == updater(
        invalid_projection="revert"
    ).identity_from([])
    assert not any("invalid" in s for s in default.identity_from([]))

    identities = {
        tuple(ep_identity_from([], {}, updater(invalid_projection=mode)))
        for mode in MODES
    }
    assert len(identities) == 3

    with pytest.raises(ValueError):
        updater(invalid_projection="ignore")


@pytest.mark.parametrize("mode", MODES)
def test__dynamic_updater(mode):
    _, _, _, result = _run(
        NormalMessage, af.DynamicUpdater(delta=1.0, invalid_projection=mode)
    )
    assert result.mean_field.is_valid
    assert np.isfinite(result.log_evidence)


def test__default_identity_is_unchanged():
    assert af.SimplerUpdater(0.5).identity_from([]) == ["SimplerUpdater", "0.5"]
    assert af.FactorUpdater({}).identity_from([1]) == ["FactorUpdater", "1.0"]


@pytest.mark.parametrize("delta", [0.99, 1.0])
def test__flat_batch_keeps_the_message_of_the_other_data(delta):
    """
    A batch refits only its share of a factor's message to a global variable, so
    only that share is made flat, with or without damping.
    """
    n, batch = 10, [0, 1]
    obs = graph.Plate(name="obs")
    a, y = graph.Variable("a"), graph.Variable("y", obs)
    factors = [
        graph.Factor(lambda a, y: -0.5 * np.sum((y - a) ** 2), a, y, name="likelihood"),
        graph.Factor(lambda a, y: 0.0 * np.sum(y) * a, a, y, name="other"),
    ]
    unit = NormalMessage(np.zeros(n), np.ones(n))
    approx = graph.EPMeanField(
        graph.FactorGraph(factors),
        {
            factors[0]: graph.MeanField({a: NormalMessage(2.0, 0.1), y: unit}),
            factors[1]: graph.MeanField({a: NormalMessage(2.0, 0.03), y: unit}),
        },
    )
    subset = approx[{obs: batch}]
    factor = subset.factor_subset_factor[factors[0]]
    factor_approx = subset.factor_approximation(factors[0])
    # Wider than the cavity in `a`, so the new message is not valid
    tilted = graph.MeanField(
        {
            v: m.from_natural_parameters(m.natural_parameters() * (0.05 if v is a else 1.5))
            for v, m in factor_approx.cavity_dist.items()
        }
    )
    new, status = subset.project_mean_field(
        tilted, factor_approx, delta=delta, invalid_projection="flat"
    )

    assert status.flag is StatusFlag.BAD_PROJECTION
    precision = new.factor_mean_field[factor][a].sigma ** -2
    # The other eight of the ten data
    assert precision == pytest.approx(80.0, rel=1e-3)


def test__dynamic_flat_run_is_exact_for_a_conjugate_model():
    x = graph.Variable("x")
    likelihood = NormalMessage(3.0, 1 / np.sqrt(10.0)).as_factor(x, name="likelihood")
    prior = NormalMessage(0.0, 3.0).as_factor(x, name="prior")
    approx = graph.EPMeanField.from_approx_dists(
        likelihood * prior, {x: NormalMessage(0.0, 3.0)}
    )
    result = graph.EPOptimiser(
        approx.factor_graph,
        default_optimiser=ExactFactorFit(),
        updater=af.DynamicUpdater(invalid_projection="flat"),
        paths=False,
    ).run(approx, max_steps=5)

    precision = 10.0 + 1 / 9.0
    assert result.mean_field[x].mean == pytest.approx(30.0 / precision)
    assert result.mean_field[x].sigma == pytest.approx(precision**-0.5)
