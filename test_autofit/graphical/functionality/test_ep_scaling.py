"""
``EPMeanField`` looks up the messages on a variable in an index, and an EP run
brings its marginals, evidence and KL divergence up to date from what an update
changed (PyAutoFit#1823). Neither may change a result: the comparisons here are
exact, against products and sums over the whole graph. Only the messages on a variable
with more than `MAX_DIRECT_MESSAGES` of them are added up in another order, so there the
last digits differ.
"""
import copy
import csv
import functools
import operator
import pickle

import numpy as np
import pytest

import autofit as af
from autofit import graphical as graph
from autofit.graphical.expectation_propagation.factor_messages import (
    MAX_DIRECT_MESSAGES,
    ChangedEvidenceTerms,
    FactorMessages,
    MessageSums,
    PersistentVector,
    SumTree,
)
from autofit.graphical.expectation_propagation.factor_optimiser import (
    AbstractFactorOptimiser,
)
from autofit.graphical.expectation_propagation.history import EPHistory
from autofit.graphical.expectation_propagation.optimiser import DynamicUpdater
from autofit.graphical.factor_graphs import graph as graph_module
from autofit.messages.abstract import AbstractMessage
from autofit.messages.fixed import FixedMessage
from autofit.messages.gamma import GammaMessage
from autofit.messages.normal import NormalMessage


def difference(t, m):
    return -0.5 * (t - m) ** 2


def total(x, y, z):
    return -0.5 * (x + y - z - 1.0) ** 2


def double(x):
    return 2 * x


class LinkOptimiser(AbstractFactorOptimiser):
    """
    The exact update of a ``difference`` factor, and of a factor that is a message.
    """

    def optimise(self, factor_approx, status=graph.Status()):
        if len(factor_approx.factor.args) == 1:
            return self.exact_fit(factor_approx, status)
        a, b = factor_approx.factor.args
        cavity_a, cavity_b = factor_approx.cavity_dist[a], factor_approx.cavity_dist[b]
        va, vb = cavity_a.sigma ** 2, cavity_b.sigma ** 2
        s = va + vb + 1.0
        shift = cavity_b.mean - cavity_a.mean
        return (
            graph.MeanField(
                {
                    a: NormalMessage(
                        cavity_a.mean + va * shift / s, np.sqrt(va - va ** 2 / s)
                    ),
                    b: NormalMessage(
                        cavity_b.mean - vb * shift / s, np.sqrt(vb - vb ** 2 / s)
                    ),
                },
                log_norm=-0.5 * (np.log(2 * np.pi * s) + shift ** 2 / s),
            ),
            status,
        )


def make_star(n=6):
    """``n`` leaves, each with a likelihood, tied to one population variable."""
    rng = np.random.default_rng(1)
    mu = graph.Variable("mu")
    thetas = [graph.Variable(f"theta_{i}") for i in range(n)]
    factors = [
        NormalMessage(rng.normal(3.0, 1.4), 1.0).as_factor(t, name=f"like_{t.name}")
        for t in thetas
    ]
    factors += [graph.Factor(difference, t, mu, name=f"pop_{t.name}") for t in thetas]
    factors.append(NormalMessage(0.0, 10.0).as_factor(mu, name="prior_mu"))
    return graph.EPMeanField.from_approx_dists(
        graph.FactorGraph(factors),
        {v: NormalMessage(0.1, 10.0) for v in (mu, *thetas)},
    )


def make_chain():
    a, b, c, d = graph.variables("a, b, c, d")
    factors = [graph.Factor(difference, *pair) for pair in ((a, b), (b, c), (c, d))]
    factors.append(NormalMessage(1.0, 2.0).as_factor(a, name="start"))
    return graph.EPMeanField.from_approx_dists(
        graph.FactorGraph(factors),
        {v: NormalMessage(0.3 * i, 1.0 + i) for i, v in enumerate((a, b, c, d))},
    )


def make_deterministic_and_fixed():
    plate = graph.Plate(name="obs")
    x, y, z = (graph.Variable(name, plate) for name in "xyz")
    data = graph.Variable("data", plate)
    factors = [
        graph.Factor(double, x, factor_out=y, name="double"),
        graph.Factor(total, y, z, data, name="total"),
        NormalMessage(np.zeros(3), np.ones(3)).as_factor(x, name="prior_x"),
        NormalMessage(np.zeros(3), np.ones(3)).as_factor(z, name="prior_z"),
    ]
    dists = {
        v: NormalMessage(np.arange(3.0) + i, np.full(3, 1.7))
        for i, v in enumerate((x, y, z))
    }
    dists[data] = FixedMessage(np.arange(3.0))
    return graph.EPMeanField.from_approx_dists(graph.FactorGraph(factors), dists)


class Analysis(af.Analysis):
    def __init__(self, value):
        super().__init__(use_jax=False)
        self.value = value

    def log_likelihood_function(self, instance):
        return -0.5 * (instance.centre - self.value) ** 2


def make_hierarchical_model():
    centres = [af.GaussianPrior(mean=2.0, sigma=5.0) for _ in range(3)]
    hierarchical = graph.HierarchicalFactor(
        af.GaussianPrior,
        mean=af.GaussianPrior(mean=1.0, sigma=5.0),
        sigma=af.TruncatedGaussianPrior(
            mean=2.0, sigma=1.0, lower_limit=0.0, upper_limit=np.inf
        ),
    )
    factors = []
    for i, centre in enumerate(centres):
        model = af.Model(af.ex.Gaussian, centre=centre, normalization=1.0, sigma=1.0)
        factors.append(graph.AnalysisFactor(model, analysis=Analysis(float(i))))
        hierarchical.add_drawn_variable(centre)
    return graph.FactorGraphModel(*factors, hierarchical, include_prior_factors=True)


def make_declarative():
    return make_hierarchical_model().mean_field_approximation()


GRAPHS = [make_star, make_chain, make_deterministic_and_fixed, make_declarative]


def assert_same_message(a, b):
    assert type(a) is type(b)
    assert np.array_equal(a.natural_parameters(), b.natural_parameters())
    assert np.array_equal(a.log_norm, b.log_norm)
    assert a.id == b.id


def assert_same_mean_field(a, b):
    assert list(a.keys()) == list(b.keys())
    for variable in a.keys():
        assert_same_message(a[variable], b[variable])


def reference_cavity(approx, factor):
    """The cavity as it was computed: a product with every other factor."""
    others = approx.factor_mean_field
    factor_dist = others.pop(factor)
    return graph.MeanField({v: 1.0 for v in factor_dist.all_variables}).prod(
        *others.values()
    )


def reference_mean_field(approx):
    return graph.MeanField({v: 1.0 for v in approx.all_variables}).prod(
        *approx.factor_mean_field.values()
    )


def reference_log_evidence(approx):
    return sum(np.sum(m.log_norm) for m in approx.factor_mean_field.values()) + sum(
        np.sum(AbstractMessage.log_normalisation(*messages))
        for messages in approx.variable_messages.values()
    )


@pytest.mark.parametrize("make", GRAPHS)
def test_cavities_and_mean_field_match_products_over_the_graph(make):
    approx = make()
    for factor in approx.factor_graph.factors:
        factor_approx = approx.factor_approximation(factor)
        cavity = reference_cavity(approx, factor)

        assert_same_mean_field(factor_approx.cavity_dist, cavity)
        assert_same_mean_field(
            factor_approx.model_dist,
            approx.factor_mean_field[factor].prod(cavity, default=factor),
        )
    assert_same_mean_field(approx.mean_field, reference_mean_field(approx))
    assert approx.log_evidence == reference_log_evidence(approx)
    assert approx.tracked_log_evidence == approx.log_evidence


def test_variable_with_a_single_factor_has_no_cavity():
    x, y, z = graph.variables("x, y, z")
    factor = graph.Factor(total, x, y, z)
    approx = graph.EPMeanField.from_approx_dists(
        graph.FactorGraph([factor, NormalMessage(0.0, 1.0).as_factor(x)]),
        {v: NormalMessage(0.0, 2.0) for v in (x, y, z)},
    )
    cavity = approx.factor_approximation(factor).cavity_dist
    assert set(cavity.keys()) == {x}


def test_messages_are_found_by_equality_of_the_factor():
    """
    Each ``.graph`` builds new ``PriorFactor`` objects, so an index keyed by
    ``id()`` would not find their messages.
    """
    model = make_hierarchical_model()
    approx = model.mean_field_approximation()
    rebuilt = model.graph
    assert any(
        a is not b for a, b in zip(rebuilt.factors, approx.factor_graph.factors)
    )
    for factor in rebuilt.factors:
        assert_same_mean_field(
            approx.factor_approximation(factor).cavity_dist,
            reference_cavity(approx, factor),
        )


def updated(approx, factor, mean=0.7):
    """The approximation after an update of one factor's messages."""
    new_dist = graph.MeanField(
        {
            v: NormalMessage(mean, 0.9) if np.shape(m) == () else m
            for v, m in approx.factor_mean_field[factor].items()
        }
    )
    factor_approx = approx.factor_approximation(factor)
    projection = graph.FactorApproximation(
        factor, factor_approx.cavity_dist, new_dist, factor_approx.model_dist
    )
    return approx.project_factor_approx(projection)[0]


def test_an_update_leaves_earlier_versions_alone():
    approx = make_star()
    before = {f: dict(m) for f, m in approx.factor_mean_field.items()}
    evidence = approx.tracked_log_evidence

    versions = [approx]
    for factor in approx.factor_graph.factors:
        versions.append(updated(versions[-1], factor))

    assert approx.tracked_log_evidence == evidence == reference_log_evidence(approx)
    assert {f: dict(m) for f, m in approx.factor_mean_field.items()} == before
    # Out of order, so each is brought up to date from a version it is not next to.
    for version in versions[::3] + versions[::-2]:
        assert version.tracked_log_evidence == reference_log_evidence(version)
        assert_same_mean_field(version.mean_field, reference_mean_field(version))


def test_update_factor_mean_field_in_place():
    approx = make_star()
    factor = approx.factor_graph.factors[0]
    evidence = approx.tracked_log_evidence
    child = updated(approx, approx.factor_graph.factors[1])

    (variable,) = approx.factor_mean_field[factor].keys()
    approx.update_factor_mean_field(
        factor, graph.MeanField({variable: NormalMessage(5.0, 0.1)}, log_norm=0.5)
    )

    assert approx.factor_mean_field[factor][variable].mean == 5.0
    assert approx.tracked_log_evidence == reference_log_evidence(approx) != evidence
    assert_same_mean_field(approx.mean_field, reference_mean_field(approx))
    assert child.factor_mean_field[factor][variable].mean != 5.0


def test_update_factor_mean_field_at_an_index():
    approx = make_deterministic_and_fixed()
    prior_x = approx.factor_graph.factors[2]
    total_factor = approx.factor_graph.factors[1]
    (x,) = prior_x.variables
    (data,) = [v for v in total_factor.variables if v.name == "data"]
    (plate,) = x.plates
    evidence = approx.tracked_log_evidence
    assert list(approx.fixed_values[data]) == [0.0, 1.0, 2.0]

    approx.update_factor_mean_field(
        prior_x,
        graph.MeanField({x: NormalMessage(np.array([9.0]), np.array([0.1]))}),
        {plate: [1]},
    )
    assert list(approx.factor_mean_field[prior_x][x].mean) == [0.0, 9.0, 2.0]
    assert approx.tracked_log_evidence == reference_log_evidence(approx) != evidence

    approx.update_factor_mean_field(
        total_factor,
        graph.MeanField({data: FixedMessage(np.array([7.0]))}),
        {plate: [0]},
    )
    assert list(approx.fixed_values[data]) == [7.0, 1.0, 2.0]


def test_a_mean_field_with_other_variables_rebuilds_the_index():
    approx = make_star()
    factor = next(f for f in approx.factor_graph.factors if f.name == "pop_theta_0")
    approx.tracked_log_evidence
    theta = next(v for v in factor.variables if v.name == "theta_0")

    new = approx.project_factor_approx(
        graph.FactorApproximation(
            factor,
            graph.MeanField({}),
            graph.MeanField({theta: NormalMessage(0.0, 1.0)}),
            graph.MeanField({}),
        )
    )[0]
    assert list(new.factor_mean_field) == list(approx.factor_mean_field)
    assert_same_mean_field(new.mean_field, reference_mean_field(new))
    assert new.tracked_log_evidence == reference_log_evidence(new)


def test_subset_and_merge():
    approx = make_deterministic_and_fixed()
    prior_x = approx.factor_graph.factors[2]
    (x,) = prior_x.variables
    (plate,) = x.plates
    index = {plate: [0, 2]}
    subset = approx[index]
    subset_factor = subset.factor_subset_factor[prior_x]

    factor_approx = subset.factor_approximation(prior_x)
    assert_same_mean_field(
        factor_approx.cavity_dist, reference_cavity(subset, subset_factor)
    )
    new_subset, _ = subset.project_mean_field(factor_approx.model_dist, factor_approx)
    merged = approx.merge(index, new_subset)
    assert list(merged.factor_mean_field[prior_x][x].mean) == pytest.approx(
        [0.0, 1.0, 2.0]
    )
    assert merged.tracked_log_evidence == reference_log_evidence(merged)


UPDATERS = {
    "undamped": None,
    "damped": lambda: af.SimplerUpdater(delta=0.5),
    "dynamic": lambda: af.graphical.expectation_propagation.optimiser.DynamicUpdater(),
}


def run(approx, updater=None, max_steps=5, optimiser=None, **kwargs):
    optimiser = graph.EPOptimiser(
        approx.factor_graph,
        default_optimiser=optimiser or LinkOptimiser(),
        updater=updater,
        paths=False,
        ep_history=EPHistory(kl_tol=None),
        **kwargs,
    )
    return optimiser, optimiser.run(approx, max_steps=max_steps)


@pytest.mark.parametrize("updater", UPDATERS)
@pytest.mark.parametrize("make", [make_star, make_declarative])
def test_history_and_diagnostics_of_a_run(make, updater, tmp_path):
    """
    What a run records equals what the versions of the approximation give when
    each is evaluated on its own, over the whole graph.
    """
    approx = make()
    if make is make_declarative:
        np.random.seed(0)
        optimiser = graph.LaplaceOptimiser()
    else:
        optimiser = LinkOptimiser()
    make_updater = UPDATERS[updater]
    opt, _ = run(
        approx, updater=make_updater and make_updater(), max_steps=3, optimiser=optimiser
    )
    history, diagnostics = opt.ep_history, opt.diagnostics

    full = history.full_history()
    assert len(full) == 3 * len(approx.factor_graph.factors)
    mean_fields = [reference_mean_field(version) for _, version, _ in full]
    evidences = [reference_log_evidence(version) for _, version, _ in full]
    n = len(history.history)

    rows = diagnostics.factor_rows
    assert [row["log_evidence"] for row in rows] == evidences == history.evidences()
    assert [row["kl_divergence"] for row in rows[1:]] == [
        float(b.kl(a)) for a, b in zip(mean_fields, mean_fields[1:])
    ]
    between_sweeps = [b.kl(a) for a, b in zip(mean_fields, mean_fields[n:])]
    assert history.kl_divergences() == between_sweeps
    # An update in place would alias the versions and give zero from sweep 2 on.
    assert max(between_sweeps[:n]) > 0
    assert len(set(map(float, evidences))) > n

    for _, factor_history in history.items():
        updates = [reference_mean_field(version) for version in factor_history.updates]
        expected = updates[-1].kl(updates[-2]) if len(updates) > 1 else float("inf")
        assert factor_history.kl_divergence() == expected

    expected_rows = [
        {
            "step": step,
            "factor": factor.name,
            "variable": variable.name,
            "mean": float(message.mean),
            "std": float(np.sqrt(message.variance)),
        }
        for step, ((factor, _, _), mean_field) in enumerate(zip(full, mean_fields))
        for variable, message in mean_field.items()
    ]
    assert diagnostics.variable_rows == expected_rows
    diagnostics.write(tmp_path)
    with open(tmp_path / "mean_field_history.csv", newline="") as f:
        assert list(csv.DictReader(f)) == [
            {k: str(v) for k, v in row.items()} for row in expected_rows
        ]


def test_a_run_does_not_change_the_approximation_it_starts_from():
    approx = make_star()
    before = reference_mean_field(approx)
    run(approx, max_steps=2)
    assert_same_mean_field(reference_mean_field(approx), before)


def test_collapse_check_reads_changes_as_it_read_rows():
    opt, _ = run(make_star(), max_steps=4)
    diagnostics = opt.diagnostics
    n_all = sum(map(len, diagnostics.variable_history.values()))
    n_changes = sum(map(len, diagnostics.variable_updates.values()))
    assert n_changes < n_all / 3

    kwargs = dict(std_floor=0.3, monotone_steps=2, shrink_factor=0.9)
    from_changes = graph.check_sigma_collapse(diagnostics, **kwargs)
    diagnostics.variable_rows = diagnostics.variable_rows
    assert from_changes == graph.check_sigma_collapse(diagnostics, **kwargs)
    assert from_changes


def test_versions_survive_pickle_and_copy():
    opt, result = run(make_star(), max_steps=2)
    for other in (pickle.loads(pickle.dumps(result)), result.copy(), copy.copy(result)):
        assert other.log_evidence == result.log_evidence
        assert other.tracked_log_evidence == result.log_evidence
    history = pickle.loads(pickle.dumps(opt.ep_history))
    assert history.kl_divergences() == opt.ep_history.kl_divergences()


@pytest.mark.parametrize("make_n", [50, 200])
def test_an_update_multiplies_only_the_messages_it_touches(make_n, monkeypatch):
    """
    One sweep over the likelihood of every leaf costs the same per update at any
    number of leaves. Counted, not timed.
    """
    approx = make_star(make_n)
    leaves = approx.factor_graph.factors[:make_n]
    counts = {"product": 0}
    multiply = AbstractMessage.__mul__

    def counting(self, other):
        counts["product"] += 1
        return multiply(self, other)

    monkeypatch.setattr(AbstractMessage, "__mul__", counting)
    diagnostics, history = graph.EPDiagnostics(), EPHistory()
    diagnostics.snapshot(leaves[0], approx, graph.Status())
    counts["product"] = 0
    for sweep in range(2):
        for factor in leaves:
            approx = updated(approx, factor, mean=sweep)
            diagnostics.snapshot(factor, approx, graph.Status())
            history(factor, approx, graph.Status())
    assert counts["product"] / (2 * make_n) < 10


@pytest.mark.parametrize("n", [1, 31, 32, 33, 1024, 1025, 40000])
def test_persistent_vector(n):
    vector = PersistentVector(range(n))
    assert len(vector) == n and list(vector) == list(range(n))
    indices = sorted({0, n // 2, n - 1})
    new = vector
    for i in indices:
        new = new.set(i, -1)
    assert [new[i] for i in indices] == [-1] * len(indices)
    assert [vector[i] for i in indices] == indices
    assert list(new.diff(vector)) == indices
    assert list(vector.diff(vector)) == []


def test_versions_share_their_messages():
    """
    A history keeps every version, so what one holds of its own may not grow with
    the graph. A copy of the dictionary alone is 100 kB for 2001 factors.
    """
    import tracemalloc

    x = [graph.Variable(f"x_{i}") for i in range(2000)]
    factors = [NormalMessage(0.0, 1.0).as_factor(v, name=v.name) for v in x]
    approx = graph.EPMeanField.from_approx_dists(
        graph.FactorGraph(factors), {v: NormalMessage(0.0, 2.0) for v in x}
    )
    approx.tracked_log_evidence
    new_dists = [graph.MeanField({v: NormalMessage(1.0, 1.0)}) for v in x[:100]]
    history = EPHistory(kl_tol=None)
    projections = [
        graph.FactorApproximation(f, graph.MeanField({}), new, graph.MeanField({}))
        for f, new in zip(factors, new_dists)
    ]
    tracemalloc.start()
    try:
        for projection in projections:
            approx, _ = approx.project_factor_approx(projection)
            approx.tracked_log_evidence
            history(projection.factor, approx, graph.Status())
        size, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert size / len(projections) < 10_000


def test_dynamic_updater_updates_every_variable():
    """
    ``DynamicUpdater()`` gives the variables in the fewest factors a delta of
    exactly one, and their updates have to be accepted.
    """
    approx = make_star()
    opt, result = run(approx, updater=UPDATERS["dynamic"](), max_steps=40)
    _, undamped = run(approx, max_steps=40)

    assert {row["flag"] for row in opt.diagnostics.factor_rows} == {"SUCCESS"}
    for variable, message in undamped.mean_field.items():
        assert result.mean_field[variable].mean == pytest.approx(message.mean, rel=1e-4)
        assert result.mean_field[variable].sigma == pytest.approx(message.sigma, rel=1e-4)


def test_diagnostics_compare_with_the_version_of_the_last_step():
    """
    A callback that changes the approximation in place after an update does not
    change what the next update is compared with.
    """
    approx = make_star(3)
    prior = approx.factor_graph.factors[-1]
    (mu,) = prior.args
    edited = graph.MeanField({mu: NormalMessage(50.0, 0.5)})
    seen = []

    def edit(factor, model_approx, status):
        seen.append(reference_mean_field(model_approx))
        if len(seen) == 2:
            model_approx.update_factor_mean_field(prior, edited)

    optimiser = graph.EPOptimiser(
        approx.factor_graph,
        default_optimiser=LinkOptimiser(),
        ep_history=EPHistory(callbacks=(edit,), kl_tol=None),
        paths=False,
    )
    optimiser.run(approx, max_steps=2)

    kl = [row["kl_divergence"] for row in optimiser.diagnostics.factor_rows]
    assert kl[1:] == [float(b.kl(a)) for a, b in zip(seen, seen[1:])]


def test_evidence_after_a_term_raises_or_is_not_finite():
    """
    The running sum starts afresh after an exception, and never gives a total that is
    not finite.
    """
    from autofit.graphical.expectation_propagation.factor_messages import (
        PersistentVector,
        RunningSum,
    )

    def term(value):
        if value is None:
            raise ValueError
        return value

    running = RunningSum()
    values = PersistentVector([1.0, 2.0, 3.0])
    assert running((values,), term) == 6.0
    with pytest.raises(ValueError):
        running((values.set(0, 5.0).set(2, None),), term)
    assert running((values.set(1, 7.0),), term) == 11.0
    assert running((values.set(1, np.float32(7.0)),), term) is None

    approx = make_star(3)
    factor = approx.factor_graph.factors[0]
    mean_field = approx.factor_mean_field[factor].copy()
    mean_field.log_norm = np.inf
    messages = approx._factor_mean_field.replaced(factor, mean_field)
    assert np.isnan(messages.log_evidence())


@pytest.mark.parametrize("n", [2, 7, 8, 9, 64, 65, 1000])
def test_sum_tree(n):
    items = [np.array([float(i), 1.0]) for i in range(n)]
    tree = SumTree(items)
    assert list(tree.total) == [n * (n - 1) / 2, n]

    index = n // 2
    new = tree.set(index, np.array([0.5, 3.0]))
    assert list(new.total) == [n * (n - 1) / 2 - index + 0.5, n + 2]
    assert list(tree.total) == [n * (n - 1) / 2, n]
    for i in {0, index, n - 1}:
        without = [n * (n - 1) / 2 - i, n - 1]
        assert list(tree.total_without(i)) == without
    assert list(new.total_without(index)) == [n * (n - 1) / 2 - index, n - 1]


def test_sum_tree_does_not_lose_the_digits_of_small_items():
    tree = SumTree([np.float64(0.1)] * 50).set(20, np.float64(1e16))
    assert tree.total_without(20) == pytest.approx(4.9, rel=1e-14)


def make_hub(message, n=MAX_DIRECT_MESSAGES + 20):
    """
    ``n`` factors on one variable, each with a message of the kind of ``message``.
    """
    rng = np.random.default_rng(3)
    v = graph.Variable("v")
    dist = message ** (1 / n)
    # Factors of one function on one variable are equal
    factors = [
        graph.Factor(lambda x, i=i: x + i, v, name=f"f_{i}") for i in range(n)
    ]
    approx = graph.EPMeanField.from_approx_dists(graph.FactorGraph(factors), {v: dist})
    for factor in factors:
        new = dist ** rng.uniform(0.2, 2.0)
        approx.update_factor_mean_field(factor, graph.MeanField({v: new}))
    return approx, v


HUB_MESSAGES = {
    "normal": lambda: NormalMessage(1.0, 2.0),
    "array": lambda: NormalMessage(np.array([1.0, -3.0, 0.0]), np.array([0.1, 2.0, 30.0])),
    "truncated": lambda: af.TruncatedGaussianPrior(
        mean=1.0, sigma=2.0, lower_limit=0.0, upper_limit=np.inf
    ).message,
    "uniform": lambda: af.UniformPrior(2.0, 5.0).message,
    "gamma": lambda: GammaMessage(500.0, 200.0),
}


def assert_close_message(a, b, rtol=1e-12):
    assert type(a) is type(b)
    assert a.id == b.id
    assert a._support_kwargs == b._support_kwargs
    np.testing.assert_allclose(a.mean, b.mean, rtol=rtol, atol=1e-12)
    np.testing.assert_allclose(a.variance, b.variance, rtol=rtol)
    assert getattr(a, "log_norm", 0.0) == getattr(b, "log_norm", 0.0)


@pytest.mark.parametrize("name", HUB_MESSAGES)
def test_variable_shared_by_many_factors(name):
    """
    Its cavities, marginal and evidence are those of the direct products to rounding,
    also after updates.
    """
    approx, v = make_hub(HUB_MESSAGES[name]())
    messages = approx._factor_mean_field
    assert isinstance(messages._sums_of(v)[0], MessageSums)

    for factor in approx.factor_graph.factors[::9]:
        assert_close_message(
            approx.factor_approximation(factor).cavity_dist[v],
            reference_cavity(approx, factor)[v],
        )
        new = graph.MeanField({v: approx.factor_mean_field[factor][v] ** 1.3})
        approx, _ = approx.project_factor_approx(
            graph.FactorApproximation(factor, new, new, new)
        )
        (marginal,) = approx._factor_mean_field.marginals
        assert_close_message(marginal, reference_mean_field(approx)[v])
        assert approx.tracked_log_evidence == pytest.approx(
            reference_log_evidence(approx), rel=1e-11
        )


def test_few_messages_are_multiplied_as_before():
    """
    So a fit with up to `MAX_DIRECT_MESSAGES` factors on every variable does not change.
    """
    for n, has_sums in ((MAX_DIRECT_MESSAGES, False), (MAX_DIRECT_MESSAGES + 1, True)):
        approx, v = make_hub(NormalMessage(1.0, 2.0), n=n)
        assert (approx._factor_mean_field._sums_of(v)[0] is not None) == has_sums


def test_messages_of_different_kinds_are_multiplied_directly():
    approx, v = make_hub(HUB_MESSAGES["truncated"]())
    approx._factor_mean_field.marginals
    first, second = approx.factor_graph.factors[:2]
    wider = af.TruncatedGaussianPrior(
        mean=1.0, sigma=2.0, lower_limit=-1.0, upper_limit=np.inf
    ).message
    approx.update_factor_mean_field(first, graph.MeanField({v: wider}))
    assert approx._factor_mean_field._sums_of(v)[0] is None
    assert_same_mean_field(
        approx.factor_approximation(second).cavity_dist,
        reference_cavity(approx, second),
    )
    assert approx.tracked_log_evidence == reference_log_evidence(approx)


def test_run_with_a_shared_variable_against_the_exact_posterior():
    """
    The updates are exact, so EP on this star, which has no loops, is too.
    """
    n = 200
    _, result = run(make_star(n), max_steps=4)
    mean_field = result.mean_field
    rng = np.random.default_rng(1)  # as in `make_star`
    data = np.array([rng.normal(3.0, 1.4) for _ in range(n)])
    precision = n / 2.0 + 0.01
    mu = next(v for v in mean_field.keys() if v.name == "mu")
    assert mean_field[mu].mean == pytest.approx(data.sum() / 2.0 / precision, rel=1e-10)
    assert mean_field[mu].sigma == pytest.approx(precision ** -0.5, rel=1e-10)
    assert result.tracked_log_evidence == pytest.approx(result.log_evidence, rel=1e-12)


class NoEvidence(LinkOptimiser):
    """An optimiser that estimates no evidence, as an MCMC search."""

    def optimise(self, factor_approx, status=graph.Status()):
        dist, status = super().optimise(factor_approx, status)
        return graph.MeanField(dict(dist.items()), log_norm=np.nan), status


@pytest.mark.parametrize(
    "updater, optimiser",
    [(None, LinkOptimiser), ("dynamic", LinkOptimiser), (None, NoEvidence)],
    ids=["simple", "dynamic", "no-evidence"],
)
def test_cost_of_an_update_does_not_grow_with_the_graph(updater, optimiser):
    """
    The function calls per update of every kind of factor on a star, counted by the
    profiler once every factor has been updated.
    """
    import cProfile
    import pstats

    def calls(n):
        approx = make_star(n)
        opt, approx = run(
            approx,
            updater=updater and UPDATERS[updater](),
            optimiser=optimiser(),
            max_steps=1,
        )
        total = {}
        for factor in (approx.factor_graph.factors[i] for i in (3, n + 3, -1)):
            profile = cProfile.Profile()
            profile.enable()
            factor_approx = approx.factor_approximation(factor)
            new_dist, status = opt.factor_step(factor_approx, optimiser(), approx)
            approx, status = opt.updater.update_model_approx(
                new_dist, factor_approx, approx, status
            )
            opt.diagnostics.snapshot(factor, approx, status)
            opt.ep_history(factor, approx, status)
            profile.disable()
            total[factor.name[:3]] = pstats.Stats(profile).total_calls
        return total

    few, many = calls(150), calls(1000)
    for name in few:
        assert many[name] < 1.5 * few[name], (name, few, many)


def test_nonfinite_terms_of_a_run_are_all_recorded(caplog):
    approx = make_star(40)
    opt, result = run(approx, optimiser=NoEvidence(), max_steps=2)
    recorded = opt.diagnostics.evidence_nonfinite
    assert set(recorded) == set(result.nonfinite_evidence_terms)
    # Each from the step of its first update
    names = [f"factor '{f.name}' log_norm" for f in approx.factor_graph.factors]
    assert recorded == {name: (step, "nan") for step, name in enumerate(names)}
    warnings = [r for r in caplog.records if "log evidence is non-finite" in r.message]
    assert len(warnings) == 1


@pytest.mark.parametrize("n", [8, 10, 15, 50, 200])
def test_order_of_the_variables_of_a_graph(n):
    """
    The order of the variables sets that of sums and output rows. That of a set depends on
    how it is made, so it has to be the pairwise union, for any ids of the variables.
    """
    for _ in range(20):
        graph.Variable("shifts the ids")
        factor_graph = make_star(n).factor_graph
        expected = functools.reduce(
            frozenset.union, (factor.all_variables for factor in factor_graph.factors)
        )
        assert list(factor_graph.all_variables) == list(expected)


def test_variables_of_a_graph_with_very_many_factors(monkeypatch):
    factor_graph = make_star(50).factor_graph
    expected = {v for factor in factor_graph.factors for v in factor.all_variables}

    monkeypatch.setattr(graph_module, "MAX_PAIRWISE_UNION", 10)
    assert factor_graph.all_variables == expected
    assert graph.FactorGraph([]).all_variables == frozenset()


def test_messages_of_different_shapes_on_a_hub():
    approx, v = make_hub(HUB_MESSAGES["array"]())
    approx._factor_mean_field.marginals
    factors = approx.factor_graph.factors
    approx.update_factor_mean_field(
        factors[3], graph.MeanField({v: NormalMessage(np.zeros(1), np.full(1, 4.0))})
    )
    assert approx._factor_mean_field._sums_of(v)[0] is None
    for factor in (factors[0], factors[3]):
        messages = approx.factor_mean_field
        expected = functools.reduce(
            operator.mul, (messages[f][v] for f in factors if f != factor)
        )
        cavity = approx.factor_approximation(factor).cavity_dist[v]
        np.testing.assert_allclose(cavity.mean, expected.mean, rtol=1e-12)
        np.testing.assert_allclose(cavity.sigma, expected.sigma, rtol=1e-12)


def test_evidence_that_becomes_finite_again():
    approx = make_star(5)
    factor = approx.factor_graph.factors[1]
    dist = approx.factor_mean_field[factor]
    expected = approx.tracked_log_evidence

    def with_log_norm(version, log_norm):
        new = graph.MeanField(dict(dist), log_norm=log_norm)
        return version._factor_mean_field.replaced(factor, new)

    broken = copy.copy(approx)
    broken._factor_mean_field = with_log_norm(approx, np.nan)
    assert np.isnan(broken.tracked_log_evidence)
    mended = copy.copy(approx)
    mended._factor_mean_field = with_log_norm(broken, dist.log_norm)
    assert mended.tracked_log_evidence == expected


def test_nonfinite_terms_after_an_error(monkeypatch):
    """
    A scan that fails is followed by one of all terms, so no term is lost.
    """
    messages = make_star(5)._factor_mean_field
    changed = ChangedEvidenceTerms()
    changed(messages)
    assert changed(messages) == ({}, {})

    def fail(self):
        raise ValueError

    with monkeypatch.context() as patch, pytest.raises(ValueError):
        patch.setattr(FactorMessages, "variable_evidences", property(fail))
        changed(messages)

    assert len(changed(messages)[1]) == len(messages)


def test_dynamic_updater_needs_a_message_on_every_variable():
    approx = make_star(3)
    factor = approx.factor_graph.factors[0]
    approx._factor_mean_field.layout.min_message_count = 0
    with pytest.raises(ZeroDivisionError):
        DynamicUpdater().delta(factor, approx)
