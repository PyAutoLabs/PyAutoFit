"""
The opt-in overlays of the state view: each number against the approximation or the history
it is read from, and no change to a figure that asks for none.
"""

import hashlib
import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import autofit as af
from autofit import graphical as graph
from autofit.graphical.expectation_propagation.factor_optimiser import ExactFactorFit
from autofit.graphical.expectation_propagation.history import EPHistory
from autofit.messages.normal import NormalMessage
from test_autofit.graphical.functionality.test_factor_failure_recovery import (
    OverWideFit,
    PartialRevertFit,
    make_two_variable_approx,
)

ALL = ("mean_std", "precision", "kl")


def run_two_variable(fit, max_steps=4):
    model_approx, factor_graph, prior_x, prior_y, likelihood = (
        make_two_variable_approx()
    )
    optimiser = graph.EPOptimiser(
        factor_graph,
        factor_optimisers={
            prior_x: ExactFactorFit(),
            prior_y: ExactFactorFit(),
            likelihood: fit,
        },
        ep_history=EPHistory(kl_tol=None),
        paths=False,
    )
    result = optimiser.run(
        model_approx, max_steps=max_steps, max_consecutive_failures=100
    )
    plotter = af.EPPlotter(
        factor_graph, ep_history=optimiser.ep_history, model_approx=result
    )
    return plotter, likelihood


@pytest.fixture
def partial_revert():
    return run_two_variable(PartialRevertFit(reverting="y"))


def rounded(value):
    if isinstance(value, (tuple, list, np.ndarray)):
        return [rounded(item) for item in value]
    return round(float(value), 3) if isinstance(value, (float, np.floating)) else value


def drawn(figure):
    """
    A digest of everything a figure draws: the kind of each artist, its text, colours and
    line. Not where it is, or the pixels, which depend on the fonts and the machine.
    """
    # The hidden ticks, whose number depends on the version of matplotlib
    ticks = {
        id(artist)
        for axes in figure.axes
        for axis in (axes.xaxis, axes.yaxis)
        for artist in axis.findobj()
    }
    artists = []
    for artist in figure.findobj(lambda artist: id(artist) not in ticks):
        entry = [type(artist).__name__]
        for name in (
            "text",
            "linewidth",
            "linestyle",
            "facecolor",
            "edgecolor",
            "color",
            "fontsize",
            "alpha",
            "zorder",
        ):
            value = getattr(artist, f"get_{name}", lambda: None)()
            entry.append(rounded(value))
        artists.append(json.dumps(entry, default=str))
    matplotlib.pyplot.close(figure)
    return hashlib.sha256("\n".join(sorted(artists)).encode()).hexdigest()[:16]


#: What was drawn before the overlays existed (commit be3ec24c0)
DRAWN = {"partial_revert": "bdec11ce1e0443bd", "stalled_plate": "8939788d58314f75"}


@pytest.mark.parametrize("name", list(DRAWN))
def test_the_figure_without_overlays_draws_what_it_always_did(name, request):
    if name == "partial_revert":
        plotter, _ = request.getfixturevalue(name)
    else:
        factor_graph, history, _ = request.getfixturevalue(name)
        plotter = af.EPPlotter(factor_graph, ep_history=history)

    assert drawn(plotter.figure(kind="state", format=None)) == DRAWN[name]


def test_an_overlay_changes_what_is_drawn(partial_revert):
    plotter, _ = partial_revert
    for name in ALL:
        figure = plotter.figure(kind="state", format=None, overlays=(name,))
        assert drawn(figure) != DRAWN["partial_revert"]


def test_no_overlay_is_the_default_and_adds_nothing(partial_revert):
    plotter, _ = partial_revert

    default = plotter.layout(kind="state")
    assert plotter.layout(kind="state", overlays=()) == default
    assert plotter.overlays() is None

    presentation = plotter.presentation(kind="state")
    assert presentation.overlay_legend == ""
    assert all(node.kl is None and node.kl_label is None for node in presentation.nodes)
    assert all(node.subtitle is None for node in presentation.variable_nodes())
    assert all(edge.share is None for edge in presentation.edges)


def live(plotter, title):
    return next(f for f in plotter.factor_graph.factors if f.name == title)


def test_mean_std_is_the_mean_field(partial_revert):
    plotter, likelihood = partial_revert
    presentation = plotter.presentation(kind="state", overlays="mean_std")
    overlays = plotter.overlays("mean_std")

    mean_field = plotter.model_approx.mean_field
    x, y = (next(v for v in likelihood.variables if v.name == name) for name in "xy")
    by_label = {
        incidence.label: (incidence.factor_key, incidence.variable_key)
        for incidence in plotter.spec().incidences
    }
    for variable in (x, y):
        pair = by_label[f"like_xy.{variable.name}"]
        mean, std = overlays.mean_std[pair]
        assert mean == float(mean_field[variable].mean)
        assert std == pytest.approx(float(mean_field[variable].sigma), rel=1e-12)
        assert presentation.node(pair[1]).subtitle == f"{mean:.1f} ± {std:.1f}"


@pytest.mark.parametrize(
    "mean, std, text",
    [
        (50.1234, 3.21, "50.1 ± 3.2"),
        (50.1234, 0.0321, "50.123 ± 0.032"),
        (1234.5, 321.0, "1234 ± 321"),
        (47.8, 1.1e-7, "47.8 ± 1.1e-07"),
        (3.2e7, 1.0, "3.2e+07 ± 1"),
        (1.0, float("inf"), "1 ± inf"),
    ],
)
def test_mean_std_text(mean, std, text):
    from autofit.model_figure.ep.presentation import _mean_std_text

    assert _mean_std_text(mean, std) == text


def test_precision_is_the_factor_message(partial_revert):
    plotter, likelihood = partial_revert
    presentation = plotter.presentation(kind="state", overlays=["precision"])
    model_approx = plotter.model_approx

    shares = {}
    for edge in presentation.edges:
        factor = live(plotter, presentation.node(edge.source_key).title)
        variable = next(
            v for v in factor.variables if edge.label == f"{factor.name}.{v.name}"
        )
        message = model_approx.factor_mean_field[factor][variable]
        assert edge.precision == pytest.approx(float(message.sigma) ** -2)
        shares.setdefault(edge.target_key, []).append(edge.share)
        if edge.kind == "reverted":
            # The message `y` started with, which is flat beside the prior's.
            assert (factor, variable.name) == (likelihood, "y")
            assert edge.share < 0.05

    # The factors' precisions add up to the variable's.
    assert len(shares) == 2
    assert all(sum(values) == pytest.approx(1.0) for values in shares.values())


def test_the_share_of_an_array_is_the_lowest_of_its_elements():
    from autofit.model_figure.ep.overlays import share_of

    def message(*precisions):
        precisions = np.array(precisions, dtype=float)
        return NormalMessage(np.zeros(len(precisions)), precisions**-0.5)

    # 10 / 11 and 1 / 100, not the ratio of the two lowest precisions, 1 / 11.
    precision, share = share_of(message(10.0, 1.0), message(11.0, 100.0))
    assert (precision, share) == (pytest.approx(1.0), pytest.approx(0.01))


def test_the_precision_of_a_transformed_message_is_that_of_its_base():
    from autofit.model_figure.ep.overlays import precision_of, share_of

    # Of a UniformPrior: it is the precisions of the base messages which add up.
    message = af.UniformPrior(lower_limit=0.0, upper_limit=10.0).message
    base_precision = float(message.base_message.sigma) ** -2

    assert precision_of(message) == pytest.approx(base_precision)
    assert precision_of(message) != pytest.approx(1.0 / float(message.variance))
    assert share_of(message, message * message)[1] == pytest.approx(0.5)


class NoVariance:
    variance = np.array([1.0, np.nan])


class Improper:
    variance = np.array([1.0, -1.0])


@pytest.mark.parametrize(
    "message, total",
    [
        (NormalMessage(0.0, 1.0), NoVariance()),
        (NoVariance(), NormalMessage(0.0, 1.0)),
        (NormalMessage(0.0, 1.0), Improper()),
    ],
)
def test_a_share_that_is_not_defined_is_unknown(message, total):
    from autofit.model_figure.ep.overlays import share_of

    assert np.isnan(share_of(message, total)[1])


def dataset_pairs(plotter):
    """
    The (factor, variable) keys of the plate's datasets, for a variable all of them have.
    """
    overlays = plotter.overlays("precision")
    keys = [f.key for f in plotter.spec().factors if f.plate_key is not None]
    pairs = [pair for pair in overlays.precision if pair[0] in keys]
    target = next(
        variable
        for _, variable in pairs
        if sum(pair[1] == variable for pair in pairs) == 3
    )
    return overlays, [pair for pair in pairs if pair[1] == target]


def with_shares(plotter, monkeypatch, shares):
    """
    Give the three datasets of the plate these shares of one variable.
    """
    from dataclasses import replace

    overlays, pairs = dataset_pairs(plotter)
    precision = {**overlays.precision, **{p: (s, s) for p, s in zip(pairs, shares)}}
    changed = replace(overlays, precision=precision)
    monkeypatch.setattr(plotter, "overlays", lambda *args, **kwargs: changed)

    presentation = plotter.presentation(kind="state", overlays="precision")
    plate = next(n for n in presentation.nodes if n.title == "AnalysisFactor")
    (edge,) = [
        edge
        for edge in presentation.edges
        if (edge.source_key, edge.target_key) == (plate.key, pairs[0][1])
    ]
    return presentation, edge


@pytest.mark.parametrize("shares", [(0.2, 0.7, 0.1), (0.7, 0.2, 0.1)])
def test_a_plate_shows_the_smallest_share(hierarchical_run, monkeypatch, shares):
    # The third dataset is stale and drawn beside the plate, with its own edge.
    presentation, edge = with_shares(hierarchical_run[0], monkeypatch, shares)
    assert edge.share == edge.precision == 0.2
    assert "unknown" not in presentation.overlay_legend


@pytest.mark.parametrize("shares", [(np.nan, 0.7, 0.1), (0.7, np.nan, 0.1)])
def test_a_plate_with_an_unknown_share_shows_it(hierarchical_run, monkeypatch, shares):
    from matplotlib.lines import Line2D

    plotter, _ = hierarchical_run
    presentation, edge = with_shares(plotter, monkeypatch, shares)
    assert np.isnan(edge.share)
    assert presentation.overlay_legend.endswith("(dotted: unknown)")

    figure = plotter.figure(kind="state", format=None, overlays="precision")
    lines = [line for line in figure.axes[0].get_lines() if isinstance(line, Line2D)]
    matplotlib.pyplot.close(figure)

    assert all(line.get_linewidth() > 0 for line in lines)
    index = presentation.edges.index(edge)
    dashes = [line._unscaled_dash_pattern for line in lines]
    assert dashes.count((0, (1.0, 2.0))) == 1
    assert dashes[index] == (0, (1.0, 2.0))


def test_an_unknown_share_of_a_reverted_edge_is_dotted_too(partial_revert, monkeypatch):
    from dataclasses import replace
    from matplotlib.patches import FancyArrowPatch

    plotter, _ = partial_revert

    def arrow_styles():
        figure = plotter.figure(kind="state", format=None, overlays="precision")
        matplotlib.pyplot.close(figure)
        return [
            patch.get_linestyle()
            for patch in figure.axes[0].patches
            if isinstance(patch, FancyArrowPatch)
        ]

    assert arrow_styles() == ["dashed"]

    overlays = plotter.overlays("precision")
    unknown = replace(
        overlays, precision={pair: (np.nan, np.nan) for pair in overlays.precision}
    )
    monkeypatch.setattr(plotter, "overlays", lambda *args, **kwargs: unknown)
    assert arrow_styles() == [(0, (1.0, 2.0))]


def test_a_prior_stub_shows_the_smallest_share(hierarchical_run):
    from autofit.graphical.declarative.factor.prior import PriorFactor
    from autofit.model_figure.ep.overlays import _incident, share_of
    from autofit.model_figure.ep.spec import factor_by_key

    plotter, datasets = hierarchical_run
    mean_field = plotter.model_approx.factor_mean_field
    drawn = {}
    for incidence, factor, variable in _incident(
        plotter.spec(show_prior_factors=True),
        plotter.factor_graph,
        factor_by_key(plotter.factor_graph),
    ):
        if isinstance(factor, PriorFactor):
            pair = (incidence.factor_key, incidence.variable_key)
            drawn.setdefault(pair, []).append((factor, variable))
    pair, members = next(item for item in drawn.items() if len(item[1]) == 3)

    # The second of the three priors is made the weakest.
    factor, variable = members[1]
    mean_field[factor][variable] = mean_field[factor][variable] ** 0.1
    shares = [
        share_of(mean_field[f][v], plotter.model_approx.mean_field[v])[1]
        for f, v in members
    ]
    assert shares[1] < min(shares[0], shares[2])

    overlays = plotter.overlays("precision", show_prior_factors=True)
    assert overlays.precision[pair][1] == shares[1]


def test_precision_sets_the_width_of_the_edge(partial_revert):
    from matplotlib.lines import Line2D

    plotter, _ = partial_revert
    edges = plotter.presentation(kind="state", overlays="precision").edges

    figure = plotter.figure(kind="state", format=None, overlays="precision")
    widths = [
        line.get_linewidth()
        for line in figure.axes[0].get_lines()
        if isinstance(line, Line2D)
    ]
    matplotlib.pyplot.close(figure)

    assert len(widths) == len(edges)
    by_width = sorted(range(len(edges)), key=lambda index: widths[index])
    assert by_width == sorted(range(len(edges)), key=lambda index: edges[index].share)


def test_kl_is_the_factor_history(partial_revert):
    plotter, likelihood = partial_revert
    presentation = plotter.presentation(kind="state", overlays=["kl"])

    for node in presentation.factor_nodes():
        history = plotter.ep_history.history[live(plotter, node.title)]
        assert list(node.kl) == history.kl_divergences
        latest = [kl for kl in node.kl if kl is not None]
        if latest:
            assert node.kl_label == f"KL {latest[-1]:.2g}"


def test_a_factor_that_never_updates_has_no_kl_and_no_line():
    plotter, likelihood = run_two_variable(OverWideFit())
    layout = plotter.layout(kind="state", overlays=ALL)

    (box,) = [node for node in layout.nodes if node.title == likelihood.name]
    assert box.state == "stale"
    assert box.kl_lines == ()
    assert box.kl_label == "no KL: no two updates in a row"


def test_a_sparkline_has_the_shape_of_the_history_and_a_gap_where_no_update_landed():
    from autofit.model_figure.ep.layout import SPARK_HEIGHT, SPARK_WIDTH, _KLScale

    class Node:
        def __init__(self, *kl):
            self.kl = kl

    falling, gap = Node(1.0, 0.1, 0.01, 0.001), Node(None, 0.1, None, 1.0)
    scale = _KLScale([falling, gap])

    (line,) = scale.lines(falling.kl, 0.0, 0.0)
    xs, ys = zip(*line)
    assert xs == pytest.approx([SPARK_WIDTH * i / 3 for i in range(4)], abs=1e-3)
    # `y` runs downwards. Equal steps in the logarithm are equal steps on the figure.
    steps = np.diff(ys)
    assert steps == pytest.approx([steps[0]] * 3, abs=1e-3)
    assert ys[-1] - ys[0] > SPARK_HEIGHT / 2

    # The same scale, and two runs which are not joined.
    first, second = scale.lines(gap.kl, 0.0, 0.0)
    assert first == (line[1],)
    assert second == ((xs[3], ys[0]),)


@pytest.fixture
def hierarchical_run():
    """
    The hierarchical graph with a real mean field and hand-built histories: of the three
    datasets the first two update, the second by far more, and the third never does.
    """
    from autofit.graphical.declarative.factor.analysis import AnalysisFactor
    from autofit.graphical.expectation_propagation.history import FactorHistory
    from autofit.graphical.utils import Status, StatusFlag
    from test_autofit.graph_spec.graphical_doubles import hierarchical_graph

    model = hierarchical_graph()
    factor_graph = model.graph
    model_approx = model.mean_field_approximation()
    datasets = [f for f in factor_graph.factors if isinstance(f, AnalysisFactor)]

    variable = next(iter(factor_graph.factors[0].variables))

    class Approx:
        def __init__(self, mean):
            self.mean_field = graph.MeanField({variable: NormalMessage(mean, 1.0)})

    history = EPHistory(kl_tol=None, evidence_tol=None)
    for factor in factor_graph.factors:
        entry = history[factor]
        assert isinstance(entry, FactorHistory)
        for sweep in range(3):
            stalled = factor is datasets[2]
            step = 5.0 if factor is datasets[1] else 1.0
            entry(
                Approx(step * sweep),
                Status(
                    updated=not stalled,
                    flag=StatusFlag.BAD_PROJECTION if stalled else StatusFlag.SUCCESS,
                    changed={v: False for v in factor.variables} if stalled else None,
                ),
            )

    plotter = af.EPPlotter(
        factor_graph, ep_history=history, model_approx=model_approx
    )
    return plotter, datasets


def test_a_plate_shows_its_worst_member(hierarchical_run):
    plotter, datasets = hierarchical_run
    presentation = plotter.presentation(kind="state", overlays=ALL)

    (plate,) = [node for node in presentation.nodes if node.title == "AnalysisFactor"]
    # Of the two members the plate stands for, not their average of 6.5.
    assert plate.kl == (12.5, 12.5)
    assert plate.kl_label == f"KL 12 ({datasets[1].name})"

    # The third is drawn beside it, with its own.
    (stalled,) = [node for node in presentation.nodes if node.title == datasets[2].name]
    assert stalled.kl == (None, None)

    # Every repeated variable shows the member that failed, whatever its std.
    repeated = [n for n in presentation.variable_nodes() if n.plate_key is not None]
    assert repeated
    assert all(n.subtitle.startswith(f"{datasets[2].name}: ") for n in repeated)

    # The members of a HierarchicalFactor share a name, so they are told apart by number.
    (group,) = [n for n in presentation.nodes if n.title == "HierarchicalFactor0"]
    assert group.kl_label == "KL 0.5 (member 1 of 3)"


def test_the_widest_member_is_shown_when_none_failed(hierarchical_run):
    plotter, datasets = hierarchical_run
    plotter.ep_history.history[datasets[2]].history = list(
        plotter.ep_history.history[datasets[0]].history
    )
    mean_field = plotter.model_approx.factor_mean_field

    # Halve the precision of the first dataset's own variables.
    for factor in plotter.factor_graph.factors:
        if factor is datasets[0]:
            for variable in factor.variables:
                message = mean_field[factor][variable]
                mean_field[factor][variable] = message**0.5

    presentation = plotter.presentation(kind="state", overlays="mean_std")
    repeated = [n for n in presentation.variable_nodes() if n.plate_key is not None]
    assert repeated
    assert all(n.subtitle.startswith(f"{datasets[0].name}: ") for n in repeated)


@pytest.mark.parametrize("show_prior_factors", [False, True])
def test_every_edge_of_the_hierarchical_graph_has_a_precision(
    hierarchical_run, show_prior_factors
):
    plotter, _ = hierarchical_run
    presentation = plotter.presentation(
        kind="state", overlays="precision", show_prior_factors=show_prior_factors
    )
    assert all(edge.share is not None for edge in presentation.edges)
    kinds = {presentation.node(edge.source_key).kind for edge in presentation.edges}
    assert ("prior" in kinds) is show_prior_factors


@pytest.mark.parametrize("show_prior_factors", [False, True])
def test_nothing_overlaps_and_nothing_is_clipped(hierarchical_run, show_prior_factors):
    from autofit.model_figure.layout import measure_text

    plotter, _ = hierarchical_run
    layout = plotter.layout(
        kind="state", overlays=ALL, show_prior_factors=show_prior_factors
    )

    for index, first in enumerate(layout.nodes):
        for second in layout.nodes[index + 1 :]:
            assert (
                first.x + first.width <= second.x
                or second.x + second.width <= first.x
                or first.bottom <= second.y
                or second.bottom <= first.y
            )
    for box in layout.nodes:
        right = box.x + box.width
        if box.kl_label:
            text = measure_text(box.kl_label, layout.style.badge_size)[0]
            assert box.kl_label_x + text <= right
        for x, y in (point for line in box.kl_lines for point in line):
            assert box.x < x < box.kl_label_x
            assert box.kl_y <= y <= box.bottom
        if box.subtitle:
            text = measure_text(box.subtitle, layout.style.badge_size)[0]
            assert box.x + box.pad + text <= right
    legend = measure_text(layout.overlay_legend, layout.style.footer_size)[0]
    assert layout.style.margin + legend <= layout.width
    assert layout.legend_y < layout.overlay_legend_y < layout.footer_y


def test_overlays_that_cannot_be_drawn_raise(partial_revert):
    plotter, _ = partial_revert

    with pytest.raises(ValueError, match="'variance'.*'mean_std', 'precision', 'kl'"):
        plotter.presentation(kind="state", overlays=["variance"])
    with pytest.raises(ValueError, match="kind='state'"):
        plotter.presentation(kind="model", overlays=["kl"])

    without = af.EPPlotter(plotter.factor_graph, ep_history=plotter.ep_history)
    with pytest.raises(ValueError, match="'mean_std' and 'precision'.*model_approx"):
        without.presentation(kind="state", overlays=ALL)
    assert without.presentation(kind="state", overlays=["kl"]).overlay_legend


@pytest.fixture
def output_config():
    from autonerves import conf

    output = conf.instance["output"]
    before = {
        key: output[key]
        for key in ("model_figure", "model_figure_ep_overlays")
        if key in output
    }
    yield output
    for key in ("model_figure", "model_figure_ep_overlays"):
        if key in output:
            del output[key]
    for key, value in before.items():
        output[key] = value


@pytest.mark.parametrize(
    "key, with_approx, expected",
    [
        (None, True, ()),
        ([], True, ()),
        ("kl", True, ("kl",)),
        (["mean_std", "kl"], True, ("mean_std", "kl")),
        (["mean_std", "kl"], False, ("kl",)),
    ],
)
def test_the_run_draws_the_overlays_of_the_config(
    partial_revert, output_config, tmp_path, monkeypatch, key, with_approx, expected
):
    from autofit.graphical.expectation_propagation.visualise import Visualise
    from autofit.model_figure.ep import plotter as module

    plotter, _ = partial_revert
    output_config["model_figure"] = True
    if key is not None:
        output_config["model_figure_ep_overlays"] = key
    elif "model_figure_ep_overlays" in output_config:
        del output_config["model_figure_ep_overlays"]

    drawn = []
    original = module.EPPlotter.figure

    def figure(self, *args, **kwargs):
        drawn.append((kwargs["kind"], kwargs.get("overlays")))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(module.EPPlotter, "figure", figure)

    Visualise(
        plotter.ep_history, tmp_path, factor_graph=plotter.factor_graph
    )._model_figures(plotter.model_approx if with_approx else None)

    assert drawn == [("model", None), ("state", expected)]
    assert (tmp_path / "graph_state.png").exists()


@pytest.mark.parametrize(
    "key, names, expected",
    [(["mean_sd", "kl"], ["mean_sd"], ("kl",)), ("klx", ["klx"], ()), (True, [True], ())],
)
def test_a_misspelt_overlay_in_the_config_is_warned_about_and_the_rest_drawn(
    partial_revert, output_config, tmp_path, monkeypatch, key, names, expected
):
    from autofit.graphical.expectation_propagation import visualise
    from autofit.model_figure.ep import plotter as module

    plotter, _ = partial_revert
    output_config["model_figure"] = True
    output_config["model_figure_ep_overlays"] = key

    warned, drawn = [], []
    monkeypatch.setattr(visualise.logger, "warning", warned.append)
    original = module.EPPlotter.figure

    def figure(self, *args, **kwargs):
        drawn.append(kwargs.get("overlays"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(module.EPPlotter, "figure", figure)

    visualiser = visualise.Visualise(
        plotter.ep_history, tmp_path, factor_graph=plotter.factor_graph
    )
    for _ in range(2):
        visualiser._model_figures(plotter.model_approx)

    assert drawn == [None, expected, expected]
    assert (tmp_path / "graph_state.png").exists()
    # Once, not after every sweep.
    assert len(warned) == len(names)
    assert repr(names[0]) in warned[0]
    assert "mean_std, precision, kl" in warned[0]
