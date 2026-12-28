"""
The opt-in overlays of the state view: each number against the approximation or the history
it is read from, and no change to a figure that asks for none.
"""

import hashlib
import platform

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


def pixels(figure):
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())
    matplotlib.pyplot.close(figure)
    return image


#: SHA256 of the pixels drawn before the overlays existed (commit be3ec24c0), by matplotlib
#: version: another version may place text differently.
PIXELS = {
    "3.11.2": {
        "partial_revert": "4e594dc5aaab2ee17c01dc73b9213b8e4922d4b36277301e942e218702c71281",
        "stalled_plate": "437141db7101e0cb8a2114298f6d5c0ae2d49ef49d14ba774f44c86ecf206694",
    }
}


@pytest.mark.skipif(
    matplotlib.__version__ not in PIXELS
    or (platform.system(), platform.machine()) != ("Linux", "x86_64"),
    reason="no pixels recorded for this matplotlib",
)
@pytest.mark.parametrize("name", ["partial_revert", "stalled_plate"])
def test_the_figure_without_overlays_has_the_pixels_it_always_had(name, request):
    if name == "partial_revert":
        plotter, _ = request.getfixturevalue(name)
    else:
        factor_graph, history, _ = request.getfixturevalue(name)
        plotter = af.EPPlotter(factor_graph, ep_history=history)

    image = pixels(plotter.figure(kind="state", format=None))

    assert (
        hashlib.sha256(image.tobytes()).hexdigest()
        == PIXELS[matplotlib.__version__][name]
    )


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
