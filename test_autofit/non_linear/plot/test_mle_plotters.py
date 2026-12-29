import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import autofit as af
from autofit.non_linear.plot import mle_plotters
from autofit.non_linear.plot.plot_util import PlotKwargsError


class MockModel:
    def __init__(self, labels):
        self.parameter_labels_with_superscripts_latex = labels
        self.total_free_parameters = len(labels)


class MockSamples:
    def __init__(self):
        rng = np.random.default_rng(0)
        self.model = MockModel(["x", "y"])
        self.parameters_extract = rng.normal(size=(2, 30)).tolist()
        self.log_likelihood_list = rng.normal(size=30).tolist()
        self.samples_info = {"fom_history": rng.random(30).tolist()}


@pytest.fixture
def samples():
    return MockSamples()


@pytest.fixture(autouse=True)
def no_output(monkeypatch):
    monkeypatch.setattr(mle_plotters, "output_figure", lambda *args, **kwargs: None)


@pytest.mark.parametrize(
    "plot",
    [
        mle_plotters.subplot_parameters,
        mle_plotters.log_likelihood_vs_iteration,
        mle_plotters.figure_of_merit_vs_iteration,
    ],
)
def test__line_kwarg_is_forwarded_to_the_trace(plot, samples):
    plot(samples=samples, linewidth=3.0)


@pytest.mark.parametrize(
    "plot",
    [
        mle_plotters.subplot_parameters,
        mle_plotters.log_likelihood_vs_iteration,
        mle_plotters.figure_of_merit_vs_iteration,
    ],
)
def test__unknown_line_kwarg_is_rejected_and_named(plot, samples):
    with pytest.raises(PlotKwargsError) as error:
        plot(samples=samples, yticksize=16)

    assert "yticksize" in str(error.value)


def test__caller_colour_overrides_the_default_black_trace(samples, monkeypatch):
    import matplotlib.pyplot as plt

    captured = {}

    def fake_plot(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(plt, "plot", fake_plot)

    mle_plotters.log_likelihood_vs_iteration(samples=samples, c="red")

    assert captured["c"] == "red"


def test__default_trace_colour_is_black_when_no_kwarg_given(samples, monkeypatch):
    import matplotlib.pyplot as plt

    captured = {}

    def fake_plot(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(plt, "plot", fake_plot)

    mle_plotters.log_likelihood_vs_iteration(samples=samples)

    assert captured["c"] == "k"


@pytest.mark.parametrize(
    "plot",
    [mle_plotters.subplot_parameters, mle_plotters.log_likelihood_vs_iteration],
)
def test__log_y_without_positive_values_says_so_instead_of_warning(
    plot, samples, recwarn
):
    """
    A log likelihood is usually negative throughout, so the log-scaled plot a search
    always makes had an empty panel and a matplotlib ``UserWarning`` on every update.
    """
    import matplotlib.pyplot as plt

    samples.parameters_extract = [[-1.0, -2.0], [1.0, 2.0]]
    samples.log_likelihood_list = [-3.0, -2.0]

    plot(samples=samples, use_log_y=True)
    figure = plt.gcf()
    figure.canvas.draw()

    assert not [w for w in recwarn if "log-scaled" in str(w.message)]
    negative, *positive = figure.axes
    assert [text.get_text() for text in negative.texts] == [
        "No positive values to show on a log scale"
    ]
    assert not negative.lines
    # A panel which has positive values is still drawn on a log scale.
    for axes in positive:
        assert axes.get_yscale() == "log"
        assert len(axes.lines) == 1
        assert not axes.texts
    plt.close(figure)


def test__a_point_search_draws_every_plot_of_its_samples(samples, monkeypatch):
    """
    The plots an MLE search makes on each full update, through ``plot_results``.
    """
    import matplotlib.pyplot as plt

    drawn = []

    def record(path, filename, format):
        plt.gcf().canvas.draw()
        plt.close()
        drawn.append(filename)

    monkeypatch.setattr(mle_plotters, "output_figure", record)
    samples.log_likelihood_list = [-3.0, -2.0]

    search = af.LBFGS()
    search.plot_results(samples=samples)

    assert drawn == [
        "subplot_parameters",
        "subplot_parameters_log_y",
        "subplot_parameters_last_50_percent",
        "log_likelihood_vs_iteration",
        "log_likelihood_vs_iteration_log_y",
        "log_likelihood_vs_iteration_last_50_percent",
        "figure_of_merit_vs_iteration",
    ]
