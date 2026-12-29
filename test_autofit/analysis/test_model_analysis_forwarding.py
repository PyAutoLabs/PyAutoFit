"""
``ModelAnalysis`` (``analysis.with_model(model)``) forwards the pre-fit hooks to the
analysis it wraps: ``modify_before_fit`` (rebinding to the analysis returned and
refreshing ``is_jax``), ``modify_after_fit`` and ``prepare_for_model``, each with the
wrapper's own model. Also inside an ``AnalysisFactor``.

``test_every_analysis_hook_reaches_the_wrapped_analysis`` walks every public attribute of
``Analysis``, so a hook added without a forwarder fails here.
"""

import inspect

import pytest

import autofit as af
import autofit.graphical as g
from autofit.non_linear.analysis.model_analysis import ModelAnalysis
from autofit.non_linear.fitness import Fitness
from autofit.non_linear.paths.null import NullPaths

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


class ResolvingAnalysis(af.Analysis):
    """
    Stands in for a ``setup="auto"`` analysis: its backend is only known once
    ``modify_before_fit`` / ``prepare_for_model`` has seen a model.
    """

    def __init__(self, return_new=False):
        super().__init__(use_jax=False)
        self.return_new = return_new
        self.before_models = []
        self.prepared_models = []
        self.after_models = []

    def log_likelihood_function(self, instance):
        return 0.0

    def _resolve(self):
        # Flip the backend flag directly so the test needs no JAX install.
        self._use_jax = True

    def modify_before_fit(self, paths, model):
        self.before_models.append(model)
        if self.return_new:
            new = ResolvingAnalysis()
            new._resolve()
            new.before_models = self.before_models
            return new
        self._resolve()
        return self

    def prepare_for_model(self, model):
        self.prepared_models.append(model)
        self._resolve()

    def modify_after_fit(self, paths, model, result):
        self.after_models.append(model)
        return self


@pytest.fixture(name="explicit_model")
def make_explicit_model():
    return af.Model(af.ex.Gaussian)


@pytest.fixture(name="search_model")
def make_search_model():
    return af.Collection(gaussian=af.Model(af.ex.Gaussian))


def test_modify_before_fit_is_forwarded_and_returns_the_wrapper(
    explicit_model, search_model
):
    inner = ResolvingAnalysis()
    wrapper = inner.with_model(explicit_model)
    assert wrapper.is_jax is False

    returned = wrapper.modify_before_fit(paths=NullPaths(), model=search_model)

    assert returned is wrapper
    assert isinstance(returned, ModelAnalysis)
    # The wrapped analysis sees the model its likelihood is evaluated on.
    assert inner.before_models == [explicit_model]
    assert wrapper.analysis is inner
    assert wrapper.is_jax is True


def test_modify_before_fit_rebinds_to_a_new_inner_analysis(explicit_model):
    inner = ResolvingAnalysis(return_new=True)
    wrapper = inner.with_model(explicit_model)

    returned = wrapper.modify_before_fit(paths=NullPaths(), model=explicit_model)

    assert returned is wrapper
    assert wrapper.analysis is not inner
    assert isinstance(wrapper.analysis, ResolvingAnalysis)
    assert wrapper.is_jax is True


def test_prepare_for_model_is_forwarded_with_the_wrapper_model(
    explicit_model, search_model
):
    inner = ResolvingAnalysis()
    wrapper = inner.with_model(explicit_model)

    wrapper.prepare_for_model(search_model)

    assert inner.prepared_models == [explicit_model]
    assert wrapper.is_jax is True


def test_modify_after_fit_is_forwarded(explicit_model):
    inner = ResolvingAnalysis()
    wrapper = inner.with_model(explicit_model)

    returned = wrapper.modify_after_fit(
        paths=NullPaths(), model=explicit_model, result=None
    )

    assert returned is wrapper
    assert inner.after_models == [explicit_model]


def test_base_prepare_for_model_is_a_no_op(explicit_model):
    analysis = af.Analysis()
    assert analysis.prepare_for_model(explicit_model) is None
    assert analysis.is_jax is False


def test_analysis_factor_over_a_model_analysis_resolves_the_inner_analysis(
    explicit_model,
):
    inner = ResolvingAnalysis(return_new=True)
    wrapper = inner.with_model(explicit_model)
    factor = g.AnalysisFactor(explicit_model, analysis=wrapper, name="f0")

    returned = factor.modify_before_fit(paths=NullPaths(), model=explicit_model)

    assert returned is factor
    # The factor keeps the (same) wrapper, whose inner analysis is the new one.
    assert factor.analysis is wrapper
    assert wrapper.analysis is not inner
    assert inner.before_models == [explicit_model]
    assert factor.is_jax is True


# The public attributes of `Analysis` the wrapper deliberately answers itself.
NOT_FORWARDED = {
    # Wraps the wrapper, like any other analysis.
    "with_model",
    # The wrapper's own flag: an explicit `use_jax`, else copied from the wrapped analysis.
    "is_jax",
    # Measure the wrapper's own likelihood; the hooks they call are forwarded.
    "batched_memory_bytes",
    "print_vram_use",
}

HOOKS = sorted(name for name in vars(af.Analysis) if not name.startswith("_"))


def test_not_forwarded_lists_only_analysis_hooks():
    assert NOT_FORWARDED <= set(HOOKS)


@pytest.mark.parametrize("name", sorted(set(HOOKS) - NOT_FORWARDED))
def test_every_analysis_hook_reaches_the_wrapped_analysis(name, explicit_model):
    base = inspect.getattr_static(af.Analysis, name)
    is_method = inspect.isfunction(base)
    value = "from the wrapped analysis"
    calls = []

    def hook(self, *args, **kwargs):
        calls.append(name)
        # The wrapper rebinds to what these two return, which must be an analysis.
        return self if name in ("modify_before_fit", "modify_after_fit") else value

    if is_method:
        override = hook
    elif isinstance(base, property):
        override = property(hook)
    else:
        override = value

    inner = type("Overridden", (af.Analysis,), {name: override})()
    wrapper = inner.with_model(explicit_model)

    if not is_method:
        assert getattr(wrapper, name) is value
        return

    required = [
        parameter.name
        for parameter in list(inspect.signature(base).parameters.values())[1:]
        if parameter.default is parameter.empty
        and parameter.kind is parameter.POSITIONAL_OR_KEYWORD
    ]
    getattr(wrapper, name)(**{argument: None for argument in required})

    assert calls == [name]


class SharedAnalysis(af.Analysis):
    """
    Leads a graph's shared state, and accepts it.
    """

    def __init__(self, shared):
        super().__init__()
        self.shared = shared
        self.received = []

    def shared_state_from(self, instance):
        return self.shared

    def log_likelihood_function(self, instance, shared=None):
        self.received.append(shared)
        return 0.0


def test_shared_state_passes_through_the_wrapper_in_a_factor_graph(explicit_model):
    inner = SharedAnalysis(shared="shared")
    graph = g.FactorGraphModel(
        g.AnalysisFactor(explicit_model, analysis=inner.with_model(explicit_model))
    )
    model = graph.global_prior_model

    graph.log_likelihood_function(model.instance_from_prior_medians())

    assert inner.received == ["shared"]


def test_factors_are_grouped_by_the_wrapped_visualizer(explicit_model):
    class VisualizerA(af.Visualizer):
        pass

    class VisualizerB(af.Visualizer):
        pass

    class AnalysisA(af.Analysis):
        Visualizer = VisualizerA

    class AnalysisB(af.Analysis):
        Visualizer = VisualizerB

    graph = g.FactorGraphModel(
        *[
            g.AnalysisFactor(explicit_model, analysis=analysis)
            for analysis in (
                AnalysisA(),
                AnalysisA().with_model(explicit_model),
                AnalysisB().with_model(explicit_model),
            )
        ]
    )

    groups = graph._factors_grouped_by_visualizer([1, 2, 3])

    assert [instances for _, instances in groups] == [[1, 2], [3]]


def test_warm_up_only_when_the_wrapped_analysis_has_a_fit(explicit_model):
    class FitAnalysis(af.Analysis):
        def fit_for_visualization(self, instance):
            return None

    def has_fit(analysis):
        fitness = Fitness.__new__(Fitness)
        fitness.analysis = analysis.with_model(explicit_model)
        return fitness._has_fit_for_visualization

    assert has_fit(FitAnalysis()) is True
    assert has_fit(af.Analysis()) is False
