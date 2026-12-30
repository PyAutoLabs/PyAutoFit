from typing import Optional

import numpy as np

from autofit.mapper.prior_model.prior_model import Model
from autofit.graphical.expectation_propagation import AbstractFactorOptimiser
from autofit.graphical.factor_graphs.factor import FactorKW
from autofit.mapper.model import ModelInstance
from autofit.mapper.prior_model.prior_model import AbstractPriorModel
from autofit.non_linear.analysis import Analysis
from autofit.non_linear.paths.abstract import AbstractPaths
from .abstract import AbstractModelFactor


class FactorCallable:
    def __init__(
        self,
        prior_model: AbstractPriorModel,
        analysis: Analysis,
    ):
        self.prior_model = prior_model
        self.analysis = analysis

    def __call__(self, **kwargs: np.ndarray) -> float:
        """
        Creates an instance of the prior model and evaluates it, forming
        a factor.

        Parameters
        ----------
        kwargs
            Arguments with names that are unique for each prior.

        Returns
        -------
        Calculated likelihood
        """
        arguments = dict()
        for name_, array in kwargs.items():
            prior_id = int(name_.split("_")[1])
            prior = self.prior_model.prior_with_id(prior_id)
            arguments[prior] = array
        # noinspection PyTypeChecker
        instance = self.prior_model.instance_for_arguments(arguments)
        return self.analysis.log_likelihood_function(instance)

class AnalysisFactor(AbstractModelFactor):
    @property
    def prior_model(self):
        return self._prior_model

    def __init__(
        self,
        prior_model: AbstractPriorModel,
        analysis: Analysis,
        optimiser: Optional[AbstractFactorOptimiser] = None,
        name=None,
    ):
        """
        A factor in the graph that actually computes the likelihood of a model
        given values for each variable that model contains

        Parameters
        ----------
        prior_model
            A model with some dimensionality
        analysis
            A class that implements a function which evaluates how well an
            instance of the model fits some data
        optimiser
            A custom optimiser that will be used to fit this factor specifically
            instead of the default optimiser
        """
        self.label = prior_model.label
        self.analysis = analysis

        prior_variable_dict = {prior.name: prior for prior in prior_model.priors}

        super().__init__(
            prior_model=prior_model,
            factor=FactorCallable(
                prior_model=prior_model,
                analysis=analysis,
            ),
            optimiser=optimiser,
            prior_variable_dict=prior_variable_dict,
            name=name,
        )

    def modify_before_fit(self, paths: AbstractPaths, model: AbstractPriorModel):
        """
        Forward ``modify_before_fit`` to the wrapped analysis and rebind this factor to
        the analysis it returns (``rebind_analysis``), so the factor evaluates the
        modified analysis (e.g. one whose compute setup is resolved).

        Returns
        -------
        This factor.
        """
        self.rebind_analysis(self.analysis.modify_before_fit(paths=paths, model=model))
        return self

    def prepare_for_model(self, model: AbstractPriorModel):
        """
        Forward ``prepare_for_model`` to the wrapped analysis (``Analysis.prepare_for_model``).
        """
        self.analysis.prepare_for_model(model)

    def modify_after_fit(self, paths: AbstractPaths, model: AbstractPriorModel, result):
        """
        Forward ``modify_after_fit`` to the wrapped analysis and rebind this factor to the
        analysis it returns, as ``modify_before_fit`` does.

        Returns
        -------
        This factor.
        """
        analysis = self.analysis.modify_after_fit(
            paths=paths, model=model, result=result
        )
        # An override written for a fit of one analysis may return nothing, which that fit
        # ignores.
        if analysis is not None:
            self.rebind_analysis(analysis)
        return self

    def dataset_identity(self):
        """
        The wrapped analysis's ``dataset_identity`` (``Analysis.dataset_identity``).
        """
        return self.analysis.dataset_identity()

    def rebind_analysis(self, analysis: Analysis):
        """
        Point both of this factor's analysis references at ``analysis``: the factor's own
        ``analysis`` and the ``FactorCallable`` the graph evaluates.
        """
        self.analysis = analysis
        factor = self.__dict__.get("_factor")
        if isinstance(factor, FactorCallable):
            factor.analysis = analysis

    def identifier_tag(self):
        """
        The wrapped analysis's ``identifier_tag`` (``Analysis.identifier_tag``).
        """
        from autofit.non_linear.analysis.analysis import identifier_tag_of

        return identifier_tag_of(self.analysis)

    def identifier_tag_for_model(self, model: AbstractPriorModel):
        """
        The wrapped analysis's ``identifier_tag_for_model``
        (``Analysis.identifier_tag_for_model``).
        """
        from autofit.non_linear.analysis.analysis import identifier_tag_for_model_of

        return identifier_tag_for_model_of(self.analysis, model)

    @property
    def setup_is_default(self) -> bool:
        """
        Whether the wrapped analysis's compute setup is the implicit default
        (``Analysis.setup_is_default``).
        """
        return self.analysis.setup_is_default

    def adopt_backend(self, use_jax: bool):
        """
        Forward ``adopt_backend`` to the wrapped analysis (``Analysis.adopt_backend``),
        which ``FactorGraphModel.modify_before_fit`` calls on factors whose default setups
        disagree.
        """
        self.analysis.adopt_backend(use_jax)

    @property
    def is_jax(self) -> bool:
        """
        Whether this factor's analysis is JAX (``Analysis.is_jax`` of the wrapped
        analysis). Per-factor expectation propagation fits each factor with its own
        analysis, so mixed numpy/JAX factors are allowed there; whole-graph fitting of a
        ``FactorGraphModel`` requires every factor to agree.
        """
        return self.analysis.is_jax

    @property
    def _use_jax(self) -> bool:
        return self.analysis.is_jax

    @property
    def gradient_mode(self) -> str:
        """
        The wrapped analysis's declared gradient mode.
        """
        return self.analysis.gradient_mode

    def tree_flatten(self):
        return (
            (self.prior_model,),
            (
                self.analysis,
                self.optimiser,
                self.name,
            ),
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(
            children[0],
            analysis=aux_data[0],
            optimiser=aux_data[1],
            name=aux_data[2],
        )

    def __getstate__(self):
        return FactorKW.__getstate__(self)

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __getattr__(self, item):
        try:
            return super().__getattr__(item)
        except AttributeError:
            return getattr(self.prior_model, item)

    def name_for_variable(self, variable):
        path_iter = self.prior_model.path_for_prior(variable)
        if path_iter is None:
            # Variable is no longer in the factor's prior model — typically
            # because it was replaced by a fixed scalar after the factor was
            # registered in the graph (the constant-element pattern of
            # ``Array.__setitem__``). The factor still appears in the graph's
            # variable→factor map, but it does not reference this variable
            # anymore, so info-only callers (graph.info, results text) get
            # ``None`` and are expected to skip it.
            return None
        path = ".".join(path_iter)
        return f"{self.name}.{path}"

    def visualize(
        self, paths: AbstractPaths, instance: ModelInstance, during_analysis: bool
    ):
        """
        Visualise the instances provided using each factor.

        Instances in the ModelInstance must have the same order as the factors.

        Parameters
        ----------
        paths
            Object describing where data should be saved to
        instance
            A collection of instances, each corresponding to a factor
        during_analysis
            Is this visualisation during analysis?
        """
        self.analysis.visualize(
            paths=paths, instance=instance, during_analysis=during_analysis
        )

    def visualize_before_fit(
        self,
        paths: AbstractPaths,
        model: Model,
    ):
        """
        Visualise the model provided using each factor.

        Models in the ModelInstance must have the same order as the factors.

        Parameters
        ----------
        paths
            Object describing where data should be saved to
        model
            A collection of models, each corresponding to a factor
        """
        self.analysis.visualize_before_fit(paths=paths, model=model)

    def visualize_combined(
        self,
        analyses,
        paths: AbstractPaths,
        instance: ModelInstance,
        during_analysis: bool,
        quick_update: bool = False,
    ):
        """
        Forward a combined-analysis visualisation request to the wrapped analysis's
        ``Visualizer.visualize_combined``.

        ``FactorGraphModel.visualize_combined`` calls this method on
        ``model_factors[0]`` and passes the full list of factors as ``analyses``. The
        ``Analysis.__getattr__`` auto-forwarder skips any visualizer method whose
        signature contains ``analyses`` (it cannot tell whether the call originated
        from a single-analysis path or from a combined-analysis path), so without
        this explicit method the dispatch silently no-ops and combined plots like
        ``fit_combined.png`` are never written.

        We unwrap each ``AnalysisFactor`` (or ``HierarchicalFactor``) to the
        underlying ``Analysis`` before calling the visualizer — the static method
        expects raw analyses with a ``.dataset`` attribute, not factor wrappers.
        """
        inner_analyses = [
            getattr(factor, "analysis", factor) for factor in analyses
        ]
        self.analysis.Visualizer.visualize_combined(
            analyses=inner_analyses,
            paths=paths,
            instance=instance,
            during_analysis=during_analysis,
            quick_update=quick_update,
        )

    def visualize_before_fit_combined(
        self,
        analyses,
        paths: AbstractPaths,
        model: Model,
    ):
        """
        Forward a combined before-fit visualisation request to the wrapped analysis's
        ``Visualizer.visualize_before_fit_combined``. See ``visualize_combined`` for
        why this explicit forwarder is required.
        """
        inner_analyses = [
            getattr(factor, "analysis", factor) for factor in analyses
        ]
        self.analysis.Visualizer.visualize_before_fit_combined(
            analyses=inner_analyses,
            paths=paths,
            model=model,
        )

    def save_attributes(self, paths: AbstractPaths):
        """
        Save the attributes of the analysis object to a file.

        Parameters
        ----------
        paths
            Object describing where data should be saved to
        """
        self.analysis.save_attributes(paths=paths)

    def save_results(self, paths: AbstractPaths, result):
        """
        Save the results of the analysis to a file.

        Parameters
        ----------
        paths
            Object describing where data should be saved to
        result
            The result of the analysis
        """
        self.analysis.save_results(paths=paths, result=result)

    def save_results_combined(self, paths: AbstractPaths, result):
        """
        Forward ``save_results_combined`` to the wrapped analysis
        (``Analysis.save_results_combined``).
        """
        self.analysis.save_results_combined(paths=paths, result=result)

    def log_likelihood_function(self, instance: ModelInstance, shared=None) -> float:
        if shared is None:
            return self.analysis.log_likelihood_function(instance)
        return self.analysis.log_likelihood_function(instance, shared=shared)


class EPAnalysisFactor(AnalysisFactor):
    """
    An ``AnalysisFactor`` that exposes the EP cavity distribution to its
    ``Analysis`` on each likelihood evaluation.

    On every iteration of the EP optimiser, the cavity distribution
    ``q⁻ᵃ`` — the product of the posterior approximations from all
    *other* factors over the variables this factor shares with them —
    is computed in
    :class:`autofit.graphical.mean_field.FactorApproximation`. For most
    factors that distribution is consumed implicitly: it becomes the
    prior the search samples from.

    Some hierarchical / population-level analyses want to read those
    cavity messages directly. A canonical example is a "global"
    Analysis whose log-likelihood compares model predictions to the
    per-dataset Gaussian posterior summaries produced by upstream
    local fits, e.g.::

        log L = -0.5 * sum_i || (pred_i - cavity_mean_i) / cavity_sigma_i ||^2

    To support that, ``EPAnalysisFactor`` attaches the current cavity
    distribution to its ``Analysis`` immediately before optimisation,
    via the attribute ``_cavity_mean_field``. The user's
    ``log_likelihood_function`` can then read each shared variable's
    cavity message (``.mean`` and ``.scale`` on the
    ``AbstractMessage`` value) out of the dict.

    The hook is invoked from
    :func:`autofit.graphical.expectation_propagation.optimiser.factor_step`
    via duck-typing (``hasattr(factor, "set_cavity_dist")``), so the
    behaviour of plain ``AnalysisFactor`` is unaffected.
    """

    def set_cavity_dist(self, cavity_dist):
        """
        Store the cavity distribution on the wrapped ``Analysis``.

        Called by :func:`factor_step` once per EP iteration, before this
        factor's local search runs. The Analysis can read the messages
        inside ``log_likelihood_function`` by inspecting
        ``self._cavity_mean_field`` — a ``MeanField`` mapping each
        shared :class:`Variable` (i.e. ``Prior``) to an
        ``AbstractMessage`` whose ``.mean`` and ``.scale`` give the
        cavity Gaussian summary.
        """
        self.analysis._cavity_mean_field = cavity_dist

    def set_model_approx(self, model_approx):
        """
        Store the full ``EPMeanField`` on the wrapped ``Analysis``.

        Called by :func:`factor_step` before ``set_cavity_dist`` on
        each EP iteration. ``set_cavity_dist`` only exposes the cavity
        ``MeanField`` over this factor's *own* variables; some
        hierarchical use cases additionally need to inspect the
        per-factor messages of *sibling* factors (e.g. a "global"
        Analysis that reads each upstream local fit's posterior on a
        variable that the global model itself does not formally vary).

        The default implementation just attaches ``model_approx`` to
        the Analysis as ``_mean_field``. Subclasses (e.g. workspace
        factors that freeze a subset of priors at sibling-fit means
        between iterations) can override to add more behaviour.
        """
        self.analysis._mean_field = model_approx
