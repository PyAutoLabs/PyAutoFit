import inspect
import logging
from abc import ABC
import numpy as np
from typing import Optional, Dict

from autofit import exc
from autofit.mapper.prior_model.abstract import AbstractPriorModel
from autofit.non_linear.paths.abstract import AbstractPaths
from autofit.non_linear.samples.summary import SamplesSummary
from autofit.non_linear.samples.pdf import SamplesPDF
from autofit.non_linear.result import Result
from autofit.non_linear.samples.samples import Samples

from .visualize import Visualizer
from .latent import Latent, latent_samples_from

logger = logging.getLogger(__name__)


def identifier_tag_of(analysis, model=None) -> Optional[str]:
    """
    The ``identifier_tag`` of ``analysis`` (``None`` for an object without the hook),
    checked to be a string or ``None``. With a ``model``, its
    ``identifier_tag_for_model`` is added, after a comma if there are both.
    """
    tags = [_checked_tag_from(analysis, "identifier_tag")]
    if model is not None:
        tags.append(identifier_tag_for_model_of(analysis, model))

    tags = [tag for tag in tags if tag is not None]
    return ",".join(tags) if tags else None


def identifier_tag_for_model_of(analysis, model) -> Optional[str]:
    """
    The ``identifier_tag_for_model`` of ``analysis`` (``None`` for an object without the
    hook), checked to be a string or ``None``.
    """
    return _checked_tag_from(analysis, "identifier_tag_for_model", model)


def _checked_tag_from(analysis, name: str, *args) -> Optional[str]:
    hook = getattr(analysis, name, None)
    tag = hook(*args) if callable(hook) else None
    if tag is not None and not isinstance(tag, str):
        raise TypeError(
            f"{type(analysis).__name__}.{name}() must return a str or None, "
            f"not {type(tag).__name__} ({tag!r})."
        )
    return tag


class Analysis(ABC):
    """
    Protocol for an analysis. Defines methods that can or
    must be implemented to define a class that compute the
    likelihood that some instance fits some data.
    """

    Result = Result
    Visualizer = Visualizer
    Latent = Latent

    # Legacy latent extension points, kept for backwards compatibility. The
    # preferred way to define latents is to subclass ``Latent`` (see
    # ``autofit/non_linear/analysis/latent.py``) and declare ``Latent = MyLatent``
    # here, mirroring ``Visualizer``. The default ``Latent`` reads the two
    # attributes below + ``compute_latent_variables`` so existing overrides
    # keep working unchanged.
    LATENT_KEYS = []

    # Strategy used by `compute_latent_samples` when `use_jax=True`.
    #
    # - "vmap" (default): wrap `compute_latent_variables` in
    #   `jax.jit(jax.vmap(...))` so all posterior samples are evaluated in a
    #   single batched call. Fastest when the function is fully vmap-safe
    #   (no Python control flow that depends on traced shapes, no calls into
    #   external libraries that don't support `jax.vmap`).
    #
    # - "jit": wrap in plain `jax.jit(...)` and loop in Python over samples.
    #   The JIT compile cache is reused across samples, so this is much
    #   faster than per-sample NumPy but slower than vmap. Use this when the
    #   inner function calls JAX code that documents vmap incompatibility
    #   (e.g. `jax_zero_contour.ZeroSolver` which uses `lax.cond` /
    #   `lax.while_loop` early-termination not safe under vmap).
    #
    # Subclasses override this attribute when their `compute_latent_variables`
    # implementation depends on vmap-incompatible primitives. For example,
    # `autogalaxy.AnalysisDataset` sets `LATENT_BATCH_MODE = "jit"` because
    # the lensing latents (Einstein radius via zero-contour) route through
    # `ZeroSolver`.
    LATENT_BATCH_MODE = "vmap"

    # How gradient-based searches differentiate this analysis's likelihood
    # (resolved by `autofit.jax.gradient.resolve_gradient_mode`; used by
    # `Fitness.grad` and the `MultiStartGradient` searches).
    #
    # - "reverse" (default): `jax.value_and_grad`. Its cost is a small constant
    #   multiple of one likelihood evaluation whatever the number of free
    #   parameters, so it is right for almost every analysis.
    #
    # - "forward": `jax.jacfwd` over the flat parameter vector. Declare it when
    #   the likelihood itself contains an inner forward-mode derivative (reverse
    #   mode then runs reverse-over-forward through it) and the model has a
    #   modest number of free parameters. The source-plane point-source
    #   likelihood is the reference case: its lensing Hessian is built with
    #   `jax.jacfwd`, and forward mode measured 2-4.5x faster and up to 8x
    #   faster to compile through 24 free parameters (autolens_profiling
    #   #327/#331), so `autolens.AnalysisPoint` declares it.
    #
    #   Memory caveat: forward mode carries one tangent per free parameter, so
    #   under `jax.vmap` (e.g. `MultiStartGradient`'s starts) its memory scales
    #   with `n_starts * n_params`.
    #
    # A search may override the declaration, e.g.
    # `af.MultiStartAdam(gradient_mode="reverse")`. Both modes compute the same
    # gradient; only speed and memory differ.
    gradient_mode = "reverse"

    def __init__(
        self,
        use_jax: bool = False,
        **kwargs,
    ):
        import os
        if os.environ.get("PYAUTO_DISABLE_JAX") == "1":
            use_jax = False

        if use_jax:
            import importlib.util
            import warnings
            if importlib.util.find_spec("jax") is None:
                warnings.warn(
                    "\n"
                    "+----------------------------------------------------------------------+\n"
                    "|  use_jax=True was requested but JAX is not installed.                |\n"
                    "|                                                                      |\n"
                    "|  Falling back to numpy. The fit will run, but JAX acceleration       |\n"
                    "|  (typically 10-100x for large lens models) is unavailable.           |\n"
                    "|                                                                      |\n"
                    "|  JAX is a default dependency; it is absent because this platform     |\n"
                    "|  has no JAX wheels (e.g. Intel macOS) or it was uninstalled. On      |\n"
                    "|  supported platforms, restore it with:  pip install jax              |\n"
                    "+----------------------------------------------------------------------+",
                    UserWarning,
                    stacklevel=2,
                )
                use_jax = False

        self._use_jax = use_jax
        self.kwargs = kwargs

    def fit_for_visualization(self, instance):
        """
        Build the fit used by the visualizer.

        Delegates to ``self.fit_from(instance)``. When ``use_jax=True``,
        the profile evaluations inside ``fit_from`` dispatch to JAX via
        the decorator chain. The per-function JIT caches warm up on the
        first call and are reused on all subsequent quick updates.
        """
        return self.fit_from(instance=instance)

    def __getattr__(self, item: str):
        """
        If a method starts with 'visualize_' then we assume it is associated with
        the Visualizer and forward the call to the visualizer.

        It may be desirable to remove this behaviour as the visualizer component of
        the system becomes more sophisticated.
        """
        if item.startswith("visualize") or item.startswith("should_visualize"):
            _method = getattr(self.Visualizer, item)
        else:
            raise AttributeError(f"Analysis has no attribute {item}")

        def method(*args, **kwargs):
            parameters = inspect.signature(_method).parameters
            if "analyses" in parameters:
                logger.debug(f"Skipping {item} as this is not a combined analysis")
                return
            return _method(self, *args, **kwargs)

        return method

    @property
    def is_jax(self) -> bool:
        """
        Whether this analysis evaluates its likelihood on the JAX backend.

        The single read-only probe every search, ``Fitness`` and the latent machinery use
        to ask "is this analysis JAX?". ``use_jax`` passed to ``__init__`` is the user's
        choice; ``is_jax`` is the resolved value after ``PYAUTO_DISABLE_JAX=1`` and the
        no-JAX-installed fallback have been applied. An analysis that never called
        ``Analysis.__init__`` is numpy.

        Wrappers forward it: ``ModelAnalysis`` takes its wrapped analysis's value,
        ``AnalysisFactor`` reads its analysis and ``FactorGraphModel`` derives it from its
        factors.
        """
        return bool(getattr(self, "_use_jax", False))

    @property
    def _xp(self):
        if self.is_jax:
            import jax.numpy as jnp
            return jnp
        return np

    def compute_latent_samples(self, samples: Samples, batch_size: Optional[int] = None) -> Optional[Samples]:
        """
        Compute latent-variable samples for every posterior sample.

        Thin wrapper around
        :func:`autofit.non_linear.analysis.latent.latent_samples_from`, which
        reads which latents to compute (and how) from ``self.Latent`` (see
        :class:`Latent`). Kept as a method for backwards compatibility — it is
        the entry point called by ``SearchUpdater._compute_latent_samples``.

        Raises ``exc.SamplesException`` if ``samples`` is ``None``, which is
        what ``result.samples`` yields for a resumed fit whose ``samples.csv``
        was never written (samples output disabled). See
        :func:`~autofit.non_linear.analysis.latent.latent_samples_from`.
        """
        return latent_samples_from(self, samples, batch_size=batch_size)

    def compute_latent_variables(self, parameters, model) -> Dict[str, float]:
        """
        Override to compute latent variables from the instance.

        Latent variables are expressed as a dictionary:
        {"name": value}

        More complex models can be expressed by separating variables
        names by '.'
        {"name.attribute": value}

        Parameters
        ----------
        instance
            An instance of the model.

        Returns
        -------
        The computed latent variables.
        """
        raise NotImplementedError()

    def with_model(self, model):
        """
        Associate an explicit model with this analysis. Instances of the model
        will be used to compute log likelihood in place of the model passed
        from the search.

        Parameters
        ----------
        model
            A model to associate with this analysis

        Returns
        -------
        An analysis for that model
        """
        from .model_analysis import ModelAnalysis

        return ModelAnalysis(analysis=self, model=model)

    def log_likelihood_function(self, instance, shared=None):
        raise NotImplementedError()

    def fallback_analysis(self) -> Optional["Analysis"]:
        """
        A second analysis that re-scores the models this analysis's likelihood fails closed on.

        Some likelihoods are fast because they can give up: a cheap primary calculation that
        returns ``NaN`` when it cannot vouch for its own answer (PyAutoLens's
        ``CertifiedPointSolver`` flags a solve it cannot certify). ``Fitness`` maps that ``NaN``
        to the search's resample figure of merit, so the model is never scored with a wrong
        value, but on its own the search then never samples it either.

        An analysis that returns another analysis here (same model, same data, a slower but
        more robust likelihood) lets ``Fitness.call_wrap`` re-score exactly those rows through
        it: every row that came back as the resample figure of merit is evaluated once more by
        the fallback, and its value replaces the sentinel when it is valid. Rows the fallback
        also fails on stay resampled. The fallback is only used by host-driven searches (those
        that call ``Fitness.call_wrap``, e.g. ``Nautilus``, ``Dynesty``, ``Emcee``, ``BFGS``);
        searches whose whole loop runs on the device (``NSS``, ``BlackJAXNUTS``, ``SMC``, the
        ``MultiStart*`` family) resample as before.

        A ``FactorGraphModel`` fitted as one analysis offers a fallback when any of its factors
        does (``FactorGraphModel.fallback_analysis``): a copy of the graph with those factors on
        their fallbacks, which re-scores a flagged row through every factor at once.

        Returns
        -------
        ``None`` (the default): no fallback, and ``Fitness`` behaves exactly as without the hook.
        """
        return None

    def shared_state_from(self, instance):
        """
        Optionally compute a per-evaluation object that is shared across the factors
        of a `FactorGraphModel`.

        This is the per-evaluation, cross-factor sibling of `modify_before_fit`. Where
        `modify_before_fit` runs once before sampling to precompute analysis state that
        does not depend on the model, `shared_state_from` runs once per likelihood
        evaluation (the model parameters change every sample) and computes state that
        is identical for every factor at the current point in parameter space.

        When a `FactorGraphModel` evaluates its likelihood it calls this method on its
        lead factor's `Analysis`. If the returned value is not `None` it is forwarded as
        the `shared` keyword argument to every factor's `log_likelihood_function`, so
        that work which is identical for all factors (because they share model
        parameters) is computed once and reused rather than recomputed `N` times.

        The default implementation returns `None`, meaning no state is shared and every
        factor's `log_likelihood_function` runs exactly as it does without this
        mechanism. An `Analysis` opts in by overriding this method.

        The returned object must be a valid JAX pytree of traced arrays when the fit is
        JIT-compiled: it is recomputed inside the jitted region each evaluation (it
        depends on the traced model parameters) and must not be memoised on the instance.

        Correctness is the responsibility of the overriding `Analysis`: only return a
        shared object when the parameters it depends on really are shared across every
        factor. If they are not, return `None` and let each factor compute its own state.

        Parameters
        ----------
        instance
            The model instance of the factor whose `Analysis` is acting as the lead.

        Returns
        -------
        An object shared across all factors for this evaluation, or `None` for no sharing.
        """
        return None

    def save_attributes(self, paths: AbstractPaths):
        pass

    def dataset_identity(self) -> Optional[Dict]:
        """
        What this analysis fits, for the fit's ``files/dataset_identity.json``
        (``autofit.non_linear.status.identity``).

        Override to return a dict with any of ``object_id`` (a stable name for the
        object, e.g. a catalogue id), ``external_ids`` (a dict of other ids),
        ``inputs`` (a dict of name to the path of each input file, which are hashed)
        and ``centre`` (a sequence of numbers, e.g. a cutout centre). The default,
        ``None``, records only the search's ``unique_tag`` as the ``object_id``.

        No library built on PyAutoFit overrides this yet, so fits record only the
        ``object_id`` unless a user's own ``Analysis`` overrides it.
        """
        return None

    def identifier_tag(self) -> Optional[str]:
        """
        An opaque tag this analysis contributes to the fit's identifier, or ``None``
        (the default) for none.

        Override to return a short string when fits of the same model and search must
        not share an output folder because of something the analysis knows and the
        model does not (e.g. a convention its data follows, or an argument of your own
        ``Analysis`` that changes the likelihood: the identifier leaves it out, so the
        same model fitted with another value loads the finished fit made with the old
        one). When it is not ``None``:

        - the tag is hashed into the identifier, after ``unique_tag``, so tagged and
          untagged fits (and fits with different tags) get different output folders;
          with ``None`` the identifier is exactly as it would be without this hook;
        - it is recorded in ``files/analysis_tag.json``, and a fit that resumes or
          reloads an output recording a different tag raises before writing anything.
          This also protects a custom ``identifier=`` and
          ``is_identifier_in_paths=False``, which bypass the hash;
        - it is echoed into ``files/dataset_identity.json`` for the results index.

        Every factor of a ``FactorGraphModel`` must return the same tag.

        Not checked: a model loaded on its own with ``af.Model.from_json`` and fitted
        with an analysis of another tag. Converting results between tags is the job of
        a dedicated migration helper, not of this check.
        """
        return None

    def identifier_tag_for_model(self, model: AbstractPriorModel) -> Optional[str]:
        """
        An opaque tag which is added to ``identifier_tag`` for fits of this ``model``, or
        ``None`` (the default) for none.

        Override it when a correction of the likelihood changes the result of only some
        models: with a tag for these, their finished fits run again instead of being
        loaded with the old result, and the identifiers of all other models stay the same.

        The factors of a ``FactorGraphModel`` may return different tags, each for its own
        model. The graph is tagged with all of them.
        """
        return None

    def save_results(self, paths: AbstractPaths, result: Result):
        pass

    def save_results_combined(self, paths: AbstractPaths, result: Result):
        pass

    def modify_before_fit(self, paths: AbstractPaths, model: AbstractPriorModel):
        """
        Overwrite this method to modify the attributes of the `Analysis` class before the non-linear search begins.

        An example use-case is using properties of the model to alter the `Analysis` class in ways that can speed up
        the fitting performed in the `log_likelihood_function`.
        """
        return self

    def prepare_for_model(self, model: AbstractPriorModel):
        """
        Let this analysis finish any model-dependent setup before its likelihood is used
        outside a fit, e.g. by ``print_vram_use`` or ``batched_memory_bytes``.

        A fit does this in ``modify_before_fit``; this hook is the pre-fit equivalent for
        calls that are handed a model. The default does nothing. A PyAutoGalaxy /
        PyAutoLens analysis built with ``setup="auto"`` overrides it to resolve its
        compute setup (and therefore its backend) from ``model``.
        """

    @property
    def setup_is_default(self) -> bool:
        """
        Whether this analysis's compute setup is the implicit default, chosen without the user
        passing one (a PyAutoGalaxy / PyAutoLens analysis constructed with neither ``setup`` nor
        ``use_jax`` resolves ``setup="auto"``).

        A ``FactorGraphModel`` fitted as one analysis may move such a factor onto the graph's
        shared backend (``adopt_backend``) when the factors' default setups disagree; a setup the
        user passed is never changed. The default, ``False``, is for analyses with no setup.
        """
        return False

    def adopt_backend(self, use_jax: bool):
        """
        Move this analysis onto the backend ``use_jax`` chosen for it by a ``FactorGraphModel``
        whose factors resolved different default compute setups (see ``setup_is_default``).

        Called by ``FactorGraphModel.modify_before_fit`` after forwarding ``modify_before_fit`` to
        every factor, only on factors whose ``setup_is_default`` is ``True``. An analysis that
        resolves a default setup overrides it to drop that setup and run with no setup on
        ``use_jax`` (a PyAutoGalaxy / PyAutoLens analysis undoes any dataset operator the setup
        attached). The default does nothing.
        """

    def modify_model(self, model):
        return model

    def modify_after_fit(
        self, paths: AbstractPaths, model: AbstractPriorModel, result: Result
    ):
        """
        Overwrite this method to modify the attributes of the `Analysis` class before the non-linear search begins.

        An example use-case is using properties of the model to alter the `Analysis` class in ways that can speed up
        the fitting performed in the `log_likelihood_function`.
        """
        return self

    def make_result(
        self,
        samples_summary: SamplesSummary,
        paths: AbstractPaths,
        samples: Optional[SamplesPDF] = None,
        search_internal: Optional[object] = None,
        analysis: Optional[object] = None,
    ) -> Result:
        """
        Returns the `Result` of the non-linear search after it is completed.

        The result type is defined as a class variable in the `Analysis` class. It can be manually overwritten
        by a user to return a user-defined result object, which can be extended with additional methods and attributes
        specific to the model-fit.

        The standard `Result` object may include:

        - The samples summary, which contains the maximum log likelihood instance and median PDF model.

        - The paths of the search, which are used for loading the samples and search internal below when a search
        is resumed.

        - The samples of the non-linear search (e.g. MCMC chains) also stored in `samples.csv`.

        - The non-linear search used for the fit in its internal representation, which is used for resuming a search
        and making bespoke visualization using the search's internal results.

        - The analysis used to fit the model (default disabled to save memory, but option may be useful for certain
        projects).

        Parameters
        ----------
        samples_summary
            The summary of the samples of the non-linear search, which include the maximum log likelihood instance and
            median PDF model.
        paths
            An object describing the paths for saving data (e.g. hard-disk directories or entries in sqlite database).
        samples
            The samples of the non-linear search, for example the chains of an MCMC run.
        search_internal
            The internal representation of the non-linear search used to perform the model-fit.
        analysis
            The analysis used to fit the model.

        Returns
        -------
        Result
            The result of the non-linear search, which is defined as a class variable in the `Analysis` class.
        """
        return self.Result(
            samples_summary=samples_summary,
            paths=paths,
            samples=samples,
            search_internal=search_internal,
            analysis=analysis,
        )

    @property
    def supports_background_update(self) -> bool:
        """Whether this analysis supports background quick updates."""
        return False

    @property
    def supports_jax_visualization(self) -> bool:
        """Whether the visualizer can work directly with JAX arrays."""
        return self.is_jax

    def perform_quick_update(self, paths, instance):
        raise NotImplementedError

    def batched_memory_bytes(self, model, batch_size: int, gradient: bool = False):
        """
        Measure the memory a batched evaluation of this analysis would need.

        Compiles (but never runs) ``jax.vmap`` over ``batch_size`` copies of the
        model at its prior medians and reads XLA's own memory analysis, so this
        is a lowering-time estimate — it cannot itself OOM the way the run it is
        predicting would.

        Parameters
        ----------
        batch_size
            Number of model evaluations JAX would perform simultaneously.
        gradient
            Measure ``jax.value_and_grad`` of the likelihood rather than the
            likelihood alone. **A gradient search must pass True.** The jvp
            carries the whole forward tape, so a likelihood-only measurement
            can under-report a gradient optimizer's footprint by a large
            factor — that gap is exactly what let a 48-start interferometer fit
            reach ~86 GB while the likelihood-only figure looked modest
            (PyAutoFit#1452).

        Returns
        -------
        The projected bytes, or ``None`` when this analysis is not on the JAX
        path (nothing to measure).
        """
        # As in `print_vram_use`: resolve any model-dependent backend first.
        self.prepare_for_model(model)

        if not self.is_jax:
            return None

        import jax
        import jax.numpy as jnp

        from autofit.non_linear.fitness import Fitness

        fitness = Fitness(
            model=model,
            analysis=self,
            fom_is_log_likelihood=True,
            batched=True,
            lh_batch_size=batch_size,
        )

        parameters = np.zeros((batch_size, model.total_free_parameters))

        for i in range(batch_size):
            parameters[i, :] = model.physical_values_from_prior_medians

        parameters = jnp.array(parameters)

        call = jax.value_and_grad(fitness.call) if gradient else fitness.call

        batched_call = jax.jit(jax.vmap(call))
        lowered = batched_call.lower(parameters)
        compiled = lowered.compile()
        memory_analysis = compiled.memory_analysis()

        return (
            memory_analysis.output_size_in_bytes
            + memory_analysis.temp_size_in_bytes
        )

    def print_vram_use(self, model, batch_size : int, gradient: bool = False) -> str:
        """
        Print JAX VRAM use for a given batch size.

        Parameters
        ----------
        batch_size
            The batch size to profile, which is the number of model evaluations JAX will perform simultaneously.
        gradient
            Profile ``value_and_grad`` rather than the likelihood alone. Pass
            True when the search is a gradient optimizer (e.g.
            ``af.MultiStartProdigy``) — see ``batched_memory_bytes``.
        """
        from autofit.non_linear.test_mode import skip_fit_output

        # The backend may depend on the model (e.g. a `setup="auto"` analysis), so let
        # the analysis resolve it before `is_jax` is read. Done before the test-mode
        # skip so a script behaves the same (setup resolved, banner logged) either way.
        self.prepare_for_model(model)

        if skip_fit_output():
            return

        if not self.is_jax:
            print("use_jax=False for this analysis, therefore does not use GPU and VRAM use cannot be profiled.")
            return

        vram_bytes = self.batched_memory_bytes(
            model=model, batch_size=batch_size, gradient=gradient
        )

        # Stated so the number is never read as covering more than it measures:
        # the likelihood-only figure does not bound a gradient search.
        measured = "likelihood + gradient" if gradient else "likelihood only"

        if vram_bytes == 0:
            print(
                "VRAM USE = 0.000 GB "
                "(this likely means JAX is running in CPU-only mode)"
            )
        else:
            print(
                f"VRAM USE = {vram_bytes / 1024 ** 3:.3f} GB ({measured}, batch_size={batch_size})"
            )