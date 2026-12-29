import copy
import logging
import numpy as np
import os
import time
import uuid
import warnings
from types import SimpleNamespace

from timeout_decorator import timeout
from typing import Callable, Optional

from autonerves import conf
from autonerves import cached_property

from autofit import exc

from autofit.text import text_util


from autofit.mapper.prior_model.abstract import AbstractPriorModel
from autofit.jax.gradient import validate_gradient_mode
from autofit.non_linear.compile_cache import CompiledObjectives, reuses_log_posterior
from autofit.non_linear.jax_compile import log_on_first_compile
from autofit.non_linear.objective import (
    BATCHED,
    GRAD_KINDS,
    SCALAR,
    VALUE_AND_GRAD,
    check_kind,
    evaluate_in_chunks,
    jax_objective,
)
from autofit.non_linear.paths.abstract import AbstractPaths
from autofit.non_linear.analysis import Analysis

#: Iteration cadences at or above this mean "never". The packaged config default
#: for both ``iterations_per_quick_update`` and ``iterations_per_full_update`` is
#: the inf-like ``1e99`` sentinel documented on ``_steps_until_full_update`` --
#: kept as a float so ``search.json`` stores a readable ``1e99`` rather than a
#: 99-digit integer. Compared against a threshold rather than ``1e99`` exactly so
#: a hand-set ``1e100`` in a workspace config reads as "never" too.
ITERATIONS_NEVER = 1e90

#: The fixed batch widths the fallback analysis re-scores resampled rows in (see
#: `Fitness.fallback_fitness`). On JAX every distinct batch length is its own compile, so the
#: flagged rows of a batch are padded up to the next of these widths (and swept in chunks of the
#: largest) rather than evaluated at whatever count a batch happened to flag: at most four
#: compiled fallback objectives whatever the search does.
FALLBACK_WIDTHS = (1, 4, 16, 64)

#: Marks "`Analysis.fallback_analysis` has not been asked yet" on a `Fitness`, as distinct from
#: `None` ("asked, and the analysis has no fallback").
_UNRESOLVED = "unresolved"


#: How many fits of one search may fail with an error in a process, with none ever succeeding there,
#: before the error is raised (see `Fitness._record_failed_fit`). It is high so that a search in which
#: only a small part of the prior can be fitted is not stopped: if 1 fit in 100 succeeds, the first
#: 1000 all fail with a probability of 4e-5.
FAILED_FITS_BEFORE_RAISE = 1000

#: The fits of every `Fitness` in this process, by its token: the number which failed with an error
#: and whether one succeeded. It is not on the `Fitness`, which a pool may unpickle for every task.
_fit_records = {}

_failed_fit_warning_emitted = False


def _fit_record_from(token):
    return _fit_records.setdefault(token, SimpleNamespace(failed=0, succeeded=False))


def _warn_deprecated_fitness_kwarg(name: str, instead: str):
    """
    Warn, as a ``FutureWarning`` so end users see it, that a deprecated ``Fitness``
    keyword argument was passed.
    """
    warnings.warn(
        f"Fitness({name}=...) is deprecated and will be removed after one release: "
        f"{instead}. Every search now selects its objective through "
        f"`Fitness.objective(kind)` (search-extensibility phase A2).",
        FutureWarning,
        stacklevel=3,
    )


def get_timeout_seconds():

    try:
        return conf.instance["general"]["test"]["lh_timeout_seconds"]
    except KeyError:
        pass

logger = logging.getLogger(__name__)
timeout_seconds = get_timeout_seconds()


def _exception_override() -> bool:
    """
    Whether `general.test.exception_override` is set, which disables assertion checking.

    Read once per `Fitness` rather than per call: the traced assertion penalty branches on this
    with a Python `if`, which must resolve at trace time. A config that never mentions the key
    means no override.
    """
    try:
        return bool(conf.instance["general"]["test"]["exception_override"])
    except KeyError:
        return False

#: Ceiling used when ``general.test.log_likelihood_ceiling`` is absent from the config (e.g. a
#: workspace whose ``general.yaml`` pre-dates the key). ``inf`` -- i.e. the guard is **off** --
#: because the packaged default is off, and a config that never mentions the key must inherit
#: today's default rather than the one that shipped in PyAutoFit 2025.x.
LOG_LIKELIHOOD_CEILING_DEFAULT = float("inf")

#: Set the first time the magnitude guard actually rejects a log likelihood on the numpy path, so
#: the warning below is emitted once per process rather than once per sample. Module level, not
#: per-`Fitness`: a search rebuilds its fitness object on resume, and one warning per run is the
#: point.
_log_likelihood_ceiling_warning_emitted = False


def _warn_log_likelihood_ceiling_fired(log_likelihood, ceiling: float):
    """
    Warn, once per process, that the magnitude guard has rejected a log likelihood.

    The guard is deliberately silent about *which* of the two things it caught: numerical garbage
    (what it exists for), or a legitimate likelihood on a dataset whose noise-map units make
    ``|log_likelihood|`` genuinely enormous (what makes the ceiling unsafe as a default -- see
    `get_log_likelihood_ceiling`). Only the user knows their units, so the warning names the value
    and the ceiling and leaves the judgement to them.

    **Numpy path only.** `Fitness.call` also runs under ``jax.jit`` / ``jax.vmap``, where the
    rejection is an ``xp.where`` on a *tracer*: there is no Python-visible moment at which the guard
    "fires", so this cannot be called, and those paths reject silently by construction. Nor is a
    fire *counter* offered for them -- incrementing one from traced code needs a host callback or a
    donated buffer, which perturbs the very code being profiled and does not survive ``vmap`` /
    ``grad``. A counter that only ever counted the numpy path would read ``0`` on a jitted run that
    rejected every sample, which is worse than no counter at all.
    """
    global _log_likelihood_ceiling_warning_emitted

    if _log_likelihood_ceiling_warning_emitted:
        return

    _log_likelihood_ceiling_warning_emitted = True

    logger.warning(
        f"A log likelihood of {log_likelihood} exceeded the configured magnitude ceiling of "
        f"{ceiling} and was replaced by the resample figure of merit, so the search will not "
        "sample this model. This is usually numerical garbage (e.g. an fp64 Cholesky on a "
        "non-positive-definite matrix), but a log likelihood scales with the noise-map units, so a "
        "badly-scaled dataset can exceed the ceiling legitimately -- check the units before "
        "trusting the rejection. Set general.test.log_likelihood_ceiling higher, or blank to "
        "disable the guard. This warning is issued once per run; JAX-traced runs (jit / vmap) "
        "cannot issue it at all."
    )


def get_log_likelihood_ceiling() -> float:
    """
    The largest ``|log_likelihood|`` a fitness function accepts before treating the value as
    numerical garbage and substituting the resample figure of merit.

    **Off by default.** The packaged ``general.yaml`` ships this blank, so the guard is disabled
    unless a config opts in. It is off because the ceiling is a bare magnitude in *unspecified
    units*: a log likelihood is ``-0.5 * chi_squared - 0.5 * noise_normalization``, and both terms
    scale with the noise map -- ``chi_squared`` as ``noise ** -2``, ``noise_normalization``
    linearly in the number of pixels. A dataset whose noise map is expressed in a small unit can
    therefore produce a *legitimate* log likelihood above any fixed threshold, and every model
    would be silently rejected, leaving the search nothing but the resample sentinel. The guard
    cannot tell that case from the one below, because a magnitude is the only signal it reads.

    What it exists for, when a config does opt in: `Fitness.call` maps ``NaN`` and ``inf`` log
    likelihoods to ``resample_figure_of_merit``, but a *finite* value of, say, ``3e+303`` passes
    straight through and the search accepts it as its best point. That is not hypothetical: a
    non-positive-definite regularization matrix makes an fp64 Cholesky return finite garbage, a
    nested sampler treats it as the peak of the posterior, its shell log evidence explodes to
    ``~1e56`` and the termination criterion never fires -- the run burns its wall clock without ever
    converging. `autolens_profiling` enables the ceiling for exactly this reason (run ``341908_5``);
    a science analysis should enable it only once its own units are known to be safe.

    The value is read **once** from
    ``conf.instance["general"]["test"]["log_likelihood_ceiling"]`` and returned as a static Python
    float, because the guard it feeds runs inside JAX-traced code, where a Python ``if`` on a traced
    value is illegal and the comparison must be a static-vs-traced ``xp.where``.

    A bare ``1e20`` in YAML parses as a *string*, not a float (PyYAML requires a decimal point or a
    signed exponent), so the value is coerced with ``float`` rather than trusted as read.

    Returns
    -------
    The ceiling as a float. ``inf`` disables the guard, which is what an absent, ``null``,
    non-positive or unparseable config entry maps to, since ``abs(x) > inf`` is never true.
    """
    try:
        ceiling = conf.instance["general"]["test"]["log_likelihood_ceiling"]
    except KeyError:
        return LOG_LIKELIHOOD_CEILING_DEFAULT

    if ceiling is None:
        return float("inf")

    try:
        ceiling = float(ceiling)
    except (TypeError, ValueError):
        logger.warning(
            f"general.test.log_likelihood_ceiling = {ceiling!r} could not be read as a float. "
            "The log likelihood magnitude guard is disabled for this run."
        )
        return float("inf")

    if not ceiling > 0.0:
        logger.warning(
            f"general.test.log_likelihood_ceiling = {ceiling} is not positive, so every log "
            "likelihood would be rejected. The log likelihood magnitude guard is disabled for "
            "this run."
        )
        return float("inf")

    return ceiling


class Fitness:
    def __init__(
        self,
        model : AbstractPriorModel,
        analysis : Analysis,
        paths : Optional[AbstractPaths] = None,
        fom_is_log_likelihood: bool = True,
        resample_figure_of_merit: float = None,
        convert_to_chi_squared: bool = False,
        store_history: bool = False,
        use_jax_vmap : Optional[bool] = None,
        use_jax_jit : Optional[bool] = None,
        batch_size : Optional[int] = None,
        lh_batch_size : Optional[int] = None,
        latent_batch_size : Optional[int] = None,
        iterations_per_quick_update: Optional[int] = None,
        background_quick_update: bool = False,
        live_visual_update: bool = False,
        gradient_mode: Optional[str] = None,
        batched: bool = False,
        compile: bool = True,
        compiled_objectives: Optional[CompiledObjectives] = None,
        reject_invalid_models: bool = True,
    ):
        """
        Interfaces with any non-linear search to fit the model to the data and return a log likelihood via
        the analysis.

        The interface of a non-linear search and fitness function is summarised as follows:

        1) The non-linear search samples a new set of model parameters, which are passed to the fitness
        function's `__call__` method.

        2) The list of parameter values are mapped to an instance of the model.

        3) The instance is passed to the analysis class's log likelihood function, which fits the model to the
        data and returns the log likelihood.

        4) A final figure-of-merit is computed and returned to the non-linear search, which is either the log
        likelihood or log posterior (e.g. adding the log prior to the log likelihood).

        Certain searches (commonly nested samplers) require the parameters to be mapped from unit values to physical
        values, which is performed internally by the fitness object in step 2.

        Certain searches require the returned figure of merit to be a log posterior (often MCMC methods) whereas
        others require it to be a log likelihood (often nested samples which account for priors internally) in step 4.
        Which values is returned by the `fom_is_log_likelihood` bool.

        Some searches require a chi-squared value (which they minimized), given by the log likelihood multiplied
        by -2.0. This is returned by the fitness if the `convert_to_chi_squared` bool is `True`.

        If a model-fit raises an exception or returns a `np.nan`, a `resample_figure_of_merit` value is returned
        instead. The appropriate value depends on the search, but is typically either `None`, `-np.inf` or `1.0e99`.
        All values indicate to the non-linear search that the model-fit should be resampled or ignored.

        Many searches do not store the history of the parameters and log likelihood values, often to save
        memory on large model-fits. However, this can be useful, for example to plot the results of a model-fit
        versus iteration number. If the `store_history` bool is `True`, the parameters and log likelihoods are stored
        in the `parameters_history_list` and `figure_of_merit_history_list` attribute of the fitness object.

        Parameters
        ----------
        analysis
            An object that encapsulates the data and a log likelihood function which fits the model to the data
            via the non-linear search.
        model
            The model that is fitted to the data, which is used by the non-linear search to create instances of
            the model that are fitted to the data via the log likelihood function.
        paths
            The paths of the search, which if the search is being resumed from an old run is used to check that
            the likelihood function has not changed from the previous run.
        fom_is_log_likelihood
            If `True`, the figure of merit returned by the fitness function is the log likelihood. If `False`, the
            figure of merit is the log posterior.
        resample_figure_of_merit
            The figure of merit returned if the model-fit raises an exception or returns a `np.nan`.
        convert_to_chi_squared
            If `True`, the figure of merit returned is the log likelihood multiplied by -2.0, such that it is a
            chi-squared value that is minimized.
        store_history
            If `True`, the parameters and log likelihood values of every model-fit are stored in lists.
        gradient_mode
            How `grad` differentiates the likelihood: `"reverse"` (`jax.grad`) or `"forward"` (`jax.jacfwd`
            over the flat parameter vector). `None` (default) uses the analysis's declared
            `Analysis.gradient_mode`. See `autofit.jax.gradient`.
        batched
            If `True`, `__call__` / `call_wrap` evaluate a batch of parameter vectors at once (the `"batched"`
            objective); a single vector is promoted to a batch of one. Otherwise they evaluate one vector (the
            `"scalar"` objective).
        compile
            On a JAX analysis the objectives are lazily jitted (compiled on their first call). `False` is the
            debugging escape hatch: every objective then runs eagerly, op by op. Ignored on numpy.
        compiled_objectives
            Compiled objectives kept from earlier fits of the same analysis, given to the factor searches of
            an EP run (`autofit.non_linear.compile_cache`). Only an objective that returns the log likelihood
            is taken from it. `None` (default) compiles this `Fitness`'s own.
        reject_invalid_models
            Whether a JAX analysis returns the resample figure of merit for parameters that a class of the
            model declares invalid with `__model_valid__` (`autofit.mapper.prior_model.constraint`). NumPy
            always rejects them, because the class raises. `False` for the minimizers that follow the
            gradient of the likelihood, which keep their points valid themselves.
        lh_batch_size
            The likelihood batch width: how many model evaluations the search sends the batched objective at
            once, which is what drives VRAM use. Nautilus sets it to `n_batch`; `Analysis.print_vram_use`
            profiles at it.
        latent_batch_size
            How many samples `Analysis.compute_latent_samples` evaluates per batched call when the latent
            samples are computed at the end of a fit. `None` uses that function's default.
        batch_size
            Deprecated: it named both widths above. Passing it raises a `DeprecationWarning` and sets
            `latent_batch_size`, and `lh_batch_size` too when that is not passed. Reading `fitness.batch_size`
            returns `lh_batch_size`.
        use_jax_vmap
            Deprecated alias of `batched`.
        use_jax_jit
            Deprecated and without effect: a JAX analysis is always jitted unless `compile=False`. `False`
            maps to `compile=False` for one release.
        """

        self.analysis = analysis
        self.model = model
        self.paths = paths
        self.fom_is_log_likelihood = fom_is_log_likelihood

        self.resample_figure_of_merit = resample_figure_of_merit or -self._xp.inf

        # Static Python float, read once here rather than per-call: `call` compares it against a
        # traced value under `jax.jit` / `jax.vmap`, which requires the ceiling to be a compile-time
        # constant.
        self.log_likelihood_ceiling = get_log_likelihood_ceiling()

        self._set_traced_assertions()

        self.reject_invalid_models = reject_invalid_models
        self._set_traced_validity()

        self.convert_to_chi_squared = convert_to_chi_squared
        self.store_history = store_history

        self.parameters_history_list = []
        self.log_likelihood_history_list = []

        self._prepared_for_fork = False
        self._fit_token = uuid.uuid4().hex

        self._init_fallback_state()

        if use_jax_vmap is not None:
            _warn_deprecated_fitness_kwarg(
                "use_jax_vmap", "pass `batched=` instead (the same meaning)"
            )
            batched = bool(use_jax_vmap)

        if use_jax_jit is not None:
            _warn_deprecated_fitness_kwarg(
                "use_jax_jit",
                "a JAX analysis is always jitted lazily; pass `compile=False` only to "
                "debug eagerly",
            )
            if not use_jax_jit:
                compile = False

        self.batched = bool(batched)
        self.compile = bool(compile)
        self.gradient_mode = validate_gradient_mode(gradient_mode)

        if self.analysis.is_jax:
            from autofit.jax.pytrees import enable_pytrees, register_model

            enable_pytrees()
            register_model(self.model)

        self._compiled_objectives = compiled_objectives
        self._objectives = {}
        self._call = self.objective(BATCHED if self.batched else SCALAR)

        if batch_size is not None:
            warnings.warn(
                "Fitness(batch_size=...) is deprecated: it named two different widths. Pass "
                "`lh_batch_size` for how many likelihood evaluations run at once (VRAM) and "
                "`latent_batch_size` for how many latent samples are computed per call.",
                DeprecationWarning,
                stacklevel=2,
            )
            if latent_batch_size is None:
                latent_batch_size = batch_size
            if lh_batch_size is None:
                lh_batch_size = batch_size

        self.lh_batch_size = lh_batch_size
        self.latent_batch_size = latent_batch_size
        self.iterations_per_quick_update = iterations_per_quick_update
        self.live_visual_update = live_visual_update
        self.quick_update_max_lh_parameters = None
        self.quick_update_max_lh = -self._xp.inf
        self.quick_update_count = 0

        self._background_quick_update = None
        self._live_display = None

        if background_quick_update and self.iterations_per_quick_update is not None:
            from autofit.non_linear.quick_update import BackgroundQuickUpdate

            convert_jax = (
                self.analysis.is_jax
                and not getattr(self.analysis, "supports_jax_visualization", False)
            )

            self._background_quick_update = BackgroundQuickUpdate(
                convert_jax=convert_jax,
                live_visual_update=self.live_visual_update,
            )
        elif self.live_visual_update and self.iterations_per_quick_update is not None:
            # Synchronous quick-update path: BackgroundQuickUpdate is off
            # but the user still asked for live visuals. Manage display
            # surfaces via a standalone LiveDisplay; the rendering itself
            # still runs on the main thread inside `manage_quick_update`.
            from autofit.non_linear.quick_update import LiveDisplay

            self._live_display = LiveDisplay(live_visual_update=True)

        if self.paths is not None:
            self.check_log_likelihood(fitness=self)

        if (
            self.iterations_per_quick_update is not None
            and self._xp.__name__.startswith("jax")
        ):
            self._warmup_visualization()

    def _warmup_visualization(self):
        """Pre-compile the JAX operations used by ``fit_for_visualization``.

        The first call to ``fit_for_visualization`` triggers ~200 small
        per-function JAX JIT compilations (one per profile method per
        decorator). Running them here moves that cost to search setup
        so every quick update during sampling is fast.

        An analysis that defines neither ``fit_from`` nor its own
        ``fit_for_visualization`` (a plain ``af.Analysis`` with only a likelihood)
        has no fit to pre-compile, so there is nothing to warm up. An `AnalysisFactor`
        or `FactorGraphModel` does not forward `fit_from`, so it is not warmed up either
        and its first quick update compiles.
        """
        if not self._has_fit_for_visualization:
            logger.info(
                f"No visualization warm-up: {type(self.analysis).__name__} has no "
                "`fit_from` to compile."
            )
            return

        logger.info(
            "Warming up visualization (one-time JAX compilation)..."
        )
        try:
            instance = self.model.instance_from_prior_medians()
            fit = self.analysis.fit_for_visualization(instance=instance)
            _ = fit.model_data
        except Exception as e:
            logger.warning(
                "Visualization warm-up failed (non-fatal); "
                f"first quick update may be slow. Cause: {type(e).__name__}: {e}"
            )
        else:
            logger.info("Visualization warm-up complete.")

    @property
    def _has_fit_for_visualization(self) -> bool:
        """
        Whether the analysis can build the fit ``_warmup_visualization`` pre-compiles:
        the default ``Analysis.fit_for_visualization`` only delegates to ``fit_from``,
        which not every analysis defines.
        """
        from autofit.non_linear.analysis.analysis import Analysis
        from autofit.non_linear.analysis.model_analysis import ModelAnalysis

        analysis = self.analysis
        while isinstance(analysis, ModelAnalysis):
            analysis = analysis.analysis

        method = getattr(type(analysis), "fit_for_visualization", None)
        if method is not Analysis.fit_for_visualization:
            return True
        return hasattr(analysis, "fit_from")

    def prepare_for_fork(self):
        """Run the likelihood once in this (the parent) process before a search forks workers.

        Native libraries that initialise lazily must be initialised in the parent before it
        forks, or every forked worker initialises them at the same time on its first likelihood
        call -- and that can segfault. numba is the case that bites: since PyAutoArray made
        `import numba` lazy (2026.8.20.1), a likelihood whose setup ran no numba in the parent
        (e.g. an interferometer fit with NUFFT preprocessing and NumPy meshes) imports numba and
        LLVM-compiles its first functions inside every worker at once, and with 16 or more
        Nautilus workers they die by SIGSEGV in llvmlite (RAL, PyAutoArray#654). One call here
        initialises them once, and also moves the numba compile out of N workers into a single
        parent call that every forked worker inherits.

        The call goes straight to `call`, bypassing `call_wrap`, so it is not recorded into
        `store_history` or counted towards quick updates. It runs once per `Fitness` (a flag
        that survives pickling, so a worker never repeats it), is a no-op for a JAX analysis
        (which never forks likelihood workers), and a failure only logs a warning: the fit
        itself will raise the real error if the likelihood is genuinely broken.
        """
        if self._is_jax or getattr(self, "_prepared_for_fork", False):
            return

        self._prepared_for_fork = True

        logger.info(
            "Running the likelihood once before forking workers (initialises lazily "
            "loaded native libraries, e.g. numba, in the parent)..."
        )
        try:
            self.call(self.model.physical_values_from_prior_medians)
        except Exception as e:
            logger.warning(
                f"Likelihood warm-up before forking workers failed (non-fatal): {e!r}. "
                f"Forked workers will initialise native libraries themselves."
            )
        else:
            logger.info("Likelihood warm-up before forking workers complete.")

        # A likelihood that returns early (e.g. a resampled model) may never reach its
        # numba code, so import numba here too: importing it in the parent is on its
        # own enough to stop forked workers from initialising it all at once.
        try:
            import numba  # noqa: F401
        except ImportError:
            pass

    @property
    def _xp(self):
        return self.analysis._xp

    @property
    def _is_jax(self) -> bool:
        """
        Whether the array backend is JAX, and therefore whether `call` may be running on tracers.

        Read by the log-likelihood magnitude guard, which warns from Python and so must stay on the
        numpy path — under `jax.jit` / `jax.vmap` a Python branch on a traced value is illegal.
        """
        return self._xp.__name__.startswith("jax")

    def call(self, parameters):
        """
        A private method that calls the fitness function with the given parameters and additional keyword arguments.
        This method is intended for internal use only.

        Model assertions (`AbstractPriorModel.add_assertion`) are enforced here too, and how
        depends on the backend. On numpy `instance_from_vector` raises a `FitException` and the
        `except` below returns `resample_figure_of_merit`. Under JAX a `raise` cannot happen
        inside a trace, so the instance is built with `ignore_assertions=True` and the assertions
        -- gathered from the whole model tree once, in `__init__`, so a child-attached assertion
        is enforced exactly as it is on numpy -- are instead evaluated as a **traced boolean** by
        `assertions_satisfied_from_vector` and applied with an `xp.where` to the **final figure of
        merit**, mapping a violating model to `resample_figure_of_merit`. Applying it at the end
        is what makes the two backends agree exactly: numpy returns its sentinel from an early
        `return`, before the log prior is added and before the chi-squared multiply. That
        makes the JAX path exception-free as required, at the cost of the same **value-only**
        caveat the NaN guards carry below: under `jax.grad` the `where` still differentiates the
        rejected branch. Whether the penalty is applied at all is a static Python bool decided in
        `__init__`, so the branch resolves at trace time under `jax.jit` / `jax.vmap`.

        A model class that rejects parameters by raising in its constructor cannot do so inside a trace either.
        If it declares the rule as `__model_valid__`, it is applied in the same way as an assertion.

        The NaN/inf/magnitude guards below protect the **value only, never the gradient**.

        A model whose likelihood is NaN, inf, or larger in magnitude than `self.log_likelihood_ceiling` is mapped
        to `resample_figure_of_merit`, so searches that read only the figure of merit (nested samplers, MCMC) get
        the resample sentinel and never select the point. The magnitude ceiling exists because the NaN/inf checks
        miss the failure mode that actually kills long runs: an fp64 Cholesky on a non-positive-definite matrix
        returns *finite* garbage (log likelihoods up to `3e+303`), which a nested sampler happily accepts as its
        best point and then never terminates on. It is **off unless a config opts in** — the threshold is a bare
        magnitude and a log likelihood scales with the noise-map units, so a fixed ceiling can reject a legitimate
        fit (`get_log_likelihood_ceiling` carries the argument). It is a static Python float, so the default `inf`
        makes the `where` a no-op and the comparison stays legal under `jax.jit` / `jax.vmap`. When it does fire,
        the numpy path warns once per process; the traced paths cannot warn at all. Gradient
        consumers get no such protection: under `jax.grad`, reverse-mode differentiates *both* branches of an
        `xp.where` and multiplies the unselected one by zero, so if the likelihood's derivative is also non-finite
        the guard yields `0 * NaN = NaN` and the returned gradient is NaN even though the value looks handled.

        This bites only when the masked branch's *derivative* is non-finite — not merely its value. `sqrt(x)` at
        x < 0 and `cholesky(A)` for non-positive-definite `A` are NaN in both value and derivative, so they trigger
        it; `log(x)` at x < 0 is NaN in value but its derivative `1/x` stays finite, so it does not.

        A guard here **cannot** repair this. By the time this method receives `log_likelihood` the non-finite
        derivative is already recorded on the autodiff tape, and no transformation of the output can remove it —
        an output-side "double-where" does not work. Gradient-safety must be established at the site that creates
        the NaN, by never *evaluating* the offending operation at the invalid input.

        See autolens_workspace_developer#104, where this was diagnosed, and
        `autofit_workspace_test/scripts/jax_assertions/fitness_nan_gradient_contract.py`, which pins the behaviour
        described here.

        Parameters
        ----------
        parameters
            The parameters (typically a list) chosen by a non-linear search, which are mapped to an instance of the
            model via its priors and fitted to the data.
        kwargs
            Additional key-word arguments that may be necessary for specific non-linear searches.

        Returns
        -------
        The figure of merit returned to the non-linear search, which is either the log likelihood or log posterior.
        """
        # `None` on the numpy path, and on the JAX path when the model has no assertions: a Python
        # `is None` on it below is therefore a static branch, legal under `jax.jit` / `jax.vmap`.
        assertions_satisfied = None

        if self._is_jax:

            # Get instance from model. Assertions are skipped here because they signal failure by
            # raising, which is illegal inside a trace; they are applied below as a traced value.
            instance = self.model.instance_from_vector(
                vector=parameters, ignore_assertions=True, xp=self._xp
            )

            # Evaluate log likelihood (must be side-effect free and exception-free)
            log_likelihood = self.analysis.log_likelihood_function(instance=instance)

            assertions_satisfied = Fitness._traced_rules_satisfied_from(
                self, parameters
            )

        else:

            try:
                instance = self.model.instance_from_vector(vector=parameters, xp=self._xp)
                log_likelihood = self.analysis.log_likelihood_function(instance=instance)
            except exc.FitException as e:
                Fitness._record_failed_fit(self, error=e)
                return self.resample_figure_of_merit

            Fitness._record_successful_fit(self)

        # Penalize NaNs in the log-likelihood. Value-only: under jax.grad these `where`s still differentiate the
        # masked branch, so a non-finite derivative propagates as `0 * NaN = NaN`. See the contract in the
        # docstring above -- gradient-safety belongs at the site that creates the NaN, not here.
        log_likelihood = self._xp.where(self._xp.isnan(log_likelihood), self.resample_figure_of_merit, log_likelihood)
        log_likelihood = self._xp.where(self._xp.isinf(log_likelihood), self.resample_figure_of_merit, log_likelihood)

        # Penalize finite-but-impossible log-likelihoods (e.g. 3e+303 out of an fp64 Cholesky on a
        # non-positive-definite matrix), which the isnan/isinf guards above let through. Same
        # value-only caveat. The ceiling is a static float, and it is `inf` unless a config opts in
        # (see `get_log_likelihood_ceiling`), so by default this is a no-op; when it is set, the
        # resample sentinels (-inf, -1e99, -1e30) map to themselves.
        raw_log_likelihood = log_likelihood

        over_ceiling = self._xp.abs(log_likelihood) > self.log_likelihood_ceiling

        log_likelihood = self._xp.where(
            over_ceiling,
            self.resample_figure_of_merit,
            log_likelihood,
        )

        # Tell the user the first time the guard actually rejects something, because a rejection is
        # indistinguishable from "the model is bad" from inside the search. Numpy path only:
        # `over_ceiling` is a tracer under jit / vmap, so a Python `if` on it is illegal there and
        # those runs reject silently (documented in `_warn_log_likelihood_ceiling_fired`). The
        # ceiling test comes first so the default (disabled) config short-circuits before touching
        # the array at all, and `_warning_emitted` takes this off the hot path after the first fire.
        if (
            self.log_likelihood_ceiling != np.inf
            and not _log_likelihood_ceiling_warning_emitted
            and not self._is_jax
        ):
            if bool(np.any(over_ceiling)):
                _warn_log_likelihood_ceiling_fired(
                    log_likelihood=raw_log_likelihood,
                    ceiling=self.log_likelihood_ceiling,
                )

        return Fitness._figure_of_merit_from(
            self, log_likelihood, parameters, assertions_satisfied
        )

    def _record_successful_fit(self):
        """
        Record, on NumPy, that a fit of this search did not fail, after which none that fails is raised.
        """
        token = getattr(self, "_fit_token", None)
        if token is not None:
            _fit_record_from(token).succeeded = True

    def _record_failed_fit(self, error):
        """
        Record, on NumPy, a fit which is resampled because of an error, which is the `__cause__` of the
        `FitException` (a broken assertion or an invalid model has none and is not recorded).

        The error may be of these parameters only, or of every fit, e.g. because of a wrong setting. The
        search would never end in the second case, so:

        - The first error in a process is logged as a warning.
        - The original error is raised after `FAILED_FITS_BEFORE_RAISE` of them, if no fit of this search
          has succeeded in this process.
        """
        global _failed_fit_warning_emitted

        cause = error.__cause__
        token = getattr(self, "_fit_token", None)

        if cause is None or token is None:
            return

        if not _failed_fit_warning_emitted:
            _failed_fit_warning_emitted = True
            logger.warning(
                f"A fit failed with {type(cause).__name__}: {cause}\n"
                f"The search draws another sample instead. This is logged once per process. If no fit "
                f"succeeds, the error is raised after {FAILED_FITS_BEFORE_RAISE} fits."
            )

        record = _fit_record_from(token)

        if record.succeeded:
            return

        record.failed += 1

        if record.failed >= FAILED_FITS_BEFORE_RAISE:
            logger.error(
                f"The first {record.failed} fits of this search all failed, so it is stopped with the "
                f"error of the last one."
            )
            record.failed = 0
            raise cause

    def _traced_rules_satisfied_from(self, parameters):
        """
        Whether `parameters` meet the assertions of the model and are valid for its classes, as
        a traced value, or `None` if neither is to be applied.
        """
        satisfied = None

        if self._apply_assertions_traced:
            satisfied = self.model.assertions_satisfied_from_vector(
                parameters,
                xp=self._xp,
                assertions=self._traced_assertions,
            )

        if self._apply_validity_traced:
            is_valid = self.model.is_valid_from_vector(
                parameters, xp=self._xp, models=self._traced_validity_models
            )
            satisfied = (
                is_valid
                if satisfied is None
                else self._xp.logical_and(satisfied, is_valid)
            )

        return satisfied

    def _figure_of_merit_from(
        self, log_likelihood, parameters, assertions_satisfied=None
    ):
        """
        The last part of `call`: the figure of merit of a log likelihood whose invalid values
        have been replaced.

        Parameters
        ----------
        log_likelihood
            The log likelihood of `parameters`.
        parameters
            One vector of physical parameters.
        assertions_satisfied
            Whether `parameters` meet the assertions of the model and are valid for its classes
            (`_traced_rules_satisfied_from`), or `None` if that is not to be applied here.
        """
        if self.fom_is_log_likelihood:
            figure_of_merit = log_likelihood
        else:
            # Ensure prior list is compatible with JAX (must return a JAX array, not list)
            log_prior_array = self._xp.array(self.model.log_prior_list_from_vector(vector=parameters, xp=self._xp))
            figure_of_merit = log_likelihood + self._xp.sum(log_prior_array)

        # Convert to chi-squared scale if requested
        if self.convert_to_chi_squared:
            figure_of_merit *= -2.0

        # Reject models that violate an assertion, *after* the conversions above. The numpy path
        # returns `resample_figure_of_merit` from an early `return`, so neither the log prior nor
        # the chi-squared multiply ever touches its sentinel; applying this to the log likelihood
        # instead would let both rewrite it here, and `convert_to_chi_squared` flips its sign --
        # turning the most-rejected point in the space into the most attractive one for a
        # minimizer. Same value-only caveat as the guards above.
        if assertions_satisfied is not None:
            figure_of_merit = self._xp.where(
                assertions_satisfied,
                figure_of_merit,
                self.resample_figure_of_merit,
            )

        return figure_of_merit

    def log_likelihood_from(self, figure_of_merit, parameters):
        """
        Invert the figure-of-merit convention to recover the log likelihood.

        `call` maps a log likelihood to the figure of merit (FoM) the search consumes: it adds the summed log prior
        when `fom_is_log_likelihood` is `False` (giving a log posterior) and multiplies by `-2.0` when
        `convert_to_chi_squared` is `True` (giving a chi-squared). This method applies the exact inverse, so any
        code holding a FoM can get back the log likelihood on the scale that `Samples` persist.

        Both callers need that inverse. `call_wrap` uses it for the quick-update / history bookkeeping, which is
        defined on log likelihoods. `check_log_likelihood` uses it to compare a freshly computed value against the
        log likelihood stored in a previous run's samples summary; without it, that check compares a stored log
        likelihood against a value in the search's own FoM convention and every resume of a non-log-likelihood
        search (e.g. `MultiStartAdam`, `LBFGS`, `Emcee`) fails its sanity check on an unchanged likelihood
        function.

        Parameters
        ----------
        figure_of_merit
            The figure of merit returned by `call`, in this fitness's own convention.
        parameters
            The parameter vector the figure of merit was computed for, needed to evaluate the log priors that
            `fom_is_log_likelihood=False` folded in.

        Returns
        -------
        The log likelihood, on the same scale as `Sample.log_likelihood`.
        """
        if self.convert_to_chi_squared:
            log_likelihood = -0.5 * figure_of_merit
        else:
            log_likelihood = figure_of_merit

        if not self.fom_is_log_likelihood:
            log_prior_list = np.array(self.model.log_prior_list_from_vector(vector=parameters, xp=np))
            log_prior_sum = np.sum(log_prior_list)
            # A non-finite prior sum marks a rejected out-of-support point (the strict
            # priors return -inf outside their bounds, PyAutoFit#1489). The figure of
            # merit there is -inf too, and subtracting -inf from -inf is NaN — keep the
            # -inf so history / quick-update bookkeeping stays comparable.
            if np.isfinite(log_prior_sum):
                log_likelihood = log_likelihood - log_prior_sum

        return log_likelihood

    def call_wrap(self, parameters):
        """
        Wrapper around a JAX-jitted likelihood function that optionally stores
        the history of evaluated parameters and likelihood values.

        Depending on whether the figure of merit
        (FoM) is defined as a log-likelihood (`self.fom_is_log_likelihood`), it
        either uses the FoM directly or subtracts the summed log-prior to obtain
        the log-likelihood.

        If `self.store_history` is True, both the input parameters and the
        corresponding log-likelihood are appended to internal history lists
        (`self.parameters_history_list`, `self.log_likelihood_history_list`).

        When the analysis offers a fallback (`Analysis.fallback_analysis`), every row that came
        back as the resample figure of merit is re-scored through it before anything is booked,
        so history, quick updates and the search itself see the rescued value (`_rescue`).

        Parameters
        ----------
        parameters
            A vector of model parameters to evaluate.

        Returns
        -------
        float
            The computed figure of merit for the input parameters. This is either
            the log-likelihood itself or another objective function value,
            depending on configuration.
        """

        if self.batched:
            if len(np.array(parameters).shape) == 1:
                parameters = np.array(parameters)[None, :]

        if self._is_jax:
            # One dtype and one container for every caller: a jitted objective is cached
            # on the pytree structure and dtype of its input, so a Python list from the
            # initializer and an ndarray from the sampler would otherwise be two compiles.
            parameters = np.asarray(parameters, dtype=float)

        if self._pads_to_batch_size and parameters.shape[0] not in (0, self.batch_size):
            # XLA specialises the batched objective on its leading dimension, so every
            # distinct batch length (a sampler's ragged tail, a one-row summary call)
            # would be another trace and compile. Sweep the batch in `batch_size`-wide
            # chunks, the ragged last one padded and its padded rows dropped, so every
            # call compiles at the one shape `(batch_size, n_dim)` (PyAutoFit#1811).
            # The chunks stay numpy, as the unchunked call's input is: a jax array
            # input is cached apart from a numpy one, so would be a second compile.
            figure_of_merit = evaluate_in_chunks(
                self._call, parameters, self.batch_size, xp=np
            )
            compiled_width = self.batch_size
        else:
            figure_of_merit = self._call(parameters)
            compiled_width = parameters.shape[0] if self.batched else 0

        if self._is_jax:
            # The input shape the jitted objective now holds a compiled program for, so
            # `time_figure_of_merit` can time the likelihood without a new compile.
            self._compiled_width = compiled_width

        if self._is_jax and not self.batched:
            figure_of_merit = float(figure_of_merit)

        if self._fallback_analysis() is not None:
            figure_of_merit = self._rescue(
                parameters=parameters, figure_of_merit=figure_of_merit
            )

        self._record(parameters=parameters, figure_of_merit=figure_of_merit)

        return figure_of_merit

    @property
    def _pads_to_batch_size(self) -> bool:
        """
        Whether `call_wrap` evaluates every batch at the one shape `(batch_size, n_dim)`.

        True for a JAX analysis on the batched objective when the search fixed a batch
        width (Nautilus passes `batch_size=n_batch`): a jitted objective compiles once per
        input shape, so batches of other lengths are chunked and padded to that width.
        """
        return bool(self._is_jax and self.batched and self.batch_size)

    def time_figure_of_merit(self, parameters) -> Optional[float]:
        """
        The seconds one likelihood evaluation takes, measured at ``parameters`` for the
        search summary, without compiling anything new on JAX.

        Whichever branch times it, the bookkeeping of `call_wrap` (fallback rescue, quick
        update, history) runs once for ``parameters``, as for any other call, so the search
        sees the same side effects as before.

        - **numpy**, or a `Fitness` that stores its history (whose history the search may
          turn into samples): one `call_wrap`, timed, as before.
        - **JAX, scalar objective**: one `call_wrap`, timed, if the search has already
          called the scalar objective (so its one input shape is compiled).
        - **JAX, batched objective**: ``parameters`` is tiled to the batch width the
          search last called with, the already-compiled batched objective is called once
          and the time is divided by the width. A batch of one would be a new input shape,
          so a full retrace and XLA compile of the likelihood, and the compile would be
          timed as the "evaluation" (PyAutoFit#1852).

        Returns `None` on JAX when the objective has not been compiled by a search call
        (e.g. a device-loop search that drives the objectives directly): timing it would
        compile it, so the caller should fall back to the sampler's own timing.
        """
        if not self._is_jax or self.store_history:
            start = time.time()
            figure_of_merit = self.call_wrap(parameters)
            # account for asynchronous JAX calls
            np.array(figure_of_merit)
            return time.time() - start

        width = self.__dict__.get("_compiled_width")

        if width is None:
            return None

        if not self.batched:
            start = time.time()
            self.call_wrap(parameters)
            return time.time() - start

        import jax

        row = np.asarray(parameters, dtype=float).reshape(1, -1)
        batch = np.tile(row, (width, 1))

        start = time.time()
        figure_of_merit = jax.block_until_ready(self._call(batch))
        seconds = time.time() - start

        figure_of_merit = figure_of_merit[:1]

        if self._fallback_analysis() is not None:
            figure_of_merit = self._rescue(parameters=row, figure_of_merit=figure_of_merit)

        self._record(parameters=row, figure_of_merit=figure_of_merit)

        return seconds / width

    def call_wrap_value_and_grad(self, parameters):
        """
        The host-side `(figure_of_merit, gradient)` wrapper of the `"value_and_grad"` objective.

        The counterpart of `call_wrap` for a gradient-based backend that drives a scalar objective
        from Python (scipy's `minimize(jac=True)` in `BFGS` / `LBFGS`): the value and the exact
        gradient come from one jitted call, and the value is booked exactly as `call_wrap` books it
        (quick updates, `store_history`), so a gradient-driven run keeps its history and quick
        updates instead of bypassing them.

        Parameters
        ----------
        parameters
            One parameter vector.

        Returns
        -------
        The figure of merit as a Python float and its gradient as a float64 numpy array.
        """
        parameters = np.asarray(parameters, dtype=float)

        figure_of_merit, gradient = self.objective(VALUE_AND_GRAD)(parameters)

        figure_of_merit = float(figure_of_merit)
        gradient = np.asarray(gradient, dtype=float)

        if self._fallback_analysis() is not None:
            self.fallback_counts["evaluated"] += 1
            if self._is_resampled(figure_of_merit):
                self.fallback_counts["sent"] += 1
                fallback_value, fallback_gradient = self.fallback_fitness.objective(
                    VALUE_AND_GRAD
                )(parameters)
                fallback_value = float(fallback_value)
                if self._is_resampled(fallback_value):
                    self.fallback_counts["resampled"] += 1
                else:
                    self.fallback_counts["rescued"] += 1
                    figure_of_merit = fallback_value
                    gradient = np.asarray(fallback_gradient, dtype=float)

        self._record(parameters=parameters, figure_of_merit=figure_of_merit)

        return figure_of_merit, gradient

    def _init_fallback_state(self):
        """
        Set the fallback-analysis attributes to "not asked yet" with zeroed counters.

        Called from `__init__`, and from `__setstate__` for a `Fitness` pickled before the
        fallback hook existed. The analysis is only asked for its fallback on the first
        `call_wrap` (`_fallback_analysis`), and the fallback `Fitness` is only built when a row
        first needs it (`fallback_fitness`), so a run that never sees a resampled row compiles
        nothing extra.
        """
        self._fallback_analysis_cache = _UNRESOLVED
        self._fallback_fitness = None
        self._is_fallback = False
        self.fallback_counts = {"evaluated": 0, "sent": 0, "rescued": 0, "resampled": 0}

    def _fallback_analysis(self):
        """
        The analysis's `Analysis.fallback_analysis`, asked once and cached; `None` when it has
        none, and always `None` on a fallback `Fitness` itself (one level only: a fallback's own
        fallback is ignored).
        """
        if self.__dict__.get("_is_fallback", False):
            return None

        cache = self.__dict__.get("_fallback_analysis_cache", _UNRESOLVED)

        if isinstance(cache, str) and cache == _UNRESOLVED:
            fallback_analysis = getattr(self.analysis, "fallback_analysis", None)
            cache = fallback_analysis() if callable(fallback_analysis) else None
            self._fallback_analysis_cache = cache

        return cache

    @property
    def fallback_fitness(self) -> Optional["Fitness"]:
        """
        The `Fitness` that re-scores resampled rows through the analysis's fallback, built on
        first use and cached; `None` when the analysis offers no fallback.

        It is a copy of this `Fitness` with the fallback analysis swapped in and fresh objective
        caches, so it shares every figure-of-merit convention (log likelihood or posterior,
        chi-squared, resample value, assertions, ceiling) and has its own objectives (an EP
        factor keeps them for its next search, like those of the primary). Its objectives are
        called directly, never through its `call_wrap`, so it records no history and drives no
        quick update: the primary `Fitness` books the rescued value.
        """
        fallback_analysis = self._fallback_analysis()

        if fallback_analysis is None:
            return None

        if self.__dict__.get("_fallback_fitness") is None:
            fallback = copy.copy(self)
            fallback.analysis = fallback_analysis
            fallback.__dict__.pop("_grad", None)
            fallback._objectives = {}
            # `__getstate__`, which the copy goes through, leaves it out.
            fallback._compiled_objectives = self.__dict__.get("_compiled_objectives")
            fallback._is_fallback = True
            fallback._fallback_analysis_cache = None
            fallback._fallback_fitness = None
            fallback.fallback_counts = {
                "evaluated": 0, "sent": 0, "rescued": 0, "resampled": 0
            }
            fallback._call = fallback.objective(BATCHED if self.batched else SCALAR)
            self._fallback_fitness = fallback

        return self._fallback_fitness

    def _is_resampled(self, figure_of_merit):
        """
        Which figures of merit are the resample sentinel: non-finite, or equal to the resample
        figure of merit as `call` returns it. A chi-squared search sees it multiplied by -2 when the
        likelihood was NaN, and unmultiplied from the `FitException` and assertion paths, so both
        are recognised.

        A log-posterior search adds the log prior to the sentinel; for the finite sentinels
        (-1e99, -1e30) that sum rounds back to the sentinel itself, and -inf stays -inf.
        """
        figure_of_merit = np.asarray(figure_of_merit, dtype=float)

        sentinel = self.resample_figure_of_merit

        resampled = ~np.isfinite(figure_of_merit) | (figure_of_merit == sentinel)

        if self.convert_to_chi_squared:
            resampled = resampled | (figure_of_merit == -2.0 * sentinel)

        return resampled

    def _rescue(self, parameters, figure_of_merit):
        """
        Re-score the rows of `figure_of_merit` that came back as the resample sentinel through
        the fallback `Fitness`, and write back every value the fallback could score.

        Batched: the flagged rows are evaluated together, padded on JAX to the next of
        `FALLBACK_WIDTHS` (chunks of the largest above it). Scalar: the one row. A row the
        fallback also resamples keeps its sentinel. When no row is flagged `figure_of_merit` is
        returned unchanged (same object, same type).
        """
        resampled = self._is_resampled(figure_of_merit)

        n_rows = int(resampled.size)
        n_flagged = int(np.sum(resampled))

        self.fallback_counts["evaluated"] += n_rows

        if n_flagged == 0:
            return figure_of_merit

        self.fallback_counts["sent"] += n_flagged

        fallback = self.fallback_fitness

        if not self.batched:
            fallback_value = fallback._call(parameters)
            if self._is_jax:
                fallback_value = float(fallback_value)
            if self._is_resampled(fallback_value):
                self.fallback_counts["resampled"] += 1
                return figure_of_merit
            self.fallback_counts["rescued"] += 1
            return fallback_value

        rows = np.nonzero(resampled)[0]
        flagged_parameters = np.asarray(parameters, dtype=float)[rows]

        if self._is_jax:
            width = next(
                (w for w in FALLBACK_WIDTHS if w >= n_flagged), FALLBACK_WIDTHS[-1]
            )
            fallback_values = evaluate_in_chunks(
                fallback._call, flagged_parameters, batch_size=width, xp=np
            )
        else:
            fallback_values = fallback._call(flagged_parameters)

        fallback_values = np.asarray(fallback_values, dtype=float)

        valid = ~self._is_resampled(fallback_values)

        self.fallback_counts["rescued"] += int(np.sum(valid))
        self.fallback_counts["resampled"] += int(np.sum(~valid))

        figure_of_merit = np.array(figure_of_merit, dtype=float)
        figure_of_merit[rows[valid]] = fallback_values[valid]

        return figure_of_merit

    def log_fallback_counts(self, final: bool = False):
        """
        Log how many rows the fallback analysis re-scored, rescued and left resampled.

        Called at every quick update and once when the search finishes; silent when the analysis
        offers no fallback or no row has needed it yet.
        """
        counts = self.__dict__.get("fallback_counts")

        if not counts or counts["sent"] == 0:
            return

        logger.info(
            f"Fallback analysis{' (end of search)' if final else ''}: "
            f"{counts['sent']} of {counts['evaluated']} likelihood evaluations came back "
            f"resampled from the primary analysis; the fallback rescued {counts['rescued']}, "
            f"{counts['resampled']} stay resampled."
        )

    def _record(self, parameters, figure_of_merit):
        """
        The per-evaluation bookkeeping of `call_wrap`: convert the figure of merit back to a log
        likelihood, feed the quick update and append to the history.

        Both consumers are optional, and with neither active (the default: quick updates
        off, no history) nothing here is needed, so the conversion -- which re-evaluates
        the log priors on the host for a log-posterior search -- is skipped. That keeps
        `call_wrap` on a jitted objective close to the jitted call's own cost.
        """
        if not self.store_history and (
            self.iterations_per_quick_update is None
            or self.iterations_per_quick_update >= ITERATIONS_NEVER
        ):
            return

        log_likelihood = self.log_likelihood_from(
            figure_of_merit=figure_of_merit, parameters=parameters
        )

        self.manage_quick_update(parameters=parameters, log_likelihood=log_likelihood)

        if self.store_history:

            self.parameters_history_list.append(np.array(parameters))
            self.log_likelihood_history_list.append(np.array(log_likelihood))

    def manage_quick_update(self, parameters, log_likelihood):
        """
        Manage quick updates during the non-linear search.

        A "quick update" is a lightweight visualization of the current best-fit
        (maximum likelihood) model parameters. This provides fast feedback on the
        progress of the fit without waiting for the full analysis to complete.

        It does not require leaving the active non-linear search, and is
        therefore faster than the full analysis visualization.

        Workflow:
        ----------
        1. Track the number of likelihood evaluations since the last quick update.
        2. Identify the maximum log-likelihood from the current batch of evaluations.
           - If `log_likelihood` is an array (batched evaluations), find the best
             index with `argmax`.
           - If it’s just a scalar (single evaluation), treat it as one update.
        3. If a new maximum likelihood is found, update:
           - `self.quick_update_max_lh` (best log-likelihood value so far).
           - `self.quick_update_max_lh_parameters` (corresponding parameter vector).
        4. Once the number of evaluations exceeds
           `self.iterations_per_quick_update`, generate a quick visualization of
           the current max-likelihood model via
           `self.analysis.perform_quick_update()`.

        Parameters
        ----------
        parameters : array-like
            The parameter vectors evaluated in this batch. Shape is typically
            (n_batch, n_param).
        log_likelihood : float or array-like
            The corresponding log-likelihood(s). If batched, must have shape
            (n_batch,).

        Notes
        -----
        - Quick updates are optional and controlled by
          `self.iterations_per_quick_update`.
        - If the `analysis` class does not implement
          `perform_quick_update`, the update is silently skipped.
        - If the current maximum log likelihood parameters cannot be turned
          into a model instance (e.g. they are outside a model component's
          physical domain), the visual is skipped with a logged warning and
          the search continues -- a quick update never terminates a fit. The
          `model.results` text, which is formatted from the parameter vector
          alone, is still written.
        - This mechanism is intended for fast, coarse visualization only,
          not detailed science-quality outputs.
        """

        # Quick updates disabled (the packaged 1e99 default): return before any
        # per-call bookkeeping. The running max / count only ever feed the quick
        # update body, which can never fire at this cadence, and this method is
        # called once per likelihood evaluation.
        if (
            self.iterations_per_quick_update is None
            or self.iterations_per_quick_update >= ITERATIONS_NEVER
        ):
            return

        try:

            best_idx = self._xp.argmax(log_likelihood)
            best_log_likelihood = log_likelihood[best_idx]
            best_parameters = parameters[best_idx]
            total_updates = log_likelihood.shape[0]

        except (AttributeError, IndexError, TypeError):

            best_log_likelihood = log_likelihood
            best_parameters = parameters
            total_updates = 1

        if best_log_likelihood > self.quick_update_max_lh:
            self.quick_update_max_lh = best_log_likelihood
            self.quick_update_max_lh_parameters = best_parameters

        self.quick_update_count += total_updates

        if self.quick_update_count >= self.iterations_per_quick_update:

            from IPython.display import clear_output

            # Clearing a notebook cell removes the display_id target used by
            # LiveDisplay.update_display, leaving later image updates invisible.
            # Keep that target alive for both synchronous and background renders.
            if not self.live_visual_update:
                clear_output(wait=True)

            start_time = time.time()

            logger.info("Performing quick update of maximum log likelihood fit image and model.results")

            # A quick update is a convenience render, so nothing inside it may end
            # the search. The max-likelihood vector a sampler is carrying is not
            # guaranteed to map to a physical instance: PyAutoGalaxy raises
            # `ModelParameterException` (a `ValueError` / `af.exc.FitException`)
            # straight out of a profile constructor, and an out-of-disk `ell_comps`
            # unwound through this call and killed a 36 h Nautilus run at its very
            # first quick update (PyAutoFit#1567). `Exception` is caught rather than
            # `FitException` alone so the synchronous path is as protected as the
            # background worker (`BackgroundQuickUpdate._process_pending`).
            try:
                instance = self.model.instance_from_vector(
                    vector=self.quick_update_max_lh_parameters, xp=self._xp
                )
            except Exception:
                logger.exception(
                    "Quick update skipped: the current maximum log likelihood "
                    "parameters do not map to a valid model instance. The search "
                    "continues; the model.results text is still written."
                )
                instance = None

            if instance is not None:
                if self._background_quick_update is not None:
                    self._background_quick_update.submit(
                        self.analysis, self.paths, instance,
                    )
                else:
                    try:
                        self.analysis.perform_quick_update(self.paths, instance)
                    except NotImplementedError:
                        pass
                    except Exception:
                        logger.exception(
                            "Quick update visual raised an exception (ignored)."
                        )
                    else:
                        if self._live_display is not None:
                            try:
                                self._live_display.update(self.paths)
                            except Exception:
                                logger.exception(
                                    "Live display update raised an exception (ignored)."
                                )

            # Searches hand their parameters over in whatever type they hold them:
            # ndarray (Nautilus), JAX array, or a plain Python list (Dynesty's
            # initializer). `np.asarray` normalizes all three -- calling `.tolist()`
            # directly assumed the array case, which held only while Nautilus was
            # the sole search wired up to quick updates (PyAutoFit#1434).
            result_info = text_util.result_max_lh_info_from(
                max_log_likelihood_sample=np.asarray(
                    self.quick_update_max_lh_parameters
                ).tolist(),
                max_log_likelihood=self.quick_update_max_lh,
                model=self.model,
            )
            result_info = "\n".join(result_info)

            logger.info(result_info)
            self.paths.output_model_results(result_info=result_info)

            self.log_fallback_counts()

            self.quick_update_count = 0

            logger.info(f"Quick update complete in {time.time() - start_time} seconds.")

    def shutdown_quick_update(self):
        """Shut down the background quick-update worker and any live
        display surfaces (matplotlib viewer subprocess) that were spawned
        for this fitness instance. Called once when the search finishes, so it
        also logs the fallback analysis's final counts (`log_fallback_counts`)."""
        self.log_fallback_counts(final=True)
        if self._background_quick_update is not None:
            self._background_quick_update.shutdown()
            self._background_quick_update = None
        if self._live_display is not None:
            self._live_display.shutdown()
            self._live_display = None

    @timeout(timeout_seconds)
    def __call__(self, parameters, *kwargs):
        """
        Interfaces with any non-linear in order to fit a model to the data and return a log likelihood via
        an `Analysis` class.

        The interface is described in full in the `__init__` docstring above.

        Parameters
        ----------
        parameters
            The parameters (typically a list) chosen by a non-linear search, which are mapped to an instance of the
            model via its priors and fitted to the data.
        kwargs
            Addition key-word arguments that may be necessary for specific non-linear searches.

        Returns
        -------
        The figure of merit returned to the non-linear search, which is either the log likelihood or log posterior.
        """
        return self.call_wrap(parameters)

    def _set_traced_assertions(self):
        """
        Gather the model's assertions and decide, once, whether the traced penalty applies.

        Both are static by construction. The walk over the model tree is a Python loop over Python
        objects, so it cannot happen inside a trace, and there is no reason to repeat it per
        likelihood evaluation; `_apply_assertions_traced` is read by `call` as a Python `if`, which
        must resolve at trace time under `jax.jit` / `jax.vmap`.

        It is `False` when the model tree carries no assertions (the `where` would be a no-op) or
        when `general.test.exception_override` is set, which is what disables assertions on the
        numpy path too.

        Called from `__init__` **and** from `__setstate__`: a `Fitness` pickled before the traced
        penalty existed carries neither attribute, and defaulting them to "no assertions" would
        leave a resumed JAX search quietly sampling models the user forbade. The assertions live
        on the restored model either way, so they are recomputed rather than defaulted.
        """
        # `hasattr` because some tests pass a stand-in for the model rather than a real one.
        self._traced_assertions = (
            self.model.gathered_assertions()
            if hasattr(self.model, "gathered_assertions")
            else []
        )
        self._apply_assertions_traced = (
            bool(self._traced_assertions) and not _exception_override()
        )

    def _set_traced_validity(self):
        """
        Find the components of the model whose class declares a validity test and decide, once,
        whether `call` applies it, for the reasons given in `_set_traced_assertions`.

        `general.test.exception_override` does not turn it off, because on NumPy it does not stop
        a constructor from raising either.
        """
        self._traced_validity_models = (
            self.model.models_with_validity()
            if self.reject_invalid_models
            and hasattr(self.model, "models_with_validity")
            else []
        )
        self._apply_validity_traced = bool(self._traced_validity_models)

    @property
    def batch_size(self) -> Optional[int]:
        """
        The legacy name of `lh_batch_size`, the likelihood batch width, kept so code that reads
        `fitness.batch_size` still gets the width the batched objective is called at.
        """
        return self.lh_batch_size

    def __getstate__(self):
        state = self.__dict__.copy()
        # Strip JAX-compiled callables: jax.jit / jax.vmap / jax.grad return
        # functions tied to C++ XLA state that can't roundtrip through pickle.
        # The objective cache and `_grad` are rebuilt lazily on first use after unpickle,
        # so nothing is compiled any more (`_compiled_width`).
        for attr in (
            "_call",
            "_objectives",
            "_compiled_objectives",
            "_jit",
            "_vmap",
            "_grad",
            "_compiled_width",
        ):
            state.pop(attr, None)
        # The fallback `Fitness` holds compiled objectives too, and the fallback analysis is
        # asked for again after unpickling (in each worker, or after a resume).
        state["_fallback_fitness"] = None
        if not state.get("_is_fallback", False):
            state["_fallback_analysis_cache"] = _UNRESOLVED
        # So that a search which is resumed in another process knows that a fit has succeeded.
        state["_fit_succeeded"] = _fit_record_from(self._fit_token).succeeded
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Fitness objects pickled before the magnitude guard existed carry no ceiling; give them the
        # configured one rather than letting `call` raise `AttributeError` on resume.
        self.__dict__.setdefault("log_likelihood_ceiling", get_log_likelihood_ceiling())
        # `Fitness` objects pickled before the traced assertion penalty existed carry neither
        # assertion attribute. Recompute them from the restored model rather than defaulting to
        # "no assertions", which would silently stop enforcing them on resume.
        if (
            "_traced_assertions" not in self.__dict__
            or "_apply_assertions_traced" not in self.__dict__
        ):
            self._set_traced_assertions()
        if "_apply_validity_traced" not in self.__dict__:
            # It may be of a search that differentiates the likelihood, which cannot be told
            # here, so it keeps the behaviour it was pickled with.
            self.reject_invalid_models = False
            self._set_traced_validity()
        # `Fitness` objects pickled before the record of failed fits existed have no token.
        self.__dict__.setdefault("_fit_token", uuid.uuid4().hex)
        if self.__dict__.pop("_fit_succeeded", False):
            _fit_record_from(self._fit_token).succeeded = True
        # `Fitness` objects pickled before the batch-size split carry one `batch_size`, which
        # meant both widths: it becomes both (`batch_size` is now a read-only alias).
        if "lh_batch_size" not in self.__dict__:
            legacy_batch_size = self.__dict__.pop("batch_size", None)
            self.lh_batch_size = legacy_batch_size
            self.latent_batch_size = legacy_batch_size
        # `Fitness` objects pickled before the gradient-mode override existed defer to the analysis.
        self.__dict__.setdefault("gradient_mode", None)
        # `Fitness` objects pickled before the fallback-analysis hook carry none of its state.
        if "fallback_counts" not in self.__dict__:
            self._init_fallback_state()
        # `Fitness` objects pickled before the objective factory (search-extensibility A2)
        # carry `use_jax_vmap` / `use_jax_jit` instead of `batched` / `compile`. Their
        # dispatch is preserved exactly: vmap -> the (jitted) batched objective; jit -> the
        # jitted scalar objective; neither -> the eager scalar objective. A pickle that
        # predates both flags dispatched eagerly too, so it stays eager.
        legacy_vmap = self.__dict__.pop("use_jax_vmap", None)
        legacy_jit = self.__dict__.pop("use_jax_jit", None)
        if "compile" not in self.__dict__:
            self.__dict__["compile"] = bool(legacy_vmap) or bool(legacy_jit)
        self.__dict__.setdefault("batched", bool(legacy_vmap))
        self._objectives = {}
        self._call = self.objective(BATCHED if self.batched else SCALAR)

    @property
    def use_jax_vmap(self) -> bool:
        """
        Deprecated: whether `call_wrap` evaluates batches. Read `batched` instead.
        """
        return self.batched

    @property
    def use_jax_jit(self) -> bool:
        """
        Deprecated: whether the scalar objective `call_wrap` dispatches to is jitted.
        """
        return self._is_jax and self.compile and not self.batched

    def objective(self, kind: str = SCALAR, compile: Optional[bool] = None):
        """
        The objective of `kind`, the one factory every search builds its likelihood
        callable from.

        `kind` is execution only, one of `"scalar"`, `"batched"`, `"value_and_grad"` and
        `"batched_value_and_grad"` (see `autofit.non_linear.objective`). What it returns,
        in which coordinates and for an invalid model is this `Fitness`'s figure-of-merit
        convention, which `NonLinearSearch.make_fitness` derives from the search's declared
        `objective_target` and `invalid_value`.

        - **numpy**: `"scalar"` is `call` itself and `"batched"` a Python loop over it;
          the grad kinds raise `SearchException`, since numpy cannot differentiate.
        - **JAX**: every kind is built on the one unjitted, composable `call` and wrapped
          in one lazy `jax.jit` (compiled on its first call, with the compile logged),
          cached per kind (so each kind compiles once per input shape) and stripped on
          pickle. The grad kinds honour `gradient_mode` (else the analysis's declared
          `Analysis.gradient_mode`).

        These are the raw objectives: they bypass the quick-update and history
        bookkeeping of `call_wrap`, which a backend that evaluates from Python should
        call instead (`__call__`, `call_wrap`, `call_wrap_value_and_grad`).

        Parameters
        ----------
        kind
            The objective kind.
        compile
            `False` returns the JAX objective unjitted and uncached (the debugging escape
            hatch). `None` (default) uses this `Fitness`'s `compile` setting.
        """
        check_kind(kind)

        if not self._is_jax:
            if kind in GRAD_KINDS:
                raise exc.SearchException(
                    f"The {kind!r} objective differentiates the likelihood, which needs a JAX "
                    f"analysis, but {type(self.analysis).__name__} has is_jax=False. Construct "
                    "the analysis with use_jax=True, or use the 'scalar' or 'batched' objective."
                )
            if kind == SCALAR:
                return self.call
            return self._batched_numpy

        compile = self.compile if compile is None else compile

        if not compile:
            return jax_objective(
                self.call,
                kind,
                gradient_mode=self._resolved_gradient_mode(kind),
                compile=False,
            )

        objectives = self.__dict__.setdefault("_objectives", {})

        if kind not in objectives:
            objectives[kind] = self._reused_objective(kind) or jax_objective(
                self.call,
                kind,
                gradient_mode=self._resolved_gradient_mode(kind),
            )

        return objectives[kind]

    def _reused_objective(self, kind: str):
        """
        The compiled objective of `kind` from the `CompiledObjectives` an EP factor search was
        given, or `None` if there is none it may use.

        A log posterior has the parameters of the priors baked in, and EP changes them at every
        step. What is reused for it is the log likelihood, and the rest of the figure of merit,
        which is cheap to compile, is made anew (`_with_priors`). The objective is built on
        what `call` reads, not on this `Fitness`, so keeping it keeps neither this object nor
        its sampler.
        """
        compiled_objectives = self.__dict__.get("_compiled_objectives")

        if compiled_objectives is None or type(self) is not Fitness:
            return None

        if not (self.fom_is_log_likelihood or reuses_log_posterior()):
            return None

        if kind in GRAD_KINDS and not self.fom_is_log_likelihood:
            # With the priors in a second function the last bit of the gradient can differ.
            # EP takes no search that uses these kinds for a log posterior: they are
            # those of the minimizers, which give no widths.
            return None

        gradient_mode = self._resolved_gradient_mode(kind)

        settings = dict(
            fom_is_log_likelihood=True,
            convert_to_chi_squared=(
                self.convert_to_chi_squared and self.fom_is_log_likelihood
            ),
            resample_figure_of_merit=self.resample_figure_of_merit,
            log_likelihood_ceiling=self.log_likelihood_ceiling,
            _apply_assertions_traced=(
                self._apply_assertions_traced and self.fom_is_log_likelihood
            ),
            _apply_validity_traced=(
                self._apply_validity_traced and self.fom_is_log_likelihood
            ),
        )

        def build(trace):
            # A copy, so that a later change to this step's model cannot reach it.
            model = copy.deepcopy(self.model)
            source = SimpleNamespace(
                model=model,
                analysis=self.analysis,
                _xp=self._xp,
                _is_jax=True,
                _traced_assertions=model.gathered_assertions(),
                _traced_validity_models=model.models_with_validity(),
                **settings,
            )

            def call(parameters):
                with trace():
                    return Fitness.call(source, parameters)

            return jax_objective(call, kind, gradient_mode=gradient_mode)

        objective = compiled_objectives.objective(
            key=(kind, gradient_mode, self._is_fallback, *settings.values()),
            model=self.model,
            analysis=self.analysis,
            build=build,
            same_analysis=not self._is_fallback,
        )

        if objective is None or self.fom_is_log_likelihood:
            return objective

        return self._with_priors(objective, kind)

    def _with_priors(self, log_likelihood: Callable, kind: str) -> Callable:
        """
        The objective of `kind` for a log posterior, from the compiled objective of `kind`
        for the log likelihood.

        The priors, the factor of -2, the assertions and the validity tests of this step are compiled into a
        second function, by the same operations as in `call`
        (`compile_cache.reuses_log_posterior`).

        Parameters
        ----------
        log_likelihood
            The compiled objective, which applies neither assertions, validity tests nor priors.
        kind
            The kind of both objectives, `"scalar"` or `"batched"`.
        """
        import jax

        def finish(value, parameters):
            assertions_satisfied = self._traced_rules_satisfied_from(parameters)
            return self._figure_of_merit_from(value, parameters, assertions_satisfied)

        finish = jax.jit(jax.vmap(finish) if kind == BATCHED else finish)
        one_function = jax_objective(self.call, kind)

        def objective(parameters):
            # A search that compiles its own loop (NUTS) gains nothing from the reused
            # likelihood, and may differentiate the objective.
            if isinstance(parameters, jax.core.Tracer):
                return one_function(parameters)
            return finish(log_likelihood(parameters), parameters)

        def unlogged(parameters):
            return finish(log_likelihood.__wrapped__(parameters), parameters)

        # What `log_on_first_compile` offers: the objective without the compile log. The
        # preflight traces it, which traces the reused likelihood if it has not been yet.
        objective.__wrapped__ = unlogged
        return objective

    def _resolved_gradient_mode(self, kind: str) -> str:
        """
        The gradient mode a grad kind is built with (`"reverse"` for the others, unused).
        """
        if kind not in GRAD_KINDS:
            return "reverse"

        from autofit.jax import gradient

        return gradient.resolve_gradient_mode(self.analysis, self.gradient_mode)

    def _batched_numpy(self, parameters):
        """
        The numpy `"batched"` objective: `call` over each row of the batch.
        """
        return np.array([self.call(vector) for vector in parameters])

    @property
    def _vmap(self):
        """
        The `"batched"` objective, `jax.jit(jax.vmap(call))` on JAX (`objective("batched")`).

        The order is jit **of** vmap, so a batch is one XLA program, traced once per batch shape
        and served from jit's C++ fast path afterwards (PyAutoFit#1636; the previous
        `jax.vmap(jax.jit(call))` re-entered Python's batching machinery on every call). The
        executable is still specialised per batch *length*: a backend that varies its batch size
        recompiles per distinct length unless it pads (`autofit.non_linear.objective.
        evaluate_in_chunks`). Kept as a property for existing callers.
        """
        return self.objective(BATCHED)

    @property
    def _jit(self):
        """
        The `"scalar"` objective, `jax.jit(call)` on JAX (`objective("scalar")`). Kept as a
        property for existing callers.
        """
        return self.objective(SCALAR)

    @cached_property
    def _grad(self):
        """
        Gradient of the likelihood function (`self.call`) with respect to the flat parameter vector.

        The transform is chosen by `autofit.jax.gradient.resolve_gradient_mode`: this `Fitness`'s
        `gradient_mode` override if set, otherwise the analysis's declared `Analysis.gradient_mode`
        -- `jax.grad` in reverse mode, `jax.jacfwd` in forward mode. Both give the same gradient.

        Since this is a `cached_property`, the gradient function is built and cached on first
        access, ensuring that expensive setup is done only once.
        """
        from autofit.jax import gradient

        mode = gradient.resolve_gradient_mode(self.analysis, self.gradient_mode)

        return log_on_first_compile(
            gradient.grad_from(self.call, mode),
            f"likelihood function gradient ({mode} mode)",
        )

    def grad(self, *args, **kwargs):
        return self._grad(*args, **kwargs)

    def _is_valid(self, parameters) -> bool:
        """
        Whether the classes of the model allow `parameters` (`__model_valid__`).
        """
        if not hasattr(self.model, "is_valid_from_vector"):
            return True

        try:
            return bool(self.model.is_valid_from_vector(parameters, xp=self._xp))
        except exc.FitException:
            # On NumPy the constructor of such a class raises.
            return False

    def check_log_likelihood(self, fitness):
        """
        Changes to the PyAutoGalaxy source code may inadvertantly change the numerics of how a log likelihood is
        computed. Equally, one may set off a model-fit that resumes from previous results, but change the settings of
        the pixelization or inversion in a way that changes the log likelihood function.

        This function performs an optional sanity check, which raises an exception if the log likelihood calculation
        changes, to ensure a model-fit is not resumed with a different likelihood calculation to the previous run.

        If the model-fit has not been performed before (e.g. it is not a resume) this function outputs
        the `figure_of_merit` (e.g. the log likelihood) of the maximum log likelihood model at the end of the model-fit.

        If the model-fit is a resume, it loads this `figure_of_merit` and compares it against a new value computed for
        the resumed run (again using the maximum log likelihood model inferred). If the two likelihoods do not agree
        and therefore the log likelihood function has changed, an exception is raised and the code execution terminated.

        Parameters
        ----------
        paths
            certain searches the non-linear search outputs are stored,
            visualization, and pickled objects used by the database and aggregator.
        result
            The result containing the maximum log likelihood fit of the model.
        """
        import numpy as np

        from autofit.non_linear.test_mode import skip_fit_output
        if skip_fit_output():
            return

        if not conf.instance["general"]["test"]["check_likelihood_function"]:
            return

        try:
            samples_summary = self.paths.load_samples_summary()
        except FileNotFoundError:
            return
        except ValueError as e:
            # A CORRUPT previous summary means the same thing as an ABSENT one
            # for this check: there is no trustworthy old likelihood to compare
            # against. Returning early is what the FileNotFoundError branch
            # above already does for the no-previous-run case.
            #
            # `ValueError` is the catch because `json.JSONDecodeError`
            # subclasses it -- which is exactly why this was missed by both the
            # `FileNotFoundError` above and the `(FileNotFoundError, TypeError,
            # KeyError)` guard on the multi-start resume path. A half-written
            # file therefore aborted the whole run from inside an OPTIONAL
            # sanity check -- and it stayed aborted on every subsequent run of
            # the same search name, since nothing rewrites the file until a run
            # gets far enough to finish.
            #
            # Warned rather than passed over in silence: an unreadable file is
            # a real event, unlike a missing one, and the user is the only one
            # who can decide whether the old results mattered.
            logger.warning(
                f"Could not read the previous samples summary while resuming "
                f"({type(e).__name__}: {e}). It is missing or corrupt, most "
                f"likely because an earlier run of this search was interrupted "
                f"while writing its output. The likelihood-function sanity "
                f"check is being SKIPPED for this run, and results are being "
                f"recomputed. Delete the search's output directory if you want "
                f"a guaranteed-clean start."
            )
            return

        try:
            max_log_likelihood_sample = samples_summary.max_log_likelihood_sample
        except AttributeError:
            return
        log_likelihood_old = samples_summary.max_log_likelihood_sample.log_likelihood

        parameters = max_log_likelihood_sample.parameter_lists_for_model(model=self.model)

        # `fitness(...)` returns the figure of merit in this search's own convention, which is only the log
        # likelihood when `fom_is_log_likelihood=True` and `convert_to_chi_squared=False`. The stored value is
        # always a log likelihood (`Sample.log_likelihood`), so the fresh value is converted back onto that scale
        # before comparison -- otherwise every resume of a log-posterior / chi-squared search fails this check on
        # an unchanged likelihood function.
        figure_of_merit = fitness(parameters=parameters)
        log_likelihood_new = self.log_likelihood_from(
            figure_of_merit=figure_of_merit, parameters=parameters
        )

        if not np.isclose(log_likelihood_old, log_likelihood_new):
            if np.all(self._is_resampled(figure_of_merit)) and not self._is_valid(
                parameters
            ):
                raise exc.SearchException(
                    f"""
                    Log likelihood sanity check failed.

                    The best model of the existing results is not valid: a class in the model does
                    not allow its parameters (e.g. elliptical components with a magnitude of 1 or
                    more). This version rejects such models, which the version that wrote the
                    results did not, so the fit cannot be resumed.

                    Start the fit again, with a new `unique_tag` or a new output folder.

                    Old Log Likelihood = {log_likelihood_old}
                    New Log Likelihood = {log_likelihood_new} (the value of a rejected model)
                    """
                )

            raise exc.SearchException(
                f"""
                Log likelihood sanity check failed.

                This means that the existing results of a model fit used a different
                likelihood function compared to the one implemented now.

                Both values below are log likelihoods, converted out of this search's
                figure-of-merit convention, so they are directly comparable.

                Old Log Likelihood = {log_likelihood_old}
                New Log Likelihood = {log_likelihood_new}
                """
            )
