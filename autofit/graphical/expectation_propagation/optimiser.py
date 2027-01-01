import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Dict, Optional, List, Sequence, Set, Tuple, Union

import numpy as np

from autofit import exc
from autofit.graphical.expectation_propagation.ep_mean_field import EPMeanField
from autofit.graphical.expectation_propagation.history import EPHistory
from autofit.graphical.factor_graphs.factor import Factor
from autofit.graphical.factor_graphs.graph import FactorGraph
from autofit.graphical.mean_field import (
    INVALID_PROJECTION_MODES,
    Status,
    MeanField,
    FactorApproximation,
)
from autofit.graphical.utils import StatusFlag, LogWarnings
from autofit.non_linear.paths import DirectoryPaths
from autofit.non_linear.paths.abstract import AbstractPaths
from autofit.non_linear.search.capabilities import PosteriorKind
from autofit.tools.util import IntervalCounter
from .diagnostics import (
    EPDiagnostics,
    check_evidence_nonfinite,
    check_sigma_collapse,
    mean_field_summary,
)
from .factor_optimiser import AbstractFactorOptimiser, ExactFactorFit
from .identity import analysis_tag_from, ep_identity_from
from .visualise import Visualise

logger = logging.getLogger(__name__)


def _check_invalid_projection(invalid_projection: str):
    if invalid_projection not in INVALID_PROJECTION_MODES:
        raise ValueError(
            f"invalid_projection must be one of {INVALID_PROJECTION_MODES}, "
            f"got {invalid_projection!r}"
        )


class ApproxUpdater(ABC):
    """
    Handles updating of the EPMeanField using new model distributions from
    individual factors

    ``invalid_projection`` is what becomes of a variable whose new factor message is
    invalid, e.g. of negative precision (`MeanField.update_factor_mean_field`):
    ``"revert"`` keeps the previous message, ``"flat"`` takes a message that carries
    no information, and ``"damp"`` halves delta for it until the message is valid.
    """

    invalid_projection: str = "revert"

    def start_sweep(self, sweep: int):
        """
        Called at the start of each sweep over the factors of the graph.

        Does nothing by default; an updater whose delta depends on the sweep overrides
        it.

        Parameters
        ----------
        sweep
            The index of the sweep, from 0 in every run.
        """

    @abstractmethod
    def delta(self, factor: Factor, model_approx: EPMeanField):
        """
        Compute a delta for a given factor. This dictates how much the message
        for that factor is updated. A delta of 0 is no update and a delta of 1
        is maximum update.
        """

    def identity_from(self, factors: List[Factor]) -> List[str]:
        """
        The settings of this updater that change the result of an EP run, as strings for
        the identifier of its output folder. An updater with settings overrides this.
        """
        return [type(self).__name__, *self._invalid_projection_identity]

    @property
    def _invalid_projection_identity(self) -> List[str]:
        """
        ``invalid_projection`` for `identity_from`. The default adds nothing, so that
        it leaves the names of existing output folders as they are.
        """
        if self.invalid_projection == "revert":
            return []
        return [f"invalid_projection_{self.invalid_projection}"]

    def update_model_approx(
        self,
        new_model_dist: MeanField,
        factor_approx: FactorApproximation,
        model_approx: EPMeanField,
        status: Status = Status(),
    ) -> Tuple[EPMeanField, Status]:
        delta = self.delta(factor=factor_approx.factor, model_approx=model_approx,)

        return model_approx.project_mean_field(
            new_model_dist,
            factor_approx,
            delta=delta,
            status=status,
            invalid_projection=self.invalid_projection,
        )


class SimplerUpdater(ApproxUpdater):
    def __init__(self, delta: float = 1.0, invalid_projection: str = "revert"):
        """
        Simply set delta to a fixed value

        Parameters
        ----------
        delta
            A fixed rate at which all factors update
        invalid_projection
            What becomes of a variable whose new factor message is invalid:
            ``"revert"`` (default), ``"flat"`` or ``"damp"``. See `ApproxUpdater`.
        """
        _check_invalid_projection(invalid_projection)
        self._delta = delta
        self.invalid_projection = invalid_projection

    def delta(self, factor, model_approx):
        return self._delta

    def identity_from(self, factors):
        return [
            type(self).__name__,
            str(self._delta),
            *self._invalid_projection_identity,
        ]


class ScheduledUpdater(ApproxUpdater):
    # How many sweeps of the schedule identify the output folder of a run.
    n_identity_sweeps = 100

    def __init__(
        self,
        schedule: Union[Callable[[int], float], Sequence[float]],
        invalid_projection: str = "revert",
    ):
        """
        Set delta by the sweep, the same for every factor. For example, damp the first
        sweeps, in which the cavities are still far from the posterior, and then update
        in full:

            af.ScheduledUpdater([0.3, 0.6, 1.0])
            af.ScheduledUpdater(lambda sweep: min(1.0, 0.2 * (sweep + 1)))

        Parameters
        ----------
        schedule
            The delta of each sweep, in [0, 1]: either a function of the index of the
            sweep, which starts from 0 in every run, or a sequence whose last value
            holds for all later sweeps. A function must depend on the index alone: it
            is also called to name the output folder.
        invalid_projection
            What becomes of a variable whose new factor message is invalid:
            ``"revert"`` (default), ``"flat"`` or ``"damp"``. See `ApproxUpdater`.
        """
        _check_invalid_projection(invalid_projection)
        self.invalid_projection = invalid_projection

        if not callable(schedule):
            schedule = tuple(schedule)
            if not schedule:
                raise ValueError("The schedule of a ScheduledUpdater is empty")
        self.schedule = schedule
        self._delta: Optional[float] = None

    def _delta_for(self, sweep: int) -> float:
        if callable(self.schedule):
            return self.schedule(sweep)
        return self.schedule[min(sweep, len(self.schedule) - 1)]

    def start_sweep(self, sweep: int):
        delta = self._delta_for(sweep)
        if not (np.isscalar(delta) and 0 <= delta <= 1):
            raise ValueError(
                f"The schedule gives a delta of {delta!r} for sweep {sweep}, "
                f"which is not a number in [0, 1]"
            )
        self._delta = delta

    def delta(self, factor, model_approx):
        if self._delta is None:
            # Used outside of a run, which has no sweeps.
            self.start_sweep(0)
        return self._delta

    def identity_from(self, factors):
        """
        The deltas of the first ``n_identity_sweeps`` sweeps, as a function has no other
        reproducible description. They do not depend on ``max_steps``, so that a run can
        be extended. A function that is not defined for all of them is identified by
        those before the first at which it raises.
        """
        deltas = []
        for sweep in range(self.n_identity_sweeps):
            try:
                deltas.append(str(float(self._delta_for(sweep))))
            except Exception:
                break
        return [type(self).__name__, *deltas, *self._invalid_projection_identity]


class FactorUpdater(SimplerUpdater):
    def __init__(
        self,
        factor_deltas: Dict[Factor, float],
        default=1.0,
        invalid_projection: str = "revert",
    ):
        """
        Determine how fast factors update on a factor by factor basis.

        Parameters
        ----------
        factor_deltas
            A dictionary dictating how fast each factor should update the mean field.
        default
            A default value for when no value is provided.
        invalid_projection
            What becomes of a variable whose new factor message is invalid:
            ``"revert"`` (default), ``"flat"`` or ``"damp"``. See `ApproxUpdater`.
        """
        super().__init__(delta=default, invalid_projection=invalid_projection)
        self.factor_deltas = factor_deltas

    def delta(self, factor, model_approx):
        return self.factor_deltas.get(factor, self._delta)

    def identity_from(self, factors):
        deltas = [self.factor_deltas.get(factor, self._delta) for factor in factors]
        return [
            type(self).__name__,
            *map(str, deltas),
            *self._invalid_projection_identity,
        ]


class DynamicUpdater(SimplerUpdater):
    def delta(self, factor, model_approx):
        """
        Variables are updated dynamically. The more factors that share a variable
        the slower that variable is updated. This accounts for cases when a variable
        is shared by many more factors than another variable and so shrinks too
        quickly.
        """
        min_value = model_approx.min_message_count
        if min_value == 0:
            raise ZeroDivisionError("A variable of the factor graph has no messages")
        return MeanField(
            {
                variable: self._delta * (min_value / model_approx.message_count(variable))
                for variable in factor.all_variables
            }
        )


def factor_step(factor_approx, optimiser, model_approx=None):
    factor = factor_approx.factor
    factor_logger = logging.getLogger(factor.name)
    factor_logger.debug("Optimising...")
    # Mean-field opt-in: factors that implement ``set_model_approx``
    # (e.g. ``EPAnalysisFactor``) get the *full* ``EPMeanField`` first.
    # This is needed by hierarchical factors that have to inspect
    # sibling factors' messages on variables the current factor's
    # cavity no longer contains — e.g. variables that were dropped from
    # this factor's prior model via the constant-element pattern of
    # ``Array.__setitem__``. Default factors lack the method, so the
    # call is a no-op for them. ``model_approx`` is None when called
    # from a context that does not propagate it (older call sites).
    if hasattr(factor, "set_model_approx") and model_approx is not None:
        factor.set_model_approx(model_approx)
    # Cavity-message opt-in: factors that implement ``set_cavity_dist``
    # (e.g. ``EPAnalysisFactor``) receive the current cavity distribution
    # before optimisation so their Analysis can read per-variable cavity
    # messages inside ``log_likelihood_function``. Default factors lack
    # the method, so this is a no-op for them.
    if hasattr(factor, "set_cavity_dist"):
        factor.set_cavity_dist(factor_approx.cavity_dist)
    try:
        with LogWarnings(
            logger=factor_logger.debug, action="always"
        ) as caught_warnings:
            new_model_dist, status = optimiser.optimise(factor_approx)

        messages = status.messages + tuple(caught_warnings.messages)

        # Keyword arguments matter here: `Status`'s third positional parameter is
        # `updated`, not `flag`. Passing the flag positionally silently dropped it
        # and left `flag` at its `SUCCESS` default, so a failed factor step was
        # recorded in `ep_history.csv` as a success.
        status = Status(
            success=status.success,
            messages=messages,
            updated=status.updated,
            flag=status.flag,
            result=status.result,
            changed=status.changed,
        )

    except (
        ValueError,
        ArithmeticError,
        RuntimeError,
        exc.FitException,
        exc.InitializerException,
        exc.ProjectionException,
    ) as e:
        # `InitializerException` is raised when a factor's own optimiser cannot
        # find a start point — most commonly because EP has driven the factor to
        # a state where every drawn point has the same figure of merit. That is a
        # failure of this sweep's update for this factor, not of the graph fit:
        # degrade to the factor's previous message and let the sweep continue,
        # with the failure recorded. `EPOptimiser` aborts if one factor keeps
        # failing (see `max_consecutive_failures`).
        #
        # `ProjectionException` (a `ValueError`, listed for intent) is raised
        # when one factor's weighted samples project to non-finite sufficient
        # statistics: a non-finite projection of one factor's samples is a
        # failed sweep update, not a failed graph fit, and takes the same path.
        #
        # `FitException` is how a likelihood asks a search to resample. A Laplace fit
        # has nothing to resample, so there it reaches this point.
        logger.exception(e)
        status = Status(
            success=False,
            messages=(f"Factor: {factor} experienced error {e}",),
            updated=False,
            flag=StatusFlag.EXCEPTION,
            changed=None,
        )
        new_model_dist = factor_approx.model_dist

    factor_logger.debug(status)
    return new_model_dist, status


class EPOptimiser:
    def __init__(
        self,
        factor_graph: FactorGraph,
        default_optimiser: Optional[AbstractFactorOptimiser] = None,
        factor_optimisers: Optional[Dict[Factor, AbstractFactorOptimiser]] = None,
        ep_history: Optional[EPHistory] = None,
        factor_order: Optional[List[Factor]] = None,
        paths: AbstractPaths = None,
        updater: Optional[ApproxUpdater] = None,
    ):
        """
        Optimise a factor graph.

        Cycles through factors optimising them individually using priors
        created through expectation propagation; in effect the prior for each
        variable for a given factor is the product of the posteriors of that
        variable for all other factors.

        Parameters
        ----------
        factor_graph
            A graph describing the relationships between multiple factors
        default_optimiser
            An optimiser that is used if no specific optimiser is provided for a factor
        factor_optimisers
            Specific optimisers used to optimise each factor
        ep_history
            Optionally specify an alternate history
        factor_order
            The factors in the graph but placed in the order in which they should
            be optimised
        paths
            Optionally define how data should be output
        updater
            An optional policy controlling the strength of factor-message
            updates. If omitted, full updates are used via
            ``SimplerUpdater(delta=1.0)``.
        """
        factor_optimisers = factor_optimisers or {}
        self.factor_graph = factor_graph
        self.factors = factor_order or self.factor_graph.factors
        self.default_optimiser = default_optimiser
        self.updater = updater or SimplerUpdater(delta=1.0)

        if default_optimiser is None:
            self.factor_optimisers = factor_optimisers
            missing = set(self.factors) - self.factor_optimisers.keys()
            if missing:
                raise (
                    ValueError(
                        f"missing optimisers for {missing}, "
                        "pass a default_optimiser or add missing optimsers"
                    )
                )
        else:
            # A `PriorFactor` is updated in closed form unless an optimiser is given
            # for it explicitly: a numerical fit of a transformed prior (Uniform,
            # LogUniform, LogGaussian) loses the prior (PyAutoFit#1861).
            from autofit.graphical.declarative.factor.prior import PriorFactor

            exact_fit = ExactFactorFit()
            self.factor_optimisers = {
                factor: factor_optimisers.get(
                    factor,
                    exact_fit if isinstance(factor, PriorFactor) else default_optimiser,
                )
                for factor in self.factors
            }

        self._check_optimisers()

        self.ep_history = ep_history or EPHistory()
        self.diagnostics = EPDiagnostics()
        self.diagnostics.register_hierarchical_scales(factor_graph)

        # Per-factor count of consecutive failed updates; see
        # `_check_consecutive_failures`. Reset at the start of every `run`.
        self._consecutive_failures: Dict[Factor, int] = {}
        # Factors that raised at least once, and factors that landed at least
        # one successful update; together these identify a factor whose message
        # is still the one it started with. See `_stale_factor_warnings`.
        self._factors_raised: Set[Factor] = set()
        self._factors_skipped: Set[Factor] = set()
        self._factors_updated: Set[Factor] = set()
        # The same question one level down: per factor, which of its variables
        # were ever compared, and which of them ever moved. A variable in
        # `seen` but never in `changed` reverted on every projection, so the
        # posterior reported for it is the message it started with — even when
        # the factor as a whole updated. See `_stale_factor_warnings`.
        #
        # Keyed by factor *name*, not factor: a `HierarchicalFactor` decomposes
        # into one `_HierarchicalFactor` per drawn variable, each constructed
        # with `name=distribution_model.name`, so the members of one logical
        # factor share a name and nothing else does (`namer` gives distinct
        # factors distinct names). Keying by name is therefore the parent
        # identity, without the EP core having to know about the declarative
        # layer — and a variable is stale for the group only if *no* member
        # ever moved it.
        self._variables_seen: Dict[str, set] = {}
        self._variables_changed: Dict[str, set] = {}
        # How many updates carried a per-variable mask for each group — the
        # denominator the per-variable warning quotes.
        self._factor_sweeps: Dict[str, int] = {}

        self.visualiser = None
        if paths is None:
            paths = DirectoryPaths()

        self._check_paths(paths)

        self.paths = paths
        if self.paths:
            for optimiser in self.factor_optimisers.values():
                # optimiser.paths = optimiser_paths or self.paths
                optimiser.paths = self.paths

            # The folder is named after the whole fit, as finished factor searches in it
            # are reloaded. Set after the optimisers, which set ``paths.search``.
            self.paths.model = ep_identity_from(
                self.factors, self.factor_optimisers, self.updater
            )
            self.paths.analysis_tag = analysis_tag_from(self.factors)

            with open(self.output_path / "graph.info", "w+") as f:
                f.write(self.factor_graph.info)

            self.visualiser = Visualise(
                self.ep_history, self.output_path, factor_graph=self.factor_graph
            )

    def _check_paths(self, paths: AbstractPaths):
        """
        Raise a ``SearchException`` if factor searches would write to a database.

        Searches whose models have the same identifier, e.g. those of two factors with the
        same uniform priors, would share one row and load the result of each other. An
        optimiser which is not a search (e.g. ``LaplaceOptimiser``) writes none.
        """
        from autofit.non_linear.paths.database import DatabasePaths
        from autofit.non_linear.search.abstract_search import NonLinearSearch

        if not isinstance(paths, DatabasePaths):
            return

        searches = sorted(
            {
                type(optimiser).__name__
                for optimiser in self.factor_optimisers.values()
                if isinstance(optimiser, NonLinearSearch)
            }
        )
        if searches:
            raise exc.SearchException(
                f"Expectation propagation cannot write its factor searches "
                f"({', '.join(searches)}) to a database. Use an output folder, e.g. "
                f'paths=af.DirectoryPaths(name="ep"). The finished searches in it can be '
                f"added to a database afterwards with Aggregator.add_directory."
            )

    def _check_optimisers(self):
        """
        Raise a ``SearchException`` if a factor's search returns a single point
        (``posterior_kind = "point"``): it has no width, which EP needs.
        """
        for factor, optimiser in self.factor_optimisers.items():
            if getattr(optimiser, "posterior_kind", None) == PosteriorKind.POINT:
                raise exc.SearchException(
                    f"{type(optimiser).__name__} cannot fit the factor {factor.name!r}: it "
                    f"returns a single point, but expectation propagation needs each "
                    f"parameter's width. Use a search that samples the posterior, such as "
                    f"DynestyStatic or Nautilus, or LaplaceOptimiser for a fast fit to "
                    f"the peak."
                )

    @classmethod
    def from_meanfield(
        cls,
        model_approx: EPMeanField,
        default_optimiser: Optional[AbstractFactorOptimiser] = None,
        factor_optimisers: Optional[Dict[Factor, AbstractFactorOptimiser]] = None,
        ep_history: Optional[EPHistory] = None,
        factor_order: Optional[List[Factor]] = None,
        paths: AbstractPaths = None,
        exact_fit_kws=None,
    ):
        factor_graph = model_approx.factor_graph
        factor_order = factor_order or factor_graph.factors

        factor_optimisers = factor_optimisers or {}
        factor_mean_field = model_approx.factor_mean_field
        for factor in factor_graph.factors:
            if factor not in factor_optimisers:
                factor_dist = factor_mean_field[factor]
                if factor.has_exact_projection(factor_dist):
                    factor_optimisers[factor] = ExactFactorFit(**(exact_fit_kws or {}))
                else:
                    factor_optimisers[factor] = default_optimiser

        return cls(
            factor_graph=factor_graph,
            default_optimiser=default_optimiser,
            factor_optimisers=factor_optimisers,
            ep_history=ep_history,
            factor_order=factor_order,
            paths=paths,
        )

    @property
    def output_path(self) -> Optional[Path]:
        """
        The path at which data will be output. Uses the name of the optimiser.

        If the path does not exist it is created.
        """
        if self.paths:
            path = Path(self.paths.output_path)
            os.makedirs(path, exist_ok=True)
            return path
        
        return None

    def _log_factor(self, factor: Factor):
        """
        Log information for the factor and its history.
        """
        factor_logger = logging.getLogger(factor.name)
        try:
            factor_history = self.ep_history[factor]
            if factor_history.history:
                log_evidence = factor_history.latest_update.tracked_log_evidence
                divergence = factor_history.kl_divergence()

                factor_logger.info(f"Log Evidence = {log_evidence}")
                factor_logger.info(f"KL Divergence = {divergence}")
        except exc.HistoryException as e:
            factor_logger.exception(e)

    def factor_step(self, factor_approx, optimiser, model_approx=None):
        return factor_step(factor_approx, optimiser, model_approx=model_approx)

    def _check_consecutive_failures(
        self,
        factor: Factor,
        status: Status,
        max_consecutive_failures: int,
        raised: bool,
    ) -> bool:
        """
        Track how many sweeps in a row a given factor's optimiser has *raised*.

        A single raise is survivable — the sweep continues on that factor's
        previous message. A factor that raises on *every* sweep is not going to
        start working, so once it has raised `max_consecutive_failures` times in
        a row there is nothing to gain by sweeping further: stop, warn, and let
        `run` return what it has. The result is still reported, but loudly
        qualified — see `_stale_factor_warnings`.

        Only raises are counted. A returned `StatusFlag.FAILURE` is an ordinary,
        recoverable outcome that EP absorbs by design — the Laplace optimiser
        returns one whenever its line search fails — and counting those would
        cut healthy fits short.

        Counting is per-factor and resets on any sweep that does not raise, so
        an intermittent failure (the observed case) never trips it.

        Parameters
        ----------
        raised
            Whether this factor's optimiser raised on this sweep. Read from the
            status `factor_step` returned, *before* the mean-field projection,
            which may legitimately overwrite the flag with `BAD_PROJECTION`.

        Returns
        -------
        True if this factor has now failed enough consecutive sweeps that the
        run should stop early.
        """
        # Per-variable bookkeeping, one level below `status.updated`: which of
        # this factor's variables this update covered, and for which of them
        # the projection was *accepted* — accumulated per factor *name*, so a
        # decomposed factor's per-dataset members count as one group. A raise
        # never carries a mask (the update never reached the projection), so
        # this is a no-op on that path.
        if status.changed is not None:
            group = factor.name
            self._variables_seen.setdefault(group, set()).update(status.changed.keys())
            self._variables_changed.setdefault(group, set()).update(
                variable for variable, changed in status.changed.items() if changed
            )
            self._factor_sweeps[group] = self._factor_sweeps.get(group, 0) + 1

        if raised:
            self._factors_raised.add(factor)
            count = self._consecutive_failures.get(factor, 0) + 1
            self._consecutive_failures[factor] = count

            logger.warning(
                "Factor %s raised on %d consecutive step(s) "
                "(giving up on it at %d); continuing with its previous message. "
                "Latest messages: %s",
                factor.name,
                count,
                max_consecutive_failures,
                "; ".join(status.messages) or "(none)",
            )

            if max_consecutive_failures and count >= max_consecutive_failures:
                logger.warning(
                    "Factor %s has raised on %d consecutive steps; abandoning "
                    "further sweeps. Its message is whatever it last held, so "
                    "the returned mean field is not a posterior for this factor.",
                    factor.name,
                    count,
                )
                return True
        else:
            if status.updated:
                # Includes a `NO_CHANGE` update — an optimiser that converged
                # at its start point — whose projection was accepted: that is
                # a converged update, not a skip (PyAutoFit#1711).
                self._factors_updated.add(factor)
            else:
                # A skipped update (failed line search, bad projection): the
                # message is unchanged, so this does not count as an update.
                self._factors_skipped.add(factor)
            self._consecutive_failures.pop(factor, None)

        return False

    def _reset_failures(self):
        """
        Forget the failures of an earlier run.
        """
        self._consecutive_failures = {}
        self._factors_raised = set()
        self._factors_skipped = set()
        self._factors_updated = set()
        self._variables_seen = {}
        self._variables_changed = {}
        self._factor_sweeps = {}

    def _stale_factor_warnings(self) -> List[str]:
        """
        Warn about any factor whose message is still the one it started with.

        A per-factor failure count is not enough to detect this. When several
        factors raise, *nothing* in the mean field changes, so the KL step
        between sweeps is zero and `EPHistory` declares convergence — often
        within two sweeps, before any count reaches its threshold. The run then
        terminates "successfully" and the returned mean field holds the starting
        priors for those factors, dressed up as a posterior (PyAutoFit#1405).

        The result is still returned — callers with a partly-failed graph may
        well want the factors that did converge — but never quietly: these
        strings are logged as warnings and written into `ep_diagnostics.results`
        alongside the sigma-collapse warnings.

        The condition is deliberately narrow: a factor that raised, or whose
        update was skipped (failed line search, bad projection), at least once
        and *never once* updated. A factor that failed intermittently but landed
        at least one update has a real message and is not reported.

        "Updated" is not "flagged SUCCESS". A factor whose optimiser meets its
        stop condition at the start point is flagged `NO_CHANGE` in
        `ep_history.csv`, but that is a converged update — the start point is
        the mode of its tilted density, and the projection is accepted like any
        other — so a factor whose every update is `NO_CHANGE` is not stale and
        is not named here (PyAutoFit#1711). On a graph where a factor's cavity
        already puts the mode where the factor wants it (a prior whose mean the
        posterior happens to share), that is the expected outcome.

        The factor-level test cannot see a *partial* revert. On a hierarchical
        graph every projection may be `BAD_PROJECTION` with one variable — the
        parent scatter — reverted in each one, while the factor's mean and its
        per-dataset variables update: the factor counts as updated, so no line
        is emitted, yet the scatter's reported posterior is the hyper-prior it
        started with. That is the #1405 stale-scatter state this warning exists
        to catch, so a second pass reports every (factor, variable) pair whose
        variable never once changed.

        That pass works on *groups*, not individual factors: a
        `HierarchicalFactor` decomposes into one factor per drawn variable, all
        sharing its name, and the parent scatter's message is the product of
        every member's. One member moving it is enough for the reported
        posterior to be a posterior, so a variable is only named when no member
        of its group ever moved it. A group is skipped only when every one of
        its factors is already named at factor level above.
        """
        stale = (self._factors_raised | self._factors_skipped) - self._factors_updated

        warnings = []
        if stale:
            names = ", ".join(sorted(factor.name for factor in stale))
            warnings.append(
                f"STALE FACTORS: {names} never completed a single update — their "
                f"optimisers raised or their updates were skipped on every sweep. "
                f"The mean field returned for "
                f"them is the prior the fit started with, not a posterior. Do not "
                f"read those values as a result. Note that EP may also report "
                f"convergence in this state: with no factor updating, the KL step "
                f"between sweeps is zero, which is indistinguishable from having "
                f"converged."
            )

        factors_by_name: Dict[str, Set[Factor]] = {}
        for factor in self.factor_optimisers:
            factors_by_name.setdefault(factor.name, set()).add(factor)

        for group in sorted(self._variables_seen):
            members = factors_by_name.get(group)
            if members and members <= stale:
                # Every factor in the group is already reported at factor
                # level; naming each of its variables again only repeats it.
                continue
            stale_variables = self._variables_seen[group] - self._variables_changed.get(
                group, set()
            )
            n_updates = self._factor_sweeps.get(group, 0)
            for variable in sorted(stale_variables, key=lambda v: v.name):
                warnings.append(
                    f"STALE FACTORS: variable '{variable.name}' of {group} "
                    f"never changed across {n_updates} updates (reverted on "
                    f"every projection of that factor); its reported posterior "
                    f"is the message it started with"
                )

        return warnings

    def _warn_stale_factors(self):
        """
        Log the stale-factor warnings, whether or not output paths are enabled.
        """
        for warning in self._stale_factor_warnings():
            logger.warning(warning)

    def run(
        self,
        model_approx: EPMeanField,
        max_steps: int = 100,
        log_interval: int = 10,
        visualise_interval: int = 100,
        output_interval: int = 10,
        max_consecutive_failures: int = 3,
    ) -> EPMeanField:
        """
        Run the optimisation on an approximation of the model.

        Parameters
        ----------
        model_approx
            A collection of messages describing priors on the model's variables.
        max_steps
            The maximum number of steps prior to termination. Termination may also
            occur when difference in log evidence or KL Divergence drop below a given
            threshold for two consecutive optimisations of a given factor, or, if the
            history has a `residual_tol`, when a whole sweep is converged.
        log_interval
            How steps should we wait before logging information?
        visualise_interval
            How steps should we wait before visualising information?
            This includes plots of KL Divergence and Evidence.
        output_interval
            How steps should we wait before outputting information?
            This includes the model.results file which describes the current mean values
            of each message.
        max_consecutive_failures
            How many consecutive sweeps a single factor's optimiser may *raise*
            on before the fit is aborted. One raise is not fatal — the sweep
            continues on that factor's previous message — but a factor that
            raises every sweep would leave EP converging on a stale message and
            reporting success. A returned failure status (e.g. a failed line
            search) is not counted. Set to 0 to never abort.

        Returns
        -------
        An updated approximation of the model
        """
        should_log = IntervalCounter(log_interval)
        should_visualise = IntervalCounter(visualise_interval)
        should_output = IntervalCounter(output_interval)

        self._reset_failures()

        for sweep in range(max_steps):
            self.updater.start_sweep(sweep)
            self.ep_history.start_sweep(sweep)
            _should_log = should_log()
            _should_visualise = should_visualise()
            _should_output = should_output()
            for factor, optimiser in self.factor_optimisers.items():
                start = time.perf_counter()
                factor_approx = model_approx.factor_approximation(factor)
                new_model_dist, status = self.factor_step(
                    factor_approx, optimiser, model_approx=model_approx,
                )
                raised = status.flag is StatusFlag.EXCEPTION
                model_approx, status = self.updater.update_model_approx(
                    new_model_dist, factor_approx, model_approx, status
                )
                seconds = time.perf_counter() - start
                self.ep_history.add_residual(new_model_dist, factor_approx, status)
                self.diagnostics.snapshot(factor, model_approx, status, seconds)
                if self._check_consecutive_failures(
                    factor, status, max_consecutive_failures, raised=raised
                ):
                    break
                if status and _should_log:
                    self._log_factor(factor)

                if self.ep_history(factor, model_approx, status):
                    logger.info("Terminating optimisation")
                    break  # callback controls convergence

            else:  # If no break do next iteration
                if self.visualiser and _should_visualise:
                    self.visualiser(model_approx)
                if self.output_path and _should_output:
                    self._output_results(model_approx)
                    self._output_diagnostics()
                if self.ep_history.is_sweep_converged():
                    logger.info("Terminating optimisation: the sweep is converged")
                    break
                continue
            break  # stop iterations

        if self.paths:
            self.visualiser(model_approx)
            self._output_results(model_approx)
            self._output_diagnostics(final=True, model_approx=model_approx)
        self._warn_sigma_collapse()
        self._warn_stale_factors()

        return model_approx

    def _output_results(self, model_approx: EPMeanField):
        """
        Save the graph.results text
        """
        if self.paths:
            with open(self.output_path / "graph.results", "w+") as f:
                f.write(self.factor_graph.make_results_text(model_approx))

    def _output_diagnostics(
        self, final: bool = False, model_approx: Optional[EPMeanField] = None
    ):
        """
        Write the diagnostics CSVs (`ep_history.csv`, `mean_field_history.csv`)
        and the mean-field evolution plot to the output folder. At the end of
        a run (``final=True``) also write ``ep_diagnostics.results``: the
        mean-field summary table plus any stale-factor, sigma-collapse and
        non-finite-evidence warnings.
        """
        if not self.output_path:
            return
        self.diagnostics.write(self.output_path)
        self.diagnostics.plot(self.output_path)

        if final and model_approx is not None:
            warnings_list = (
                self._stale_factor_warnings()
                + check_sigma_collapse(self.diagnostics)
                + check_evidence_nonfinite(self.diagnostics)
            )
            with open(self.output_path / "ep_diagnostics.results", "w+") as f:
                f.write(mean_field_summary(model_approx.mean_field))
                f.write("\n")
                if warnings_list:
                    f.write("\nWARNINGS\n\n")
                    f.write("\n".join(warnings_list))
                    f.write("\n")

    def _warn_sigma_collapse(self):
        """
        Log any sigma-collapse warnings (PyAutoFit #1332 F10) at the end of a
        run — emitted regardless of whether output paths are enabled.
        """
        for warning in check_sigma_collapse(self.diagnostics):
            logger.warning(warning)
