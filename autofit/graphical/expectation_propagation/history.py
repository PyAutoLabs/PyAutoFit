import functools
import logging
from functools import wraps
from itertools import repeat
from typing import Tuple, Callable, List, Union, Optional

import numpy as np

from autofit.graphical.factor_graphs.factor import Factor
from autofit.graphical.utils import Status, StatusFlag
from autofit.non_linear.result import Result
from .ep_mean_field import EPMeanField
from .factor_messages import MeanFieldKL
from ... import exc

logger = logging.getLogger(__name__)

EPCallBack = Callable[[Factor, EPMeanField, Status], bool]


def default_inf(func):
    """
    Decorator that catches HistoryException and returns inf.

    This used to give infinite divergence when there is insufficient
    history for a given factor.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except exc.HistoryException:
            return float("inf")

    return wrapper


def history_exception(func):
    @functools.wraps(func)
    def decorator(self):
        try:
            return func(self)
        except IndexError as e:
            raise exc.HistoryException(
                f"There have been no successful optimisations for factor {self.factor}"
            ) from e

    return decorator


def _log_evidence(approx: EPMeanField) -> float:
    """
    The log evidence of one version of the approximation, from the terms that changed
    since the last where it can be.
    """
    if isinstance(approx, EPMeanField):
        return approx.tracked_log_evidence
    return approx.log_evidence


class FactorHistory:
    def __init__(self, factor: Factor, mean_field_kl: Optional[MeanFieldKL] = None):
        """
        Tracks the history of a single factor

        Parameters
        ----------
        factor
            A factor in a graph undergoing optimisation
        mean_field_kl
            Computes the KL divergence between two mean fields. The histories of an
            `EPHistory` share one, as successive factors are one update apart.
        """
        self.factor = factor
        self._mean_field_kl = mean_field_kl or MeanFieldKL()
        self.history = list()

    def __call__(self, approx: EPMeanField, status: Status):
        """
        Add an optimisation result to the factor's history

        Parameters
        ----------
        approx
            The posterior mean field for an optimisation of the factor
        status
            Describes whether the optimisation was successful
        """
        self.history.append((approx, status))

    @property
    def successes(self) -> List[EPMeanField]:
        """
        A list of mean fields produced by successful optimisations
        """
        return [approx for approx, success in self.history if success]

    @property
    @history_exception
    def latest_result(self) -> Result:
        """
        The latest successful optimisation result for the factor.
        """
        return [status.result for _, status in self.history if status][-1]

    @property
    @history_exception
    def latest_successful(self) -> EPMeanField:
        """
        A mean field for the last successful optimisation
        """
        return self.successes[-1]

    @property
    @history_exception
    def previous_successful(self) -> EPMeanField:
        """
        A mean field for the last-but-one successful optimisation
        """
        return self.successes[-2]

    @property
    def updates(self) -> List[EPMeanField]:
        """
        A list of mean fields produced by successful optimisations, without those
        of updates that were held with a delta of 0
        """
        return [
            approx
            for approx, status in self.history
            if status.updated and not status.held
        ]

    @property
    @history_exception
    def latest_update(self) -> EPMeanField:
        """
        Last updated mean field
        """
        return self.updates[-1]

    @property
    @history_exception
    def previous_update(self) -> EPMeanField:
        """
        Last-but-one updated mean field
        """
        return self.updates[-2]

    @default_inf
    def kl_divergence(self) -> Union[float, np.ndarray]:
        """
        The KL Divergence between the mean fields produced by the last
        two updates.

        If there are less than two successful optimisations then this is
        infinite.
        """
        return self._mean_field_kl(self.latest_update, self.previous_update)

    @default_inf
    def evidence_divergence(self) -> Union[float, np.ndarray]:
        """
        The difference in the evidences between produced by the last two
        successful optimisations.

        If there are less than two successful optimisations then this is
        infinite. It is also infinite when either evidence is NaN (a factor
        search that estimates no evidence, or a non-finite evidence term, see
        ``EPMeanField.log_evidence``), so an evidence-based stopping rule can
        never claim convergence on a NaN (PyAutoFit#1713).
        """
        successes = [
            approx for approx, status in self.history if status and not status.held
        ]
        if len(successes) < 2:
            return float("inf")
        previous, latest = successes[-2:]
        divergence = _log_evidence(latest) - _log_evidence(previous)
        if np.any(np.isnan(divergence)):
            return float("inf")
        return divergence

    @property
    def evidences(self) -> List[float]:
        """
        Evidences from successful optimisations with None as a placeholder
        when optimisation failed.
        """
        return [
            _log_evidence(approx) if status.updated else None
            for approx, status in self.history
        ]

    @property
    def kl_divergences(self) -> List[float]:
        """
        Evidences from successful optimisations with None as a placeholder
        when optimisation failed.
        """
        divergences = []
        for i in range(1, len(self.history)):
            previous, previous_success = self.history[i - 1]
            current, current_success = self.history[i]
            if previous_success.updated and current_success.updated:
                divergences.append(self._mean_field_kl(current, previous))
            else:
                divergences.append(None)
        return divergences


def _divergence(message, other) -> float:
    """
    The largest KL(message || other) of the elements of a message, or infinity where it
    cannot be trusted: an undefined or negative value is no evidence of convergence.

    `TruncatedNormalMessage.kl` can be wrong, and even minus infinity, far outside the
    limits, so `exact_kl` is taken of a message that has it.
    """
    message = getattr(message, "base_message", message)
    other = getattr(other, "base_message", other)
    kl = np.asarray(getattr(message, "exact_kl", message.kl)(other), dtype=float)
    # Rounding can leave the divergence of two equal messages just below zero
    if not np.all(kl > -1e-6):
        return float("inf")
    return float(np.max(kl))


class SweepResidual:
    def __init__(self):
        """
        How far one sweep was from a fixed point of EP.

        At a fixed point the fit of every factor's tilted distribution gives back the
        global mean field. The residual of a factor's variable is the KL divergence of
        the fitted marginal from the global one, KL(q* || q), before any damping: a
        damped update moves the mean field by less, but is no nearer to converging.

        Attributes
        ----------
        value
            The largest residual over the factors, their variables and the elements of
            each variable.
        factor, variable
            The names of where it is.
        rejected
            The (factor, variable) names whose update did not take place, because the
            optimiser failed or the projection was invalid. Their messages are not at a
            fixed point, whatever the residual.
        """
        self.value = 0.0
        self.factor: Optional[str] = None
        self.variable: Optional[str] = None
        self.rejected: List[Tuple[str, str]] = []

    def add(self, new_model_dist, factor_approx, status: Status):
        """
        Include the update of one factor.

        Parameters
        ----------
        new_model_dist
            The mean field fitted to the factor's tilted distribution.
        factor_approx
            The factor with its cavity and global mean field before the update.
        status
            The status of the update after its projection.
        """
        name = factor_approx.factor.name
        # An invalid projection made flat or damped further is accepted, but it is not
        # the update that the residual is about.
        replaced = (
            status.flag is StatusFlag.BAD_PROJECTION
            and status.changed is not None
            and all(status.changed.values())
        )
        for variable, message in factor_approx.model_dist.items():
            if status.changed is None or replaced:
                accepted = status.success
            else:
                accepted = status.changed.get(variable, True)
            if not accepted:
                self.rejected.append((name, variable.name))
                continue
            if variable not in new_model_dist.keys():
                continue
            residual = _divergence(new_model_dist[variable], message)
            if self.factor is None or residual > self.value:
                self.value = residual
                self.factor, self.variable = name, variable.name

    def is_below(self, tol: float) -> bool:
        """
        Whether every update of the sweep took place and left a residual below ``tol``.
        """
        return self.factor is not None and not self.rejected and self.value < tol

    def __repr__(self):
        return (
            f"SweepResidual({self.value:.4g}, factor={self.factor}, "
            f"variable={self.variable}, rejected={len(self.rejected)})"
        )


class EPHistory:
    def __init__(
            self,
            callbacks: Tuple[EPCallBack, ...] = (),
            kl_tol: Optional[float] = 1e-1,
            evidence_tol: Optional[float] = None,
            residual_tol: Optional[float] = None,
    ):
        """
        Track the history an an EP Optimization.

        Facilitates computation of termination metrics.

        Parameters
        ----------
        callbacks
            Custom callbacks which can be used to terminate
            optimisation
        kl_tol
            The minimum KL Divergence between the mean fields
            produced by two consecutive optimisations below which
            optimisation is terminated.

            If None this termination condition is ignored.
        evidence_tol
            The minimum difference in evidence between the mean
            fields produced by two consecutive optimisations below
            which optimisation is terminated.

            If None this termination condition is ignored.
        residual_tol
            The largest undamped residual (`SweepResidual`) of a whole sweep below
            which optimisation is terminated at the end of that sweep, from the second
            sweep on. A sweep in which any update failed or was rejected is never
            converged. The residuals of each sweep are kept in `sweep_residuals`.

            Unlike `kl_tol` it is not a sum over the variables of the graph, is not
            made smaller by damping, and is not read off the update of a single
            factor. Either condition terminates a run, so pass `kl_tol=None` for this
            one to decide alone. A factor fitted by a stochastic search never has a
            residual below the noise of the search.

            If None, the default, no residual is computed.
        """
        self._callbacks = callbacks
        self.history = {}
        self._mean_field_kl = MeanFieldKL()

        self.kl_tol = kl_tol
        self.evidence_tol = evidence_tol
        self.residual_tol = residual_tol
        self.sweep_residuals: List[SweepResidual] = []

    def start_sweep(self, sweep: int):
        """
        Start the residual of a sweep; that of index 0 starts a new run.
        """
        if self.residual_tol is None:
            return
        if sweep == 0:
            self.sweep_residuals = []
        self.sweep_residuals.append(SweepResidual())

    def add_residual(self, new_model_dist, factor_approx, status: Status):
        """
        Include the update of one factor in the residual of the present sweep.
        """
        if self.residual_tol is not None:
            self.sweep_residuals[-1].add(new_model_dist, factor_approx, status)

    def is_sweep_converged(self) -> bool:
        """
        True if the sweep that just finished, which is not the first of the run, has a
        largest undamped residual below `residual_tol`.
        """
        if self.residual_tol is None or len(self.sweep_residuals) < 2:
            return False
        residual = self.sweep_residuals[-1]
        if residual.rejected and residual.value < self.residual_tol:
            names = sorted({f"{v} of {f}" for f, v in residual.rejected})
            logger.warning(
                f"Every accepted update of this sweep is converged, but these were "
                f"not made: {', '.join(names)}. The sweeps continue."
            )
        return residual.is_below(self.residual_tol)

    def __getitem__(self, factor: Factor) -> FactorHistory:
        """
        Retrieve the history associated with a given factor.
        """
        try:
            return self.history[factor]
        except KeyError:
            self.history[factor] = FactorHistory(factor, self._mean_field_kl)
            return self.history[factor]

    def items(self):
        return self.history.items()

    def __call__(
            self, factor: Factor, approx: EPMeanField, status: Status = Status()
    ) -> bool:
        """
        Add history for a given factor and determine whether optimisation
        should terminate.

        Parameters
        ----------
        factor
            A factor in the optimisation
        approx
            A mean field produced by optimisation of the factor
        status
            A status describing whether the optimisation was successful

        Returns
        -------
        A boolean indicating whether optimisation should terminate because
        divergence has dropped below a given tolerance or a callback evaluated
        to True.
        """
        self[factor](approx, status)
        if status.success:
            if any([callback(factor, approx, status) for callback in self._callbacks]):
                return True

            return not status.held and self.is_converged(factor)

        return False

    def is_kl_converged(self, factor: Factor) -> bool:
        """
        True if the KL Divergence between the mean fields produced by
        two consecutive, successful optimisations is below the specified
        tolerance.
        """
        # The KL of two truncated messages can come out as minus infinity
        return -np.inf < self[factor].kl_divergence() < self.kl_tol

    def is_kl_evidence_converged(self, factor: Factor) -> bool:
        """
        True if the difference in evidence between produced by two consecutive,
        successful optimisations is below the specified tolerance.
        """
        evidence_divergence = self[factor].evidence_divergence()

        if evidence_divergence < 0:
            logger.warning(f"Evidence for factor {factor} has decreased")

        return abs(evidence_divergence) < self.evidence_tol

    def is_converged(self, factor: Factor) -> bool:
        """
        True if either convergence condition is met.
        """
        if self.kl_tol and self.is_kl_converged(factor):
            return True
        if self.evidence_tol and self.is_kl_evidence_converged(factor):
            return True
        return False

    def full_history(self, factor_order=None):
        factor_order = factor_order or self.history.keys()
        return [
            (f, approx, stat)
            for iteration in zip(
                *(zip(repeat(f), self.history[f].history) for f in factor_order)
            )
            for f, (approx, stat) in iteration
        ]

    def mean_field_history(self, factor_order=None):
        return [
            approx.mean_field for _, approx, _ in self.full_history(factor_order)
        ]

    def variable_history(self, factor_order=None):
        history = {}
        for mf in self.mean_field_history(factor_order):
            for v, m in mf.items():
                history.setdefault(v, []).append(m)

        return history

    def evidences(self, factor_order=None):
        history = self.full_history(factor_order)
        return [_log_evidence(approx) for _, approx, status in history]

    def kl_divergences(self, factor_order=None):
        approxs = [approx for _, approx, _ in self.full_history(factor_order)]
        n = len(self.history)
        return [
            self._mean_field_kl(current, previous)
            for current, previous in zip(approxs[n:], approxs)
        ]
