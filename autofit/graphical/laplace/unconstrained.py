"""
Laplace fits of factors on Gamma and Beta variables, made in log and logit space.

A `GammaMessage` lives on x > 0 and a `BetaMessage` on 0 < x < 1, and both are often
skewed. The tilted density of such a variable can have its mode on a limit, where there
is no curvature to project, and its mode and curvature elsewhere are not its mean and
variance. In ``u = log x`` or ``u = logit x`` there is no limit, and the density is much
closer to a Gaussian.

`UnconstrainedApproximation` is the tilted distribution as a density of u, so with
``log |dx/du|``, and `LogMessage` and `LogitMessage` are Gaussians in u which stand in for
the messages. `LaplaceOptimiser` fits the two as it fits any other factor. The projection
that comes out is a `GammaMessage` or `BetaMessage` again, in one of two ways:

- **Weighted nodes** (`laplace.lattice`, or `laplace.moments`): the message with the mean
  and variance of x under the nodes.
- **A mode and curvature in u**, where the sum over the nodes does not apply or converge:
  the message whose own density of u has that mode and curvature. This is exact when the
  tilted density is a Gamma or Beta density itself, whatever its skewness.
"""
import logging
from typing import Dict, Optional, Tuple

import numpy as np

from autofit.graphical.laplace.gradient_check import uses_finite_differences
from autofit.graphical.laplace.line_search import OptimisationState
from autofit.graphical.mean_field import FactorApproximation, MeanField
from autofit.graphical.utils import Status
from autofit.mapper.variable import Variable
from autofit.mapper.variable_operator import VariableData
from autofit.messages.beta import BetaMessage
from autofit.messages.gamma import GammaMessage
from autofit.messages.normal import NormalMessage

logger = logging.getLogger(__name__)

#: `_scanned_start` looks at this many points on each side of the start, over this many
#: widths of the message, and goes through the parameters at most this often.
SCAN_POINTS = 20
SCAN_RANGE = 10.0
SCAN_ROUNDS = 3

# A value is kept off the limits of its support, which it would round to far in a tail
_ABOVE_ZERO = np.finfo(float).tiny
_BELOW_ONE = np.nextafter(1.0, 0.0)


class UnconstrainedMessage(NormalMessage):
    """
    A Gaussian in the unconstrained coordinate u of a variable x with a message of
    another family, ``family``.
    """

    family = None

    @staticmethod
    def to_physical(u):
        """x at u."""

    @staticmethod
    def to_unconstrained(x):
        """u at x."""

    @staticmethod
    def log_det(u) -> Tuple[np.ndarray, np.ndarray]:
        """``log |dx/du|`` and its derivative with respect to u."""

    @staticmethod
    def log_density(u, message) -> np.ndarray:
        """
        The log density of u under a message of ``family``. Unlike that of x, it keeps
        its digits where x rounds to a limit.
        """

    @staticmethod
    def mode_and_variance(message) -> Tuple[np.ndarray, np.ndarray]:
        """The mode, and the inverse curvature there, of a message's density of u."""

    @staticmethod
    def parameters_at(mode, variance) -> Tuple[np.ndarray, np.ndarray]:
        """The inverse of `mode_and_variance`: the parameters of the message."""

    @staticmethod
    def moments(message) -> Tuple[np.ndarray, np.ndarray]:
        """The mean and variance of u under a message."""

    @classmethod
    def like(cls, *messages) -> "UnconstrainedMessage":
        """
        The Gaussian with the mode and curvature in u of the first of ``messages`` that
        has any, for each element. The others only serve a product of messages that
        is not a proper distribution.
        """
        mode, variance = np.zeros(messages[0].shape), np.ones(messages[0].shape)
        for message in reversed(messages):
            with np.errstate(all="ignore"):
                m, v = cls.mode_and_variance(message)
            usable = np.isfinite(m) & np.isfinite(v) & (v > 0)
            mode, variance = np.where(usable, m, mode), np.where(usable, v, variance)
        return cls(mode[()], np.sqrt(variance)[()], id_=messages[0].id)

    @classmethod
    def with_moments(cls, message) -> Optional["UnconstrainedMessage"]:
        """
        The Gaussian with the mean and variance of u under ``message``, or ``None`` if
        the message has none, as one that is flat in x.
        """
        with np.errstate(all="ignore"):
            mean, variance = cls.moments(message)
        if not np.all(np.isfinite(mean) & np.isfinite(variance) & (variance > 0)):
            return None
        return cls(mean, np.sqrt(variance), id_=message.id)

    def matched(self):
        """The message of ``family`` with this mode and curvature in u."""
        return self.family(*self.parameters_at(self.mean, self.variance), id_=self.id)

    @classmethod
    def project(cls, samples, log_weight_list=None, **kwargs):
        """
        The message of ``family`` with the mean and variance of x over weighted
        ``samples`` of u.
        """
        x = cls.to_physical(np.asarray(samples, dtype=float))
        if log_weight_list is None:
            log_weight_list = np.zeros_like(x)
        weights = np.exp(log_weight_list - np.max(log_weight_list, axis=0))
        weights = weights / np.sum(weights, axis=0)
        mean = np.sum(weights * x, axis=0)
        variance = np.sum(weights * (x - mean) ** 2, axis=0)
        return cls.family.from_mode(mean, variance, **kwargs)


class LogMessage(UnconstrainedMessage):
    """``u = log x`` of a Gamma variable, whose density of u is ∝ exp(αu − βeᵘ)."""

    family = GammaMessage
    to_unconstrained = staticmethod(np.log)

    @staticmethod
    def to_physical(u):
        return np.maximum(np.exp(u), _ABOVE_ZERO)

    @staticmethod
    def log_det(u):
        return u, np.ones_like(u)

    @staticmethod
    def log_density(u, message):
        return message.alpha * u - message.beta * np.exp(u) - message.log_partition()

    @staticmethod
    def mode_and_variance(message):
        # Arrays, as Python floats raise on a division by zero
        alpha, beta = np.asarray(message.alpha), np.asarray(message.beta)
        return np.log(alpha / beta), 1 / alpha

    @staticmethod
    def parameters_at(mode, variance):
        return 1 / variance, np.exp(-mode) / variance

    @staticmethod
    def moments(message):
        from scipy.special import digamma, polygamma

        return (
            digamma(message.alpha) - np.log(message.beta),
            polygamma(1, message.alpha),
        )


class LogitMessage(UnconstrainedMessage):
    """
    ``u = log(x / (1 − x))`` of a Beta variable, whose density of u is ∝ xᵅ (1 − x)ᵝ.
    """

    family = BetaMessage

    @staticmethod
    def to_physical(u):
        return np.clip(np.exp(-np.logaddexp(0.0, -u)), _ABOVE_ZERO, _BELOW_ONE)

    @staticmethod
    def to_unconstrained(x):
        return np.log(x) - np.log1p(-x)

    @staticmethod
    def log_det(u):
        return -np.logaddexp(0.0, -u) - np.logaddexp(0.0, u), -np.tanh(u / 2)

    @staticmethod
    def log_density(u, message):
        return (
            -message.alpha * np.logaddexp(0.0, -u)
            - message.beta * np.logaddexp(0.0, u)
            - message.log_partition()
        )

    @staticmethod
    def mode_and_variance(message):
        alpha, beta = np.asarray(message.alpha), np.asarray(message.beta)
        return np.log(alpha / beta), 1 / alpha + 1 / beta

    @classmethod
    def parameters_at(cls, mode, variance):
        x, rest = cls.to_physical(mode), cls.to_physical(-mode)
        return 1 / (variance * rest), 1 / (variance * x)

    @staticmethod
    def moments(message):
        from scipy.special import digamma, polygamma

        alpha, beta = message.alpha, message.beta
        return (
            digamma(alpha) - digamma(beta),
            polygamma(1, alpha) + polygamma(1, beta),
        )


_FAMILIES = {cls.family: cls for cls in (LogMessage, LogitMessage)}


class UnconstrainedApproximation:
    """
    The tilted distribution of a factor, as a density of the unconstrained coordinates of
    its Gamma and Beta variables. Values and gradients are with respect to these.

    Deterministic variables keep their coordinates: the cavity is evaluated at their
    value, which is a function of the free variables, and not integrated over them.
    """

    def __init__(
        self,
        factor_approx: FactorApproximation,
        messages: Dict[Variable, UnconstrainedMessage],
    ):
        self.physical = factor_approx
        self.messages = messages
        self.factor = factor_approx.factor
        self.fixed_values = factor_approx.fixed_values
        self.free_variables = factor_approx.free_variables
        self.deterministic_variables = factor_approx.deterministic_variables

        # Read by the quadrature rules for the place and width of the cavity in u
        self.cavity_dist = dict(factor_approx.cavity_dist)
        for v, message in messages.items():
            cavity = self.cavity_dist.pop(v, None)
            if isinstance(cavity, message.family):
                cavity = message.with_moments(cavity)
                if cavity is not None:
                    self.cavity_dist[v] = cavity

    def to_physical(self, values: Dict[Variable, np.ndarray]) -> VariableData:
        return VariableData(
            {
                v: self.messages[v].to_physical(u) if v in self.messages else u
                for v, u in values.items()
            }
        )

    def _log_det(self, values) -> Tuple[float, Dict[Variable, np.ndarray]]:
        total, gradient = 0.0, {}
        for v, message in self.messages.items():
            log_det, gradient[v] = message.log_det(values[v])
            total += np.sum(log_det)
        return total, gradient

    def __call__(self, values: Dict[Variable, np.ndarray]):
        physical = self.physical
        physical_values = {**self.fixed_values, **self.to_physical(values)}
        factor_value = self.factor(physical_values)
        total = np.sum(factor_value)
        physical_values.update(factor_value.deterministic_values)
        for v, message in physical.cavity_dist.items():
            coordinate = self.messages.get(v)
            if coordinate is not None and isinstance(message, coordinate.family):
                total = total + np.sum(coordinate.log_density(values[v], message))
            else:
                total = total + np.sum(message.logpdf(physical_values[v]))
        for v, coordinate in self.messages.items():
            if not isinstance(physical.cavity_dist.get(v), coordinate.family):
                total = total + np.sum(coordinate.log_det(values[v])[0])
        return total

    def func_gradient(self, values: Dict[Variable, np.ndarray]):
        """
        The value and gradient of the tilted log density.

        A factor without a gradient of its own is differentiated in u. A step in x would
        be too long for a variable that is small, such as a rate of 1e-9.
        """
        if uses_finite_differences(self.factor) and not self.deterministic_variables:
            return self._numerical_func_gradient(values)

        physical_values = self.to_physical(values)
        value, gradient = self.physical.func_gradient(physical_values)
        log_det, log_det_gradient = self._log_det(values)
        gradient = VariableData(gradient)
        for v, message in self.messages.items():
            dx_du = np.exp(message.log_det(values[v])[0])
            gradient[v] = gradient[v] * dx_du + log_det_gradient[v]
        return value + log_det, gradient

    def _numerical_func_gradient(self, values):
        cavity = self.physical.cavity_dist
        physical_values = {**self.fixed_values, **self.to_physical(values)}
        factor_value = self.factor(physical_values)
        f0 = float(np.sum(factor_value))
        log_cavity, cavity_gradient = cavity.logpdf_gradient(
            {v: physical_values[v] for v in cavity.keys()}
        )
        log_det, log_det_gradient = self._log_det(values)

        eps, gradient = self.factor.eps, {}
        for v, u in values.items():
            u = np.asarray(u, dtype=float)
            slope = np.zeros(u.shape)
            for index in np.ndindex(u.shape):
                shifted = u.copy()
                shifted[index] += eps
                x = self.messages[v].to_physical(shifted) if v in self.messages else shifted
                slope[index] = (
                    float(np.sum(self.factor({**physical_values, v: x}))) - f0
                ) / eps
            message = self.messages.get(v)
            if v in cavity_gradient:
                dx_du = 1.0 if message is None else np.exp(message.log_det(u)[0])
                slope = slope + cavity_gradient[v] * dx_du
            gradient[v] = (slope + log_det_gradient.get(v, 0.0))[()]
        return factor_value + log_cavity + log_det, VariableData(gradient)

    def physical_state(self, state: OptimisationState) -> OptimisationState:
        """The point of ``state`` as a state of the density of x."""
        return OptimisationState(
            self.physical,
            self.physical.func_gradient,
            self.to_physical(state.parameters),
        )


def unconstrained_variables(factor_approx, mean_field: MeanField):
    """The free variables of a factor that have to be fitted in log or logit space."""
    if not isinstance(factor_approx, FactorApproximation):
        return ()
    return tuple(
        v for v in factor_approx.free_variables if type(mean_field[v]) in _FAMILIES
    )


def optimise_approx(
    optimiser,
    factor_approx: FactorApproximation,
    mean_field: MeanField,
    params: Optional[VariableData],
    variables: Tuple[Variable, ...],
    **kwargs,
) -> Tuple[MeanField, Status]:
    """
    The projection by ``optimiser`` (a `LaplaceOptimiser`) of a factor of which
    ``variables`` are Gamma or Beta variables.
    """
    messages = {}
    for v in variables:
        candidates = [
            dist[v]
            for dist in (mean_field, factor_approx.cavity_dist, factor_approx.factor_dist)
            if type(dist.get(v)) is type(mean_field[v])
        ]
        messages[v] = _FAMILIES[type(mean_field[v])].like(*candidates)

    approx = UnconstrainedApproximation(factor_approx, messages)
    unconstrained = MeanField(
        {**mean_field, **messages}, log_norm=mean_field.log_norm
    )
    if params:
        params = VariableData(
            {
                v: messages[v].to_unconstrained(p) if v in messages else p
                for v, p in params.items()
            }
        )
    projection, status = optimiser.optimise_unconstrained(
        approx, unconstrained, params, **kwargs
    )
    if projection is unconstrained:
        # The search takes its first step on the width of the message. Where the factor is
        # much narrower, that step ends far out on a tail, with no way back.
        start = _scanned_start(approx, unconstrained)
        if start is not None:
            rescaled, params = start
            try:
                projection, retried = optimiser.optimise_unconstrained(
                    approx, rescaled, params, **kwargs
                )
            except Exception as e:
                logger.debug("The second search failed: %s: %s", type(e).__name__, e)
                return mean_field, status
            if projection is not rescaled:
                return _matched(projection), retried
        # Not fitted. The caller recognises the mean field it passed as no update.
        return mean_field, status
    return _matched(projection), status


def _scanned_start(
    approx: UnconstrainedApproximation, mean_field: MeanField
) -> Optional[Tuple[MeanField, VariableData]]:
    """
    A start for a search that failed: the highest point along each parameter in turn,
    and ``mean_field`` with the messages of the Gamma and Beta variables moved there, with
    the width of the density around it. The start is a little off that point. ``None`` if
    there is no such point.
    """
    from scipy.optimize import minimize_scalar

    variables = sorted(approx.free_variables, key=lambda v: v.id)
    x = {v: np.array(mean_field[v].mean, dtype=float) for v in variables}
    std = {
        v: np.broadcast_to(np.sqrt(mean_field[v].variance), x[v].shape)
        for v in variables
    }
    offsets = np.linspace(-SCAN_RANGE, SCAN_RANGE, 2 * SCAN_POINTS + 1)

    def value_at(v, index, value):
        shifted = x[v].copy()
        shifted[index] = value
        try:
            with np.errstate(all="ignore"):
                density = float(np.sum(approx({**x, v: shifted})))
        except Exception:
            # The factor may not be defined so far out
            return -np.inf
        return density if np.isfinite(density) else -np.inf

    best = -np.inf
    for _ in range(SCAN_ROUNDS):
        previous = best
        for v in variables:
            for index in np.ndindex(x[v].shape):
                centre = float(x[v][index])
                points = centre + offsets * std[v][index]
                values = [value_at(v, index, point) for point in points]
                i = int(np.argmax(values))
                if values[i] == -np.inf:
                    return None
                peak = minimize_scalar(
                    lambda value: -value_at(v, index, value),
                    bounds=(points[max(i - 1, 0)], points[min(i + 1, len(points) - 1)]),
                    method="bounded",
                    options={"xatol": 1e-6 * std[v][index]},
                )
                best = max(best, values[i], -peak.fun)
                x[v][index] = peak.x if -peak.fun >= values[i] else points[i]
        if best - previous < 1e-3:
            break

    messages = {}
    for v, message in approx.messages.items():
        width = np.empty(x[v].shape)
        for index in np.ndindex(x[v].shape):
            width[index] = _width_at(
                lambda value: value_at(v, index, value),
                float(x[v][index]),
                float(std[v][index]),
            )
        messages[v] = type(message)(x[v][()], width[()], id_=message.id)
        # At the peak itself a gradient is rounding error, which a search cannot follow
        x[v] = x[v] + 0.1 * width
    return (
        MeanField({**mean_field, **messages}, log_norm=mean_field.log_norm),
        VariableData({v: value[()] for v, value in x.items()}),
    )


def _width_at(log_density, peak: float, width: float) -> float:
    """
    How far from its ``peak`` a log density falls by a half, starting from ``width``.
    """
    top = log_density(peak)
    for _ in range(60):
        drop = top - min(log_density(peak - width), log_density(peak + width))
        if drop <= 2.0:
            break
        width /= 2.0
    return width / np.sqrt(max(2.0 * drop, 1.0)) if drop > 0 else width


def _matched(projection: MeanField) -> MeanField:
    """
    ``projection`` with the Gaussians in u left in it replaced by Gamma and Beta messages.

    The evidence stays that of a density with the value, mode and curvature of the
    tilted one. That density is now the message's.
    """
    dists, log_norm = dict(projection), projection.log_norm
    for v, message in projection.items():
        if isinstance(message, UnconstrainedMessage):
            u = message.mean
            dists[v] = matched = message.matched()
            log_norm = log_norm + np.sum(
                message.logpdf(u)
                - matched.logpdf(message.to_physical(u))
                - message.log_det(u)[0]
            )
    return MeanField(dists, log_norm=log_norm)
