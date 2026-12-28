"""
Adaptive Gauss–Hermite refinement of the Laplace projection of a low-dimensional
factor (PyAutoFit#1823).

EP projects by matching the moments of the tilted density. The Laplace projection
takes its mode and curvature instead, which differ from the mean and covariance when
the density is skewed. This module computes the moments, starting from the Laplace
projection: a tensor Gauss–Hermite rule is placed on a Gaussian with the mean and full
covariance found so far, the tilted moments under it give the next Gaussian, and so on
until the two agree. It reuses the node solver of the nested quadrature
(`laplace.moments`), here with every variable an inner one.

The integral runs over the base coordinates of the messages, in which the cavity is a
density (see `laplace.moments`), so no Jacobian appears and the normalisation is
Ẑ = ∫ f q_cavity.

A rule cannot show by itself that it missed something. The moments are therefore
computed once more with one node fewer per dimension on a Gaussian ``CHECK_SCALE`` times
as wide. If the two rules disagree (heavy tails, edges, several modes), the Laplace
projection is kept.

Both rules can step over a narrow peak between their nodes. So the density is also
summed on a fine grid along each principal axis through the mean, which has to agree
with the rule along that line. The grid also spans the cavity, more coarsely, so a
peak there that is narrower than about a tenth of the cavity can be missed. With more
than one dimension, a peak away from all the axes goes unnoticed.

A Gamma or Beta variable is integrated in its log or logit (`laplace.unconstrained`),
where a shape below one has an exponential tail that the rule follows badly. If it is the
only parameter, the fine grid is taken in place of the rule. Otherwise the two rules also
have to agree on the mean and variance of the variable itself, and there are two more
ways to the moments of such a factor:

- `SeparateProjection`, tried first, for parameters that are independent under the tilted
  density, such as the elements of an array: each has a grid of its own, however many
  there are.
- `NestedProjection`, tried last, for one or two such variables that are coupled to each
  other or to others: a quadrature over them, with a Laplace fit of the others at each node.

No random numbers are drawn.
"""
import itertools
import math
from copy import copy
from operator import attrgetter
from typing import Callable, List, Optional, Tuple

import numpy as np

from autofit.graphical.laplace.moments import (
    EDGE_MASS,
    MomentProjection,
    _Conditional,
    _has_bounded_support,
    _logsumexp,
    _mass_beyond_limits,
)
from autofit.graphical.laplace.unconstrained import (
    UnconstrainedApproximation,
    UnconstrainedMessage,
)
from autofit.graphical.mean_field import MeanField, is_message
from autofit.graphical.utils import Status
from autofit.messages.composed_transform import TransformedMessage

#: The fewest nodes per dimension. The check uses one node fewer, and with four nodes
#: it rejects even a Gaussian.
MIN_NODES = 6

#: At most this many Gaussians are tried.
MAX_PASSES = 12

#: The rule has converged when the moments differ from those of the Gaussian it is
#: placed on by less than this many std (mean) and this fraction (covariance).
MEAN_TOL = 0.03
COVARIANCE_TOL = 0.05

#: The two rules agree when they differ by less than this: std, fraction and nats.
CHECK_MEAN_TOL = 0.05
CHECK_COVARIANCE_TOL = 0.1
CHECK_LOG_NORM_TOL = 0.05
CHECK_SCALE = 1.4

#: The line check covers this many std each side, with this many steps per node.
LINE_RANGE = 6.0
LINE_STEPS = 5
# How fast its steps grow outside that range
LINE_GROWTH = 1.15
#: Parameters are independent when their correlations given the others are below the
#: first, and the density at points away from the mode is the product of the changes along
#: each axis to within the second (nats).
MAX_CORRELATION = 0.02
SEPARATE_TOL = 0.02
#: The fine grid of `SeparateProjection` has the steps that belong to this many nodes.
SEPARATE_NODES = 8
# The most points it has there on each side, which reach about 17 widths of the cavity
MAX_OUTER_POINTS = 250


class _Unreliable(Exception):
    """The rule does not give moments that can be trusted; says why."""


class _Moments:
    def __init__(self, nodes: np.ndarray, log_weights: np.ndarray):
        """The normalisation, mean and covariance of weighted nodes (n_nodes, d)."""
        self.nodes = nodes
        self.log_weights = log_weights
        self.log_norm = _logsumexp(log_weights)
        if not np.isfinite(self.log_norm):
            raise _Unreliable("no finite tilted mass at the nodes")
        weights = np.exp(log_weights - self.log_norm)
        self.mean = weights @ nodes
        deviations = nodes - self.mean
        self.covariance = (weights[:, None] * deviations).T @ deviations
        try:
            self.chol = np.linalg.cholesky(self.covariance)
        except np.linalg.LinAlgError:
            raise _Unreliable("the tilted mass falls on too few nodes")

    def difference(self, mean, chol) -> Tuple[float, float]:
        """
        The largest differences of the mean and the covariance from those of
        N(mean, chol cholᵀ), in units of its std and variance.
        """
        whitened_mean = np.linalg.solve(chol, self.mean - mean)
        half = np.linalg.solve(chol, self.chol)
        return (
            float(np.max(np.abs(whitened_mean))),
            float(np.max(np.abs(half @ half.T - np.eye(len(mean))))),
        )


def fallback_reason(factor_approx, mean_field, max_size: int) -> Optional[str]:
    """Why the refinement does not apply to a factor, or ``None`` when it does."""
    if not hasattr(factor_approx, "cavity_dist"):
        return "not a FactorApproximation"
    if factor_approx.deterministic_variables:
        return "the factor has deterministic variables"
    size = sum(np.size(mean_field[v].mean) for v in factor_approx.free_variables)
    if size > max_size:
        return f"{size} free parameters exceed gauss_hermite_max_size={max_size}"
    return None


def _line_grid(step: float, centre: float, width: float) -> np.ndarray:
    """
    A grid with this ``step`` within ``LINE_RANGE`` of 0. Its steps then grow, up to the
    same share of ``width``, until it covers the cavity of this ``centre`` and ``width``
    or has ``MAX_OUTER_POINTS`` on a side.
    """
    n = round(LINE_RANGE / step)
    inner = step * np.arange(-n, n + 1)
    if not (np.isfinite(centre) and np.isfinite(width)):
        return inner

    def outer(end):
        x, h, points = inner[-1], step, []
        while x < end and len(points) < MAX_OUTER_POINTS:
            h = max(step, min(h * LINE_GROWTH, step * width))
            x += h
            points.append(x)
        return np.array(points)

    reach = LINE_RANGE * width
    return np.concatenate(
        [-outer(reach - centre)[::-1], inner, outer(reach + centre)]
    )


class GaussHermiteProjection(MomentProjection):
    """
    One refinement of the Laplace projection of ``factor_approx``, whose mode is
    ``params``, with ``n`` nodes per parameter and the other settings of ``optimiser``
    (a ``LaplaceOptimiser``).
    """

    def __init__(self, optimiser, factor_approx, mean_field, params, n: int):
        super().__init__(optimiser, factor_approx, mean_field, params)
        self.n = n

    def _split(self, distant):
        free = sorted(self.factor_approx.free_variables, key=attrgetter("id"))
        return [], free, frozenset()

    def _moments(self, n: int, mean, chol) -> _Moments:
        """
        The tilted moments from ``n`` nodes per dimension placed on N(mean, chol cholᵀ).
        """
        d = len(mean)
        z, w = np.polynomial.hermite_e.hermegauss(n)
        # The weights of N(0, 1) divided by its density: the rule then sums the
        # integrand itself
        log_w = np.log(w) + 0.5 * z**2
        z = np.array(list(itertools.product(z, repeat=d)))
        log_w = np.array([sum(t) for t in itertools.product(log_w, repeat=d)])
        log_det = float(np.sum(np.log(np.diag(chol))))
        nodes = mean + z @ chol.T
        return _Moments(nodes, log_w + log_det + self._log_tilted(nodes))

    def _log_tilted(self, nodes) -> np.ndarray:
        """The log of the tilted density at each of the flat base ``nodes``."""
        conditional = _Conditional(self.factor_approx, {})
        with np.errstate(all="ignore"):
            values = np.array(
                [
                    float(conditional(self._unflatten(u))) if inside else -math.inf
                    for u, inside in zip(nodes, self._inside_support(nodes))
                ]
            )
        self.f_count += conditional.f_count
        if np.any(np.isnan(values) | (values == math.inf)):
            raise _Unreliable("the tilted density is not finite at a node")
        return values

    def _cavity_scale(self) -> Tuple[np.ndarray, np.ndarray]:
        """The flat mean and std of the cavity in base coordinates."""
        means, stds = [], []
        for v in self.inner:
            shape = self.shapes[v]
            message = self.factor_approx.cavity_dist.get(v)
            if not is_message(message):
                # A flat cavity, which gives the grid nothing to cover
                means.append(np.zeros(shape).ravel())
                stds.append(np.full(shape, math.inf).ravel())
                continue
            message = getattr(message, "base_message", message)
            means.append(np.broadcast_to(message.mean, shape).ravel())
            stds.append(np.broadcast_to(np.sqrt(message.variance), shape).ravel())
        return np.concatenate(means), np.concatenate(stds)

    def _check_lines(self, n: int, mean, chol):
        """
        Compare the rule with a grid along each column of ``chol``, which is fine over
        the width of the rule and also covers that of the cavity.
        """
        z, w = np.polynomial.hermite_e.hermegauss(n)
        log_w = np.log(w) + 0.5 * z**2

        for axis in chol.T:
            grid = self._grid_along(axis, n, mean)
            log_step = np.log(np.gradient(grid))
            rule = _Moments(z[:, None], log_w + self._log_tilted(mean + z[:, None] * axis))
            fine = _Moments(
                grid[:, None], log_step + self._log_tilted(mean + grid[:, None] * axis)
            )
            self._check_agreement(rule, fine, "a fine grid along a line disagrees")

    def _grid_along(self, axis, n: int, mean) -> np.ndarray:
        """The steps of the fine grid through ``mean``, in units of ``axis``."""
        cavity_mean, cavity_std = self._cavity_scale()
        # Where the cavity lies along this line
        u = axis / cavity_std
        width = 1 / np.linalg.norm(u)
        centre = width**2 * (u @ ((cavity_mean - mean) / cavity_std))
        return _line_grid(LINE_RANGE / (LINE_STEPS * n), centre, width)

    def _grid_moments(self, n: int, mean, chol) -> _Moments:
        """
        The tilted moments of a single parameter from the fine grid, which have to agree
        with those from every second point of it.
        """
        grid = self._grid_along(chol[:, 0], n, mean)
        nodes = mean + grid[:, None] * chol[:, 0]
        log_tilted = self._log_tilted(nodes)
        moments, check = (
            _Moments(
                nodes[::stride],
                np.log(np.gradient(nodes[::stride, 0])) + log_tilted[::stride],
            )
            for stride in (1, 2)
        )
        self._check_agreement(moments, check, "a grid of half as many points disagrees")
        self._check_unconstrained(moments, check)
        return moments

    def _check_unconstrained(self, moments: _Moments, check: _Moments):
        """
        Compare the mean and variance of each Gamma and Beta variable, which are what is
        projected and depend on the tails of its log or logit.
        """
        for v, (_, s) in zip(self.inner, self._slices()):
            message = self.mean_field[v]
            if not isinstance(message, UnconstrainedMessage):
                continue
            projected, other = (
                message.project(m.nodes[:, s], m.log_weights[:, None])
                for m in (moments, check)
            )
            mean_difference = np.max(
                np.abs(other.mean - projected.mean) / np.sqrt(projected.variance)
            )
            variance_difference = np.max(
                np.abs(other.variance / projected.variance - 1)
            )
            if not (
                mean_difference <= CHECK_MEAN_TOL
                and variance_difference <= CHECK_COVARIANCE_TOL
            ):
                raise _Unreliable(
                    f"two rules disagree by {mean_difference:.2g} std in the mean of "
                    f"{v.name} and {variance_difference:.2g} in its relative variance"
                )

    @staticmethod
    def _check_agreement(moments: _Moments, check: _Moments, label: str):
        mean_difference, covariance_difference = check.difference(
            moments.mean, moments.chol
        )
        log_norm_difference = abs(check.log_norm - moments.log_norm)
        if (
            mean_difference > CHECK_MEAN_TOL
            or covariance_difference > CHECK_COVARIANCE_TOL
            or log_norm_difference > CHECK_LOG_NORM_TOL
        ):
            raise _Unreliable(
                f"{label} by {mean_difference:.2g} std in the mean, "
                f"{covariance_difference:.2g} in the relative covariance and "
                f"{log_norm_difference:.2g} in log Z"
            )

    def _inside_support(self, nodes) -> np.ndarray:
        """Whether each of the flat base ``nodes`` is inside every message's limits."""
        inside = np.ones(len(nodes), dtype=bool)
        for v, (_, s) in zip(self.inner, self._slices()):
            limits = self.mean_field[v]._support_kwargs
            inside &= np.all(
                (nodes[:, s] >= limits.get("lower_limit", -math.inf))
                & (nodes[:, s] <= limits.get("upper_limit", math.inf)),
                axis=1,
            )
        return inside

    def _check_support(self, moments: _Moments):
        """
        A limit of a variable's support cuts the tilted density off, which a
        polynomial rule cannot follow, unless next to no mass lies beyond it.
        """
        std = np.sqrt(np.diag(moments.covariance))
        for v, (_, s) in zip(self.inner, self._slices()):
            message = self.mean_field[v]
            if _has_bounded_support(message) and np.any(
                _mass_beyond_limits(message, moments.mean[s], std[s]) > EDGE_MASS
            ):
                raise _Unreliable(f"{v.name} reaches a limit of its support")

    def _converged_moments(self) -> _Moments:
        n = self.n
        node = self._solve_node({}, 0.0, self.start)
        if not node.ok:
            raise _Unreliable(node.reason)

        mean, chol = node.mode, node.chol_cov
        # The rule then only finds where the grid has to be
        is_line = len(mean) == 1 and isinstance(
            self.mean_field[self.inner[0]], UnconstrainedMessage
        )
        for _ in range(MAX_PASSES):
            moments = self._moments(n, mean, chol)
            self.n_passes += 1
            mean_difference, covariance_difference = moments.difference(mean, chol)
            if mean_difference < MEAN_TOL and covariance_difference < COVARIANCE_TOL:
                break
            mean, chol = moments.mean, moments.chol
        else:
            if not is_line:
                raise _Unreliable(f"the moments did not settle in {MAX_PASSES} passes")

        if is_line:
            return self._grid_moments(n, mean, chol)

        self._check_support(moments)
        check = self._moments(n - 1, mean, CHECK_SCALE * chol)
        self._check_agreement(moments, check, "two rules disagree")
        self._check_unconstrained(moments, check)
        self._check_lines(n, mean, chol)
        return moments

    def __call__(self) -> MeanField:
        """The moment-matched mean field; raises if the rule is not reliable."""
        moments = self._converged_moments()
        self.n_nodes = len(moments.log_weights)
        nodes = {
            v: moments.nodes[:, s].reshape((self.n_nodes,) + self.shapes[v])
            for v, (_, s) in zip(self.inner, self._slices())
        }
        # Projected in base coordinates: the physical value of a node far in the tail
        # can round to the limit of a Uniform prior, whose base value is infinite
        base = self.base_mean_field.from_weighted_nodes(
            nodes, moments.log_weights, log_norm=moments.log_norm
        )
        dists = {}
        for v, message in self.mean_field.items():
            if v in nodes:
                dists[v] = (
                    message.with_base(base[v])
                    if isinstance(message, TransformedMessage)
                    else base[v]
                )
            elif v in self.mean_field.fixed_values:
                dists[v] = message
        projection = MeanField(dists, log_norm=moments.log_norm)
        if not projection.is_valid:
            raise _Unreliable("the projected messages are not valid")
        return projection


class SeparateProjection(GaussHermiteProjection):
    """
    The moments of parameters that are independent under the tilted density, each from a
    fine grid along its own axis through the mode ``params``. ``hessian`` is the precision
    of the Laplace fit there.
    """

    def __init__(self, optimiser, factor_approx, mean_field, params, hessian):
        super().__init__(optimiser, factor_approx, mean_field, params, SEPARATE_NODES)
        self.hessian = hessian

    def _check_separate(self, mode, std) -> float:
        """
        Raise unless the parameters are independent. Returns the log density at the mode.
        """
        shapes = self.hessian.param_shapes
        precision = self.hessian.operator.to_dense()
        correlation = precision / np.sqrt(
            np.outer(np.diag(precision), np.diag(precision))
        )
        largest = np.max(np.abs(correlation - np.eye(shapes.splits[-1])))
        if largest > MAX_CORRELATION:
            raise _Unreliable(f"the parameters are correlated ({largest:.2g})")

        d = len(mode)
        signs = np.where(np.arange(d) % 2, -1.0, 1.0)
        # Each parameter alone in the two points, which are the last two nodes
        points = np.concatenate([np.ones((1, d)), signs[None]]) * 1.5 * std
        alone = (points[:, None, :] * np.eye(d)).reshape(2 * d, d)
        change = self._log_tilted(mode + np.concatenate([np.zeros((1, d)), alone, points]))
        peak, change = change[0], change[1:] - change[0]
        difference = change[-2:] - change[:-2].reshape(2, d).sum(axis=1)
        if not np.max(np.abs(difference)) < SEPARATE_TOL:
            raise _Unreliable("the parameters are not independent")
        return peak

    def __call__(self) -> MeanField:
        mode = self.shapes.flatten(self.start)
        variance = self.hessian.inv().diagonal()
        std = np.sqrt(self.shapes.flatten({v: variance[v] for v in self.inner}))
        log_norm = peak = self._check_separate(mode, std)

        dists = {
            v: message
            for v, message in self.mean_field.items()
            if v in self.mean_field.fixed_values
        }
        for v, (_, s) in zip(self.inner, self._slices()):
            message = self.mean_field[v]
            if isinstance(message, TransformedMessage) or _has_bounded_support(message):
                raise _Unreliable(f"{v.name} has a message with limits or a transform")
            to_physical = getattr(message, "to_physical", lambda u: u)
            means, variances = [], []
            for i in range(s.start, s.stop):
                axis = std[i] * np.eye(len(mode))[i]
                grid = self._grid_along(axis, self.n, mode)
                log_tilted = self._log_tilted(mode + grid[:, None] * axis)
                moments, check = (
                    _Moments(
                        to_physical(mode[i] + grid[::stride, None] * std[i]),
                        np.log(np.gradient(grid[::stride]) * std[i])
                        + log_tilted[::stride],
                    )
                    for stride in (1, 2)
                )
                self._check_agreement(
                    moments, check, "a grid of half as many points disagrees"
                )
                log_norm += moments.log_norm - peak
                means.append(moments.mean[0])
                variances.append(moments.covariance[0, 0])
                self.n_nodes += len(grid)
            shape = self.shapes[v]
            family = getattr(message, "family", None) or type(message)
            dists[v] = family.from_mode(
                np.reshape(means, shape)[()], np.reshape(variances, shape)[()], id_=message.id
            )
        self.n_passes = 1
        projection = MeanField(dists, log_norm=log_norm)
        if not projection.is_valid:
            raise _Unreliable("the projected messages are not valid")
        return projection


class NestedProjection(MomentProjection):
    """
    The nested quadrature of `laplace.moments`, over the Gamma and Beta variables. A
    second one with three quarters of the nodes has to agree with it, as a narrow peak
    can fall between the nodes.
    """

    def __init__(self, optimiser, factor_approx, mean_field, params):
        outer = [
            v
            for v in factor_approx.free_variables
            if isinstance(mean_field[v], UnconstrainedMessage)
        ]
        size = sum(np.size(mean_field[v].mean) for v in factor_approx.free_variables)
        if (
            len(outer) > optimiser.moment_max_outer
            or size > optimiser.moment_max_size
            or any(np.shape(mean_field[v].mean) for v in outer)
        ):
            raise _Unreliable(
                "a nested quadrature takes up to "
                f"moment_max_outer={optimiser.moment_max_outer} Gamma or Beta variables, "
                f"which are scalars, and moment_max_size={optimiser.moment_max_size} "
                "parameters"
            )
        super().__init__(optimiser, factor_approx, mean_field, params)

    def _split(self, distant):
        free = sorted(self.factor_approx.free_variables, key=attrgetter("id"))
        outer = [v for v in free if isinstance(self.mean_field[v], UnconstrainedMessage)]
        return outer, [v for v in free if v not in outer], frozenset()

    def __call__(self) -> MeanField:
        projection, n_nodes, n_passes = self._quadrature(), self.n_nodes, self.n_passes
        optimiser = self.optimiser
        self.optimiser = copy(optimiser)
        self.optimiser.n_quadrature = 3 * optimiser.n_quadrature // 4
        check = self._quadrature()
        self.optimiser, self.n_nodes, self.n_passes = optimiser, n_nodes, n_passes

        difference = max(
            np.max(np.abs(check[v].mean - projection[v].mean) / projection[v].std)
            for v in self.factor_approx.free_variables
        )
        variance_difference = max(
            np.max(np.abs(check[v].variance / projection[v].variance - 1))
            for v in self.factor_approx.free_variables
        )
        log_norm_difference = abs(check.log_norm - projection.log_norm)
        if not (
            difference <= CHECK_MEAN_TOL
            and variance_difference <= CHECK_COVARIANCE_TOL
            and log_norm_difference <= CHECK_LOG_NORM_TOL
        ):
            raise _Unreliable(
                f"two nested quadratures disagree by {difference:.2g} std in a mean, "
                f"{variance_difference:.2g} in a relative variance and "
                f"{log_norm_difference:.2g} in log Z"
            )
        return projection

    def _quadrature(self) -> MeanField:
        projection, status = super().__call__()
        if not status.success:
            raise _Unreliable("; ".join(status.messages))
        return projection


def _refinements(
    optimiser, factor_approx, mean_field, mode, hessian, n: int
) -> List[Callable[[], MomentProjection]]:
    """The ways to the moments of a factor, in the order they are to be tried."""
    args = (optimiser, factor_approx, mean_field, mode)
    size = sum(np.size(mode[v]) for v in factor_approx.free_variables)
    unconstrained = isinstance(factor_approx, UnconstrainedApproximation)

    refinements = []
    if unconstrained and size > 1 and hessian is not None:
        refinements.append(lambda: SeparateProjection(*args, hessian))
    if size <= optimiser.gauss_hermite_max_size:
        refinements.append(lambda: GaussHermiteProjection(*args, n))
    if unconstrained and size > 1:
        refinements.append(lambda: NestedProjection(*args))
    return refinements


def refine_projection(
    optimiser,
    factor_approx,
    mean_field,
    laplace: MeanField,
    mode,
    hessian,
    status: Status,
    n: int,
) -> Tuple[MeanField, Status]:
    """
    The Gauss–Hermite refinement of the projection ``laplace``, made at ``mode``, with
    ``n`` nodes per parameter. A factor on Gamma or Beta variables has other ways to the
    moments too, and the first that is reliable is taken.

    If the refinement does not apply to the factor, or no rule is reliable, ``laplace``
    is returned. The messages of the status say which, and why. For a factor on Gamma or
    Beta variables that is logged, the first time, as its projection is meant to have the
    mean and variance of the tilted distribution.
    """
    factor = getattr(factor_approx, "factor", factor_approx)
    name = getattr(factor, "name", factor)
    label = f"Gauss-Hermite refinement for {name}"
    unconstrained = isinstance(factor_approx, UnconstrainedApproximation)

    reason = fallback_reason(
        factor_approx,
        mean_field,
        math.inf if unconstrained else optimiser.gauss_hermite_max_size,
    )
    projection, f_count, reasons = None, 0, [reason] if reason else []
    for make in (
        ()
        if reasons
        else _refinements(optimiser, factor_approx, mean_field, mode, hessian, n)
    ):
        refinement = None
        try:
            refinement = make()
            projection = refinement()
        except _Unreliable as e:
            reasons.append(str(e))
        except Exception as e:
            # The factor may not be defined at the nodes. The Laplace projection
            # does not need them.
            reasons.append(f"{type(e).__name__}: {e}")
        f_count += refinement.f_count if refinement else 0
        if projection is not None:
            break

    if projection is not None:
        message = (
            f"{label}: n_nodes={refinement.n_nodes}, passes={refinement.n_passes}, "
            f"f_count={f_count}"
        )
    else:
        projection = laplace
        message = f"{label}: {'; '.join(reasons)}; Laplace projection kept"
        if unconstrained:
            optimiser.warn_once(
                "approximate projection",
                factor,
                f"Laplace: the updates of factor {name} have the mode and curvature of "
                f"its tilted distribution in log or logit space, not its mean and "
                f"variance, as no quadrature applies to it ({'; '.join(reasons)}). Its "
                f"posterior can be off by a sizeable part of its width.",
            )

    return (
        projection,
        Status(
            success=status.success,
            messages=status.messages + (message,),
            updated=status.updated,
            flag=status.flag,
            result=status.result,
        ),
    )
