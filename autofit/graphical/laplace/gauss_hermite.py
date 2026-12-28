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
have to agree on the mean and variance of the variable itself.

No random numbers are drawn.
"""
import itertools
import math
from operator import attrgetter
from typing import Optional, Sequence, Tuple

import numpy as np

from autofit.graphical.laplace.moments import (
    EDGE_MASS,
    MomentProjection,
    _Conditional,
    _has_bounded_support,
    _logsumexp,
    _mass_beyond_limits,
)
from autofit.graphical.laplace.unconstrained import UnconstrainedMessage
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
# The most points it has there on each side, which reach about 17 widths of the cavity
MAX_OUTER_POINTS = 250


class _Unreliable(Exception):
    """The rule does not give moments that can be trusted; says why."""


class _Disagreement(_Unreliable):
    """Two rules give different moments. More nodes may help."""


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
                raise _Disagreement(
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
            raise _Disagreement(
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


def refine_projection(
    optimiser,
    factor_approx,
    mean_field,
    laplace: MeanField,
    mode,
    status: Status,
    n_nodes: Sequence[int],
) -> Tuple[MeanField, Status]:
    """
    The Gauss–Hermite refinement of the projection ``laplace``, made at ``mode``, with
    the first of ``n_nodes`` per parameter whose rule passes its checks.

    If the refinement does not apply to the factor, or its rule is not reliable,
    ``laplace`` is returned. The messages of the status say which, and why.
    """
    factor = getattr(factor_approx, "factor", factor_approx)
    label = f"Gauss-Hermite refinement for {getattr(factor, 'name', factor)}"

    reason = fallback_reason(
        factor_approx, mean_field, optimiser.gauss_hermite_max_size
    )
    projection = laplace
    applies, f_count = reason is None, 0
    for n in n_nodes if applies else ():
        refinement = GaussHermiteProjection(
            optimiser, factor_approx, mean_field, mode, n
        )
        try:
            projection, reason = refinement(), None
            break
        except _Disagreement as e:
            reason = str(e)
            f_count += refinement.f_count
        except _Unreliable as e:
            reason = str(e)
            break
        except Exception as e:
            # The factor may not be defined at the nodes. The Laplace projection
            # does not need them.
            reason = f"{type(e).__name__}: {e}"
            break
    if reason is None:
        message = (
            f"{label}: n_nodes={refinement.n_nodes}, passes={refinement.n_passes}, "
            f"f_count={f_count + refinement.f_count}"
        )
    else:
        message = f"{label}: {reason}; Laplace projection kept"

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
