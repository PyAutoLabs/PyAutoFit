"""
The mean and variance of the tilted distribution of a factor on Gamma or Beta variables,
by summing it over a lattice.

A Laplace fit gives the mode and curvature of the tilted density, which are not its mean
and variance unless it is a Gaussian. In the log of a Gamma variable and the logit of a
Beta one (`laplace.unconstrained`) it is smooth and falls off on both sides, so a sum over
equally spaced points (the trapezium rule) converges exponentially in their number. No
assumption about its shape is needed, unlike for a Gauss–Hermite rule, which has to be
close to a Gaussian times a polynomial.

- The lattice (`Lattice`) has its axes along those of the Laplace fit, and its steps are a
  fraction of the widths.
- It starts from the mode, and from any of a set of points over the cavity where the
  density is not negligible, so that it finds other peaks too. It grows from each to where
  the density is negligible.
- The steps are halved until the moments no longer change.

`SeparateProjection` does so for any number of parameters that are independent under the
tilted density, such as the elements of an array, with a lattice for each.
`LatticeProjection` does so for up to ``MAX_SIZE`` others, with one over them all. For any
other factor the projection has the mode and curvature (`UnconstrainedMessage.matched`),
and a warning is logged.
"""
import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from autofit.graphical.laplace.gauss_hermite import (
    GaussHermiteProjection,
    _Moments,
    _Unreliable,
    fallback_reason,
)
from autofit.graphical.laplace.moments import _has_bounded_support
from autofit.graphical.mean_field import MeanField
from autofit.graphical.utils import Status
from autofit.messages.composed_transform import TransformedMessage

#: The most coupled parameters. A lattice over one more takes some ten times the calls.
MAX_SIZE = 3

#: The step of the first lattice in widths of the Laplace fit. For a Gaussian the sum with
#: half of it is exact to rounding.
FIRST_STEP = 1.3
#: A lattice ends where the density is below that of its peak by this many nats.
DROP = 16.0
MAX_POINTS = 20000

#: Two lattices agree when their moments differ by less than this: std (mean), fraction
#: (covariance) and nats (log Z).
TOL = (0.01, 0.02, 0.01)
#: The same for the finest lattice within MAX_POINTS, if none agree that well.
LAST_TOL = (0.05, 0.1, 0.05)

#: Points over the cavity at which to look for other peaks, per parameter.
N_SEEDS = 32

#: Parameters are independent when their correlations given the others are below the
#: first, and the density away from the mode is the product of the changes along each axis
#: to within the second (nats), at this many points at each of these distances (std). Up
#: to MAX_SIZE of them are also compared at the points over the cavity.
MAX_CORRELATION = 0.02
SEPARATE_TOL = 0.02
SEPARATE_POINTS = 24
SEPARATE_DISTANCES = (1.0, 2.5)


def _normal_points(n: int, d: int) -> np.ndarray:
    """
    ``n`` points that cover a standard Gaussian of ``d`` dimensions evenly, always the
    same: a Halton sequence.
    """
    from scipy.special import ndtri

    def radical_inverse(i, base):
        value, scale = 0.0, 1.0
        while i:
            i, digit = divmod(i, base)
            scale /= base
            value += digit * scale
        return value

    return ndtri(
        [[radical_inverse(i, base) for base in (2, 3, 5)[:d]] for i in range(1, n + 1)]
    )


class Lattice:
    def __init__(
        self,
        log_density: Callable[[np.ndarray], np.ndarray],
        origin: np.ndarray,
        chol: np.ndarray,
        seeds: np.ndarray,
    ):
        """
        The integral of a density over a lattice.

        Parameters
        ----------
        log_density
            The log of the density at each of an array of points, (n, d).
        origin
            A point of the lattice where the density is not negligible.
        chol
            The axes of the lattice, as its columns: a Cholesky factor of the covariance.
        seeds
            Points near which to look for other peaks, (n, d).
        """
        self.log_density = log_density
        self.origin = origin
        self.chol = chol
        self.step = FIRST_STEP
        self.values: Dict[Tuple[int, ...], float] = {}
        d = len(origin)
        self._neighbours = [
            tuple(sign * (i == j) for j in range(d)) for i in range(d) for sign in (-1, 1)
        ]

        start = tuple([0] * d)
        self._evaluate([start])
        starts = {start}
        whitened = np.linalg.solve(chol, (seeds - origin).T).T / self.step
        for key in sorted({tuple(map(int, row)) for row in np.rint(whitened)}):
            try:
                self._evaluate([key])
                starts.add(key)
            except Exception:
                # The factor may not be defined so far out
                self.values.pop(key, None)
        self._grow(starts)

    def _nodes(self, keys) -> np.ndarray:
        return self.origin + (np.array(keys, dtype=float) * self.step) @ self.chol.T

    def _evaluate(self, keys: List[Tuple[int, ...]]):
        if len(self.values) + len(keys) > MAX_POINTS:
            raise _Unreliable(f"a lattice takes more than {MAX_POINTS} points")
        self.values.update(zip(keys, self.log_density(self._nodes(keys))))

    def _grow(self, starts):
        """
        Add the neighbours of ``starts``, then theirs, up to where the density is
        negligible.
        """
        frontier = list(starts)
        while frontier:
            floor = max(self.values.values()) - DROP
            new = {
                tuple(k + n for k, n in zip(key, neighbour))
                for key in frontier
                if self.values[key] > floor
                for neighbour in self._neighbours
            }
            frontier = sorted(new - self.values.keys())
            if frontier:
                self._evaluate(frontier)

    def _refine(self):
        """Halve the step."""
        self.step /= 2
        self.values = {
            tuple(2 * k for k in key): value for key, value in self.values.items()
        }
        self._grow(self.values)

    def _moments(self) -> _Moments:
        keys = list(self.values)
        log_volume = float(np.sum(np.log(np.diag(self.chol)))) + len(
            self.origin
        ) * math.log(self.step)
        return _Moments(
            self._nodes(keys), log_volume + np.array([self.values[key] for key in keys])
        )

    def moments(self, to_physical: Callable[[np.ndarray], np.ndarray]) -> _Moments:
        """
        The nodes and weights of the lattice whose moments agree with those of one with
        twice the step: those of the nodes, and of ``to_physical`` of them.
        """
        moments, difference = self._moments_or_none(), (math.inf,) * 3
        while True:
            try:
                self._refine()
            except _Unreliable:
                if moments is not None and np.all(np.less(difference, LAST_TOL)):
                    return moments
                raise _Unreliable(
                    f"the moments on a lattice of up to {MAX_POINTS} points still change"
                )
            last, moments = moments, self._moments()
            if last is not None:
                difference = self._difference(last, moments, to_physical)
                if np.all(np.less(difference, TOL)):
                    return moments

    def _moments_or_none(self) -> Optional[_Moments]:
        try:
            return self._moments()
        except _Unreliable:
            return None

    @staticmethod
    def _difference(last, moments, to_physical) -> Tuple[float, float, float]:
        mean, covariance = last.difference(moments.mean, moments.chol)

        def mean_and_variance(of):
            weights = np.exp(of.log_weights - of.log_norm)
            x = to_physical(of.nodes)
            m = weights @ x
            return m, weights @ (x - m) ** 2

        (m0, v0), (m1, v1) = map(mean_and_variance, (last, moments))
        with np.errstate(all="ignore"):
            return (
                max(mean, np.max(np.abs(m1 - m0) / np.sqrt(v1))),
                max(covariance, np.max(np.abs(v0 / v1 - 1))),
                abs(last.log_norm - moments.log_norm),
            )


class LatticeProjection(GaussHermiteProjection):
    """
    The moments of a factor of up to ``MAX_SIZE`` parameters from one lattice over them.
    ``params`` is the mode of the Laplace fit, and ``hessian`` the precision there.
    """

    def __init__(self, optimiser, factor_approx, mean_field, params, hessian):
        super().__init__(optimiser, factor_approx, mean_field, params)
        self.mode = self.shapes.flatten(self.start)
        variables = self.shapes
        order = hessian.param_shapes
        # The Hessian has an order of its own for the variables
        indices = order.unflatten(np.arange(order.splits[-1]))
        index = variables.flatten({v: indices[v] for v in self.inner}).astype(int)
        self.precision = hessian.operator.to_dense()[np.ix_(index, index)]

    def _to_physical(self, nodes: np.ndarray) -> np.ndarray:
        nodes = nodes.copy()
        for v, (_, s) in zip(self.inner, self._slices()):
            to_physical = getattr(self.mean_field[v], "to_physical", None)
            if to_physical is not None:
                nodes[:, s] = to_physical(nodes[:, s])
        return nodes

    def _seeds(self, indices) -> np.ndarray:
        """
        Points over the cavity of the parameters at ``indices``, with the others at the
        mode.
        """
        mean, std = (scale[indices] for scale in self._cavity_scale())
        if not np.all(np.isfinite(std)):
            return np.empty((0, len(indices)))
        return mean + std * _normal_points(N_SEEDS * len(indices), len(indices))

    def _converged_moments(self) -> _Moments:
        try:
            chol = np.linalg.cholesky(np.linalg.inv(self.precision))
        except np.linalg.LinAlgError:
            raise _Unreliable("the mode has no curvature")
        seeds = self._seeds(np.arange(len(self.mode)))
        lattice = Lattice(self._log_tilted, self.mode, chol, seeds)
        return lattice.moments(self._to_physical)


class SeparateProjection(LatticeProjection):
    """
    The moments of parameters that are independent under the tilted density, each from a
    lattice along its own axis through the mode.
    """

    def _check_separate(self, std) -> float:
        """
        Raise unless the parameters are independent. Returns the log density at the mode.
        """
        d = len(std)
        scale = np.sqrt(np.diag(self.precision))
        correlation = self.precision / np.outer(scale, scale) - np.eye(d)
        largest = np.max(np.abs(correlation))
        if not np.isfinite(largest):
            raise _Unreliable("the mode has no curvature")
        if largest > MAX_CORRELATION:
            raise _Unreliable(f"its parameters are correlated ({largest:.2g})")

        signs = np.random.default_rng(0).choice([-1.0, 1.0], size=(SEPARATE_POINTS, d))
        (peak,) = self._log_tilted(self.mode[None])
        for distance in SEPARATE_DISTANCES:
            alone = {
                sign: self._log_tilted(self.mode + sign * distance * np.diag(std)) - peak
                for sign in (-1.0, 1.0)
            }
            together = self._log_tilted(self.mode + distance * signs * std) - peak
            expected = np.where(signs > 0, alone[1.0], alone[-1.0]).sum(axis=1)
            self._check_same(together, expected)

        if d <= MAX_SIZE:
            seeds = self._seeds(np.arange(d))
            alone = np.where(np.eye(d, dtype=bool), seeds[:, None, :], self.mode)
            changes = self._log_tilted(alone.reshape(-1, d)) - peak
            self._check_same(
                self._log_tilted(seeds) - peak, changes.reshape(-1, d).sum(axis=1)
            )
        return peak

    @staticmethod
    def _check_same(change, expected):
        """
        Raise if two changes from the peak differ, other than where both are negligible.
        """
        matters = np.maximum(change, expected) > -DROP
        if not np.all(np.abs(change - expected)[matters] < SEPARATE_TOL):
            raise _Unreliable("its parameters are not independent")

    def __call__(self) -> MeanField:
        std = 1 / np.sqrt(np.diag(self.precision))
        log_norm = peak = self._check_separate(std)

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

                def log_density(points):
                    nodes = np.repeat(self.mode[None], len(points), axis=0)
                    nodes[:, i] = points[:, 0]
                    return self._log_tilted(nodes)

                moments = Lattice(
                    log_density,
                    self.mode[[i]],
                    np.array([[std[i]]]),
                    self._seeds(np.array([i])),
                ).moments(to_physical)
                weights = np.exp(moments.log_weights - moments.log_norm)
                x = to_physical(moments.nodes[:, 0])
                means.append(weights @ x)
                variances.append(weights @ (x - means[-1]) ** 2)
                log_norm += moments.log_norm - peak
                self.n_nodes += len(weights)
            shape = self.shapes[v]
            family = getattr(message, "family", None) or type(message)
            dists[v] = family.from_mode(
                np.reshape(means, shape)[()],
                np.reshape(variances, shape)[()],
                id_=message.id,
            )
        projection = MeanField(dists, log_norm=log_norm)
        if not projection.is_valid:
            raise _Unreliable("the projected messages are not valid")
        return projection


def integrate_projection(
    optimiser,
    factor_approx,
    mean_field: MeanField,
    laplace: MeanField,
    mode,
    hessian,
    status: Status,
) -> Tuple[MeanField, Status]:
    """
    The projection with the mean and variance of the tilted distribution, in place of
    ``laplace``, made at ``mode`` with the precision ``hessian``.

    ``laplace`` is returned if the factor has too many coupled parameters, or if the sum
    does not converge. The messages of the status say so, and a warning is logged the
    first time for each factor.
    """
    factor = factor_approx.factor
    label = f"Quadrature for {factor.name}"
    size = sum(np.size(mode[v]) for v in factor_approx.free_variables)

    projection, integral, f_count = None, None, 0
    reason = fallback_reason(factor_approx, mean_field, math.inf)
    if reason is None:
        for cls in [SeparateProjection] * (size > 1) + [LatticeProjection]:
            if cls is LatticeProjection and size > MAX_SIZE:
                reason = f"{reason}, and there are more than {MAX_SIZE}"
                break
            try:
                integral = cls(optimiser, factor_approx, mean_field, mode, hessian)
                projection = integral()
                break
            except _Unreliable as e:
                reason = str(e)
            except Exception as e:
                # The factor may not be defined at the nodes, which the Laplace
                # projection does not need
                reason = f"{type(e).__name__}: {e}"
            f_count += integral.f_count if integral else 0

    if projection is not None:
        f_count += integral.f_count
        message = f"{label}: n_nodes={integral.n_nodes}, f_count={f_count}"
    else:
        projection = laplace
        message = f"{label}: {reason}; Laplace projection kept"
        optimiser.warn_once(
            "approximate projection",
            factor,
            f"Laplace: the updates of factor {factor.name} have the mode and curvature "
            f"of its tilted distribution in log or logit space, not its mean and "
            f"variance, which could not be integrated: {reason}. Its posterior can be off "
            f"by a sizeable part of its width.",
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
