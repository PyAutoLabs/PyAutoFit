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
- It starts from the mode, and from any of a set of points over the cavity (seeds) where
  the density is not negligible, so that it finds other peaks too. It grows from each to
  where the density is negligible.
- The steps are halved until the moments no longer change, and the lattice shows the
  density at every seed.

`SeparateProjection` does so for any number of parameters that are independent under the
tilted density, such as the elements of an array, with a lattice for each.
`LatticeProjection` does so for up to ``MAX_SIZE`` others, with one over them all. If that
takes too many points, `ScaleLattice` has another lattice for the other parameters at each
value of one Gamma or Beta variable. The others are then resolved where that variable is a
scale and their widths go to zero with it (a funnel). For any other factor the projection
has the mode and curvature (`UnconstrainedMessage.matched`), and a warning is logged.
"""
import itertools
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
from autofit.graphical.laplace.unconstrained import UnconstrainedMessage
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
#: The same for the lattices within a `ScaleLattice`.
INNER_DROP = 11.0
MAX_POINTS = 20000
#: The most points before a `ScaleLattice` is tried.
FIRST_POINTS = 5000

#: Two lattices agree when their moments differ by less than this: std (mean), fraction
#: (covariance) and nats (log Z).
TOL = (0.01, 0.02, 0.01)
#: The same for the finest lattice within MAX_POINTS, if none agree that well.
LAST_TOL = (0.05, 0.1, 0.05)

#: Points over the cavity at which to look for other peaks, per parameter, and the same
#: for the other variables at each point of a `ScaleLattice`.
N_SEEDS = 32
N_INNER_SEEDS = 8
#: The most peaks of one lattice that are looked for at the next value of the scale.
MAX_PEAKS = 8
#: Two peaks are the same if they are closer than this, and one is looked for with this
#: width at first. Both are relative to the width of the density.
PEAK_DISTANCE = 1.0
PEAK_WIDTH = 0.05
#: A lattice shows the density at a seed if that at a corner of the cell around it is at
#: most this much lower (nats).
SEED_TOL = 1.0

#: Parameters are independent when their correlations given the others are below the
#: first, and the density away from the mode is the product of the changes along each axis
#: to within the second (nats), at this many points at each of these distances (std), and
#: at points over the cavity: N_SEEDS, times their number up to MAX_SIZE of them. A change
#: of more than DROP nats, and one more for each parameter, is negligible.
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
    seed_tol = SEED_TOL

    def __init__(
        self,
        log_density: Callable[[np.ndarray], np.ndarray],
        origin: np.ndarray,
        chol: np.ndarray,
        seeds: np.ndarray,
        seed_values: Optional[np.ndarray] = None,
        max_points: int = MAX_POINTS,
        drop: float = DROP,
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
            Points at which to look for other peaks, (n, d).
        seed_values
            The log of the density at each seed, if it is known.
        max_points
            The most points of the lattice.
        drop
            It ends where the density is below that of its peak by this many nats.
        """
        self.log_density = log_density
        self.origin = origin
        self.chol = chol
        self.max_points = max_points
        self.drop = drop
        self.step = FIRST_STEP
        self.values: Dict[Tuple[int, ...], float] = {}
        d = len(origin)
        self._neighbours = [
            tuple(sign * (i == j) for j in range(d)) for i in range(d) for sign in (-1, 1)
        ]
        self._corners = list(itertools.product((0, 1), repeat=d))

        self._whitened_seeds = np.linalg.solve(chol, (seeds - origin).T).T
        self._seed_values = (
            np.array([self._value_or_none(seed) for seed in seeds])
            if seed_values is None
            else seed_values
        )
        self._start = [tuple([0] * d)]
        self._evaluate(self._start)
        self._grow(self._start)

    def _value_or_none(self, point) -> float:
        """The factor may not be defined at a seed, far out in the cavity."""
        try:
            return float(self.log_density(point[None])[0])
        except Exception:
            return -math.inf

    def _nodes(self, keys) -> np.ndarray:
        return self.origin + (np.array(keys, dtype=float) * self.step) @ self.chol.T

    def _evaluate(self, keys: List[Tuple[int, ...]]):
        if len(self.values) + len(keys) > self.max_points:
            raise _Unreliable(f"a lattice takes more than {self.max_points} points")
        self.values.update(zip(keys, self.log_density(self._nodes(keys))))

    @property
    def _floor(self) -> float:
        """Where the density is negligible."""
        return max([*self.values.values(), *self._seed_values]) - self.drop

    def _cells(self) -> List[Tuple[float, List[Tuple[int, ...]]]]:
        """
        The value at each seed where the density is not negligible, and the corners of the
        cell around it.
        """
        floor = self._floor
        return [
            (
                value,
                [
                    tuple(int(k) + c for k, c in zip(np.floor(seed / self.step), corner))
                    for corner in self._corners
                ],
            )
            for value, seed in zip(self._seed_values, self._whitened_seeds)
            if value > floor
        ]

    def _shows_seeds(self) -> bool:
        return all(
            max(self.values[corner] for corner in corners) > value - self.seed_tol
            for value, corners in self._cells()
        )

    def _grow(self, starts):
        """
        Add the neighbours of ``starts`` and of the seeds, then theirs, up to where the
        density is negligible.
        """
        corners = {corner for _, corners in self._cells() for corner in corners}
        new = sorted(corners - self.values.keys())
        if new:
            self._evaluate(new)
        frontier = {*starts, *corners}
        while frontier:
            floor = self._floor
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
        """
        Halve the step. The lattice is unchanged if that takes more than ``max_points``.
        """
        step, values = self.step, self.values
        self.step = step / 2
        self.values = {tuple(2 * k for k in key): value for key, value in values.items()}
        try:
            self._grow(self.values)
        except _Unreliable:
            self.step, self.values = step, values
            raise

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
                if (
                    moments is not None
                    and np.all(np.less(difference, LAST_TOL))
                    and self._shows_seeds()
                ):
                    return moments
                raise _Unreliable(
                    f"the moments on a lattice of up to {self.max_points} points still "
                    f"change"
                )
            last, moments = moments, self._moments()
            if last is not None:
                difference = self._difference(last, moments, to_physical)
                if np.all(np.less(difference, TOL)) and self._shows_seeds():
                    return moments

    def peaks(self) -> np.ndarray:
        """
        The highest points of the lattice that are higher than all their neighbours.
        """
        floor = self._floor
        peaks = [
            key
            for key, value in self.values.items()
            if value > floor
            and all(
                value >= self.values.get(tuple(map(sum, zip(key, n))), -math.inf)
                for n in self._neighbours
            )
        ]
        if len(peaks) > MAX_PEAKS:
            raise _Unreliable(f"it has more than {MAX_PEAKS} peaks along the others")
        return self._nodes(peaks)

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


class ScaleLattice(Lattice):
    """
    A lattice over one parameter, with a lattice over the others at each of its points.

    The axes of the inner lattices follow the density: they are those of its curvature in
    the other parameters at that point. A peak of one inner lattice is looked for at the
    outer points next to it too, since a peak that is easy to find where the density is
    wide can be missed where it is narrow.
    """

    # The values at its seeds are those of a Gaussian, not of a lattice
    seed_tol = 3.0

    def __init__(self, log_density, origin, chol, seeds, index, scale_seeds, scale_std):
        """
        Parameters
        ----------
        log_density, origin, chol, seeds
            As those of a `Lattice` over all parameters.
        index
            The index of the outer parameter.
        scale_seeds
            Values of it at which to look for other peaks, where the others are taken to
            be Gaussian.
        scale_std
            Its std under the cavity. Its first step is not wider, as the curvature at the
            mode can be almost zero.
        """
        self.full_log_density = log_density
        self.index = index
        self.others = np.delete(np.arange(len(origin)), index)
        self.inner_seeds = seeds[:, self.others]
        # The outer value, and the mode and Cholesky factor of the others at it
        covariance = chol @ chol.T
        precision = np.linalg.inv(covariance)[np.ix_(self.others, self.others)]
        self._modes = [
            (
                origin[index],
                origin[self.others],
                np.linalg.cholesky(np.linalg.inv(precision)),
            )
        ]
        # At each outer value: the nodes and weights of the lattice, and its peaks
        self._inner: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
        self._peaks: Dict[float, np.ndarray] = {}
        # and the points it started from, as those next to it have peaks there
        self._starts: Dict[float, List[np.ndarray]] = {}
        # The searches from one outer value to the next that found nothing
        self._searched = set()
        self._n_inner = 0
        super().__init__(
            self._log_marginal,
            origin[[index]],
            np.array([[min(math.sqrt(covariance[index, index]), scale_std)]]),
            scale_seeds[:, None],
        )

    def _inner_density(self, outer: float):
        def log_density(points):
            self._n_inner += len(points)
            if self._n_inner > MAX_POINTS:
                raise _Unreliable(f"a lattice takes more than {MAX_POINTS} points")
            return self.full_log_density(
                np.insert(points, self.index, outer, axis=1)
            )

        return log_density

    def _inner_mode(self, log_density, mode, chol):
        """
        A few of Newton's steps from the mode and widths at the nearest outer point. They
        need not converge: the lattice grows to wherever the density is.
        """
        d, h = len(mode), 0.3
        eye = np.eye(d)
        pairs = [(i, j) for i in range(d) for j in range(i)]
        points = np.concatenate(
            [np.zeros((1, d)), h * eye, -h * eye]
            + [
                h * np.array([[a, b] @ eye[[i, j]]])
                for i, j in pairs
                for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))
            ]
        )
        for _ in range(12):
            value = log_density(mode + points @ chol.T)
            up, down = value[1 : d + 1], value[d + 1 : 2 * d + 1]
            gradient = (up - down) / (2 * h)
            hessian = np.diag((up + down - 2 * value[0]) / h**2)
            for k, (i, j) in enumerate(pairs):
                a, b, c, e = value[2 * d + 1 + 4 * k : 2 * d + 5 + 4 * k]
                hessian[i, j] = hessian[j, i] = (a - b - c + e) / (4 * h**2)
            if not np.all(np.isfinite(hessian)):
                break
            curvature, axes = np.linalg.eigh(-hessian)
            # At most 4 times wider or narrower at a time, and 3 of the new widths away
            width = 1 / np.sqrt(np.clip(curvature, 1 / 16, 16))
            shift = np.clip(axes.T @ gradient * width, -3, 3) * width
            mode = mode + chol @ (axes @ shift)
            # The Cholesky factor of the new covariance, without forming it: that can be
            # singular to rounding, where one direction is much narrower than another
            r = np.linalg.qr((chol @ (axes * width)).T, mode="r")
            chol = r.T * np.where(np.diag(r) < 0, -1.0, 1.0)
            if np.all(np.abs(shift) < 0.5) and np.all(np.abs(np.log(width)) < 0.3):
                break
        return mode, chol

    def _nearest_mode(self, outer: float):
        _, mode, chol = min(self._modes, key=lambda m: abs(m[0] - outer))
        return self._inner_mode(self._inner_density(outer), mode, chol)

    def _value_or_none(self, point) -> float:
        try:
            mode, chol = self._nearest_mode(point[0])
            (peak,) = self._inner_density(point[0])(mode[None])
        except Exception:
            return -math.inf
        return float(
            peak
            + np.sum(np.log(np.diag(chol)))
            + 0.5 * len(mode) * math.log(2 * math.pi)
        )

    def _log_marginal(self, points: np.ndarray) -> np.ndarray:
        return np.array([self._sum_others(outer) for (outer,) in points])

    def _sum_others(self, outer: float) -> float:
        """
        The log of the density at ``outer`` summed over the other parameters.
        """
        log_density = self._inner_density(outer)
        starts = self._starts.setdefault(outer, [])
        mode, chol = self._nearest_mode(outer)
        # In whitened coordinates, as the covariance can be singular to rounding
        lattice = Lattice(
            lambda z: log_density(mode + z @ chol.T),
            np.zeros(len(mode)),
            np.eye(len(mode)),
            np.linalg.solve(chol, (np.array([*self.inner_seeds, *starts]) - mode).T).T,
            max_points=MAX_POINTS,
            drop=INNER_DROP,
        )
        moments = lattice.moments(lambda nodes: nodes)
        log_volume = np.sum(np.log(np.diag(chol)))
        self._modes.append((outer, mode, chol))
        self._inner[outer] = (
            mode + moments.nodes @ chol.T,
            moments.log_weights + log_volume,
        )
        self._peaks[outer] = mode + lattice.peaks() @ chol.T
        return moments.log_norm + log_volume

    def _missed_peaks(self, outer: float, beside: float) -> list:
        """
        The peaks at the outer value ``beside`` that the lattice at ``outer`` has not found.
        """
        search = (
            outer,
            beside,
            self._peaks[outer].tobytes(),
            self._peaks[beside].tobytes(),
            len(self._starts[outer]),
        )
        if search in self._searched:
            return []
        _, _, chol = min(self._modes, key=lambda m: abs(m[0] - outer))
        log_density = self._inner_density(outer)
        known, missed = [*self._peaks[outer], *self._starts[outer]], []

        def is_known(peak):
            return any(
                np.max(np.abs(np.linalg.solve(chol, peak - other))) < PEAK_DISTANCE
                for other in known
            )

        for peak in self._peaks[beside]:
            if is_known(peak):
                continue
            # From a narrow width, so as not to step over a narrow peak
            peak, _ = self._inner_mode(log_density, peak, PEAK_WIDTH * chol)
            if is_known(peak):
                continue
            (value, *others) = log_density(np.array([peak, *self._peaks[outer]]))
            if value > max(others) - INNER_DROP:
                known.append(peak)
                missed.append(peak)
        if not missed:
            self._searched.add(search)
        return missed

    def _grow(self, starts):
        """
        Then look for the peaks of each point at the next one, upwards and downwards, until
        none is missed.
        """
        super()._grow(starts)
        while True:
            found = False
            keys = sorted(self.values)
            for order in (keys, keys[::-1]):
                outers = self._nodes(order)[:, 0]
                for key, outer, beside in zip(order[1:], outers[1:], outers):
                    missed = self._missed_peaks(outer, beside)
                    if missed:
                        found = True
                        self._starts[outer].extend(missed)
                        self.values[key] = self._sum_others(outer)
            if not found:
                return
            super()._grow(self.values)

    def _moments(self) -> _Moments:
        log_step = math.log(self.chol[0, 0] * self.step)
        nodes, log_weights = [], []
        for (outer,) in self._nodes(list(self.values)):
            inner_nodes, inner_log_weights = self._inner[outer]
            nodes.append(np.insert(inner_nodes, self.index, outer, axis=1))
            log_weights.append(inner_log_weights + log_step)
        return _Moments(np.concatenate(nodes), np.concatenate(log_weights))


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
        scales = [
            s.start
            for v, (_, s) in zip(self.inner, self._slices())
            for _ in range(s.stop - s.start)
            if isinstance(self.mean_field[v], UnconstrainedMessage)
        ]
        lattice = None
        try:
            lattice = Lattice(
                self._log_tilted, self.mode, chol, seeds, max_points=FIRST_POINTS
            )
            return lattice.moments(self._to_physical)
        except (_Unreliable, np.linalg.LinAlgError):
            if len(self.mode) == 1:
                raise

        reason = None
        for index in scales:
            scale_seeds = self._seeds(np.array([index]))[:, 0]
            try:
                return ScaleLattice(
                    self._log_tilted,
                    self.mode,
                    chol,
                    seeds[: N_INNER_SEEDS * (len(self.mode) - 1)],
                    index,
                    scale_seeds,
                    self._cavity_scale()[1][index],
                ).moments(self._to_physical)
            except (_Unreliable, np.linalg.LinAlgError) as e:
                reason = e

        if lattice is None:
            raise reason
        lattice.max_points = MAX_POINTS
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
        (peak,) = self._log_tilted(self.mode[None])
        scale = np.sqrt(np.diag(self.precision))
        correlation = self.precision / np.outer(scale, scale) - np.eye(d)
        largest = np.max(np.abs(correlation))
        if not np.isfinite(largest):
            raise _Unreliable("the mode has no curvature")
        if largest > MAX_CORRELATION:
            raise _Unreliable(f"its parameters are correlated ({largest:.2g})")

        signs = np.random.default_rng(0).choice([-1.0, 1.0], size=(SEPARATE_POINTS, d))
        # All in one direction, which shows a dependence on their sum best
        signs = np.concatenate([np.ones((1, d)), -np.ones((1, d)), signs])
        for distance in SEPARATE_DISTANCES:
            alone = {
                sign: self._log_tilted(self.mode + sign * distance * np.diag(std)) - peak
                for sign in (-1.0, 1.0)
            }
            together = self._log_tilted(self.mode + distance * signs * std) - peak
            expected = np.where(signs > 0, alone[1.0], alone[-1.0]).sum(axis=1)
            self._check_same(together, expected, d)

        self._check_same(
            self._log_tilted(self.seeds) - peak,
            (self.seed_values - peak).sum(axis=1),
            d,
        )
        return peak

    @staticmethod
    def _check_same(change, expected, d):
        """
        Raise if two changes from the peak differ, other than where both are negligible.
        ``d`` parameters that are all a std from the mode lower the log density by some
        d / 2, and that is where most of the distribution is.
        """
        matters = np.maximum(change, expected) > -DROP - d
        if not np.all(np.abs(change - expected)[matters] < SEPARATE_TOL):
            raise _Unreliable("its parameters are not independent")

    def __init__(self, optimiser, factor_approx, mean_field, params, hessian):
        super().__init__(optimiser, factor_approx, mean_field, params, hessian)
        d = len(self.mode)
        if d > optimiser.hessian_max_size:
            self.precision = np.diag(self._curvatures())

        # Points over the cavity, and the density with one parameter at a time at them
        mean, std = self._cavity_scale()
        if d <= MAX_SIZE:
            points = _normal_points(N_SEEDS * d, d)
        else:
            rng = np.random.default_rng(0)
            points = _normal_points(N_SEEDS, 1)[:, 0]
            points = np.stack([rng.permutation(points) for _ in range(d)], axis=1)
        self.seeds = mean + std * points
        if not np.all(np.isfinite(self.seeds)):
            self.seeds = np.empty((0, d))
        alone = np.where(np.eye(d, dtype=bool), self.seeds[:, None, :], self.mode)
        self.seed_values = self._log_tilted(alone.reshape(-1, d)).reshape(-1, d)

    def _curvatures(self) -> np.ndarray:
        """
        The curvature of the density along each axis at the mode, from differences at a
        thousandth of the width of the cavity.
        """
        h = 1e-3 * np.diag(self._cavity_scale()[1])
        (peak,) = self._log_tilted(self.mode[None])
        up, down = (self._log_tilted(self.mode + step) for step in (h, -h))
        curvature = (2 * peak - up - down) / np.diag(h) ** 2
        if not np.all(curvature > 0):
            raise _Unreliable("the mode has no curvature")
        return curvature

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
                    self.seeds[:, [i]],
                    self.seed_values[:, i],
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
