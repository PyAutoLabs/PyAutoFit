"""
The penalty that keeps ``BFGS`` and ``LBFGS`` inside the balls which the classes of a model
declare (``__model_ball_constraints__``, see :mod:`autofit.mapper.prior_model.constraint`).
"""

from typing import Callable, List, Optional, Tuple

import numpy as np


class BallPenalty:
    """
    The objective inside every ball is unchanged. For a point outside a ball it is the
    objective at the nearest point of the ball plus

        ``strength * (magnitude / radius - 1) ** 2``

    - The likelihood is only called for a point which is valid, so it cannot raise, and it
      does not change along the radius beyond the limit. The penalty alone therefore decides
      there, and it brings the search back however steep the likelihood is.
    - The penalty and its gradient are zero at the limit, so a best fit inside it does not
      move, and both are finite everywhere.

    The slope of the objective changes at the limit, and a trial step beyond it can end the
    search there although the best fit is inside. ``minimize`` therefore starts again, just
    inside the ball, until this gains nothing (at most ``max_restarts`` times in a fit). It does
    so only if a point beyond the limit was evaluated, so any other fit is exactly as it is
    without a penalty.

    ``strength`` was chosen from fits of toy figures of merit with both methods, exact and
    finite difference gradients and values of 0 to 1e6:

    - Of 1152 fits with the minimum at a magnitude of 0.3 to 0.97, 13 miss it by more than
      0.05 sigma with a strength of 1e4 and no restart, and none with restarts.
    - Of 208 fits with the minimum at the limit, with restarts, 12, 0 and 0 stop beyond a
      magnitude of 1 with a strength of 1e2, 1e4 and 1e5, and 2, 2 and 8 stop more than 1
      above the minimum. Without a penalty 9 in 10 such fits stop beyond a magnitude of 1.

    The result is also moved to the nearest point in the ball (``project``), where the
    objective is never higher, so it is valid even if the search is stopped early.

    Parameters
    ----------
    pairs
        ``(index_0, index_1, radius)`` for every ball, as
        ``AbstractPriorModel.ball_constraint_index_pairs`` returns them.
    search_internal
        The archived result of a search which is resumed.
    """

    strength = 1.0e4

    max_restarts = 20

    # The gain in the figure of merit (-2 x the log posterior) below which ``minimize`` stops.
    restart_tolerance = 1.0e-3

    # How far inside the ball it starts again, as a fraction of the radius.
    restart_depth = 0.01

    def __init__(self, pairs, search_internal=None):
        self.pairs = tuple(pairs)

        # The result of the best point so far.
        self._best = None
        # The figure of merit from which the next restart has to gain, and the restarts so far.
        self._reference = np.inf
        self._restarts = 0
        # Whether a point beyond the limit was evaluated since the last restart.
        self._was_beyond = False

        # An archive with no state is older than the penalty, so its point can be invalid.
        if search_internal is not None and "penalty_state" in search_internal:
            self._best = search_internal
            self._reference, self._restarts, self._was_beyond = (
                search_internal.penalty_state
            )

    def minimize(
        self,
        fun: Callable,
        x0,
        options: dict,
        jac: bool = False,
        update: Optional[Callable] = None,
        update_at: Optional[int] = None,
        **kwargs,
    ):
        """
        ``scipy.optimize.minimize`` with the penalty, for the whole of a fit.

        The fit is not run in chunks: scipy forgets its Hessian at the start of a chunk, and
        with small chunks it then does not converge along the limit. ``update`` is called
        between two iterations instead, which does not change the result.

        Parameters
        ----------
        fun
            Returns the figure of merit, and its gradient too if ``jac`` is ``True``.
        x0
            The starting point.
        options
            The options of the method, where ``maxiter`` is the limit for all starts together.
        update
            Called with the result so far after ``update_at`` iterations. It returns the
            number of iterations until its next call.
        update_at
            The number of iterations before the first call of ``update``.

        Returns
        -------
        The ``OptimizeResult`` of the best point. Its ``x`` is inside every ball, its ``fun``
        has no penalty and its ``nit`` is the total of all starts.
        """
        from scipy import optimize

        objective = self.objective_and_gradient(fun) if jac else self.objective(fun)

        maxiter = options["maxiter"]
        total_iterations = 0
        iterations = 0

        def callback(vector):
            nonlocal iterations, update_at
            iterations += 1
            if iterations == update_at and iterations < maxiter:
                update_at += update(
                    self._result_so_far(fun, vector, nit=iterations, jac=jac)
                )

        while True:
            result = optimize.minimize(
                fun=objective,
                x0=x0,
                jac=jac or None,
                options={**options, "maxiter": maxiter - total_iterations},
                callback=callback if update is not None else None,
                **kwargs,
            )
            total_iterations += result.nit

            result.fun -= self.value_and_grad(result.x)[0]
            result.x = self.project(result.x)

            if self._best is None or result.fun < self._best.fun:
                self._best = result

            gain = self._reference - self._best.fun
            self._reference = self._best.fun

            if (
                not self._was_beyond
                or not gain > self.restart_tolerance
                or self._restarts >= self.max_restarts
                or total_iterations >= maxiter
            ):
                break

            self._restarts += 1
            self._was_beyond = False
            x0 = self._inside(self._best.x)

        return self._with_state(
            self._best, nit=total_iterations, x_next=self._best.x
        )

    def _result_so_far(self, fun: Callable, vector, nit: int, jac: bool):
        """
        The best point while the search is at ``vector``, where a resumed search continues.
        """
        from scipy import optimize

        x_next = self.project(vector)
        value = fun(x_next)

        result = optimize.OptimizeResult(x=x_next, fun=value[0] if jac else value)
        if self._best is not None and not result.fun < self._best.fun:
            result = optimize.OptimizeResult(self._best)

        return self._with_state(result, nit=nit, x_next=x_next)

    def _with_state(self, result, nit: int, x_next):
        """
        ``result`` with what ``__init__`` and the search need to resume from it.
        """
        result.nit = nit
        result.x_next = x_next
        result.penalty_state = (self._reference, self._restarts, self._was_beyond)
        return result

    def _inside(self, vector) -> np.ndarray:
        """
        ``vector``, moved off the limit of every ball that it is at.
        """
        vector = np.array(vector, dtype=float)
        for index_0, index_1, radius in self.pairs:
            indices = [index_0, index_1]
            if np.hypot(*vector[indices]) > radius * (1.0 - 1.0e-3):
                vector[indices] *= 1.0 - self.restart_depth
        return vector

    def project(self, vector) -> np.ndarray:
        """
        The nearest point to ``vector`` which is in every ball, or its values if it is.
        """
        return self._project(vector)[0]

    def _project(self, vector) -> Tuple[np.ndarray, List[tuple]]:
        """
        The projected vector, and for each ball that moved it the two indices, the factor
        and the direction, from which ``_gradient_from`` has its derivative.
        """
        projected = np.array(vector, dtype=float)
        moves = []
        for index_0, index_1, radius in self.pairs:
            indices = [index_0, index_1]
            magnitude = np.hypot(*projected[indices])
            if magnitude > radius:
                direction = projected[indices] / magnitude
                projected[indices] = radius * direction
                moves.append((indices, radius / magnitude, direction))
                self._was_beyond = True
        return projected, moves

    def value_and_grad(self, vector) -> Tuple[float, np.ndarray]:
        """
        The penalty at ``vector`` and its gradient.
        """
        vector = np.asarray(vector, dtype=float)
        value, gradient = 0.0, np.zeros_like(vector)
        for index_0, index_1, radius in self.pairs:
            indices = [index_0, index_1]
            magnitude = np.hypot(*vector[indices])
            if magnitude > radius:
                excess = magnitude / radius - 1.0
                value += self.strength * excess**2
                gradient[indices] += (
                    2.0 * self.strength * excess / radius * vector[indices] / magnitude
                )
        return value, gradient

    def objective(self, function: Callable) -> Callable:
        """
        ``function``, which returns the figure of merit to minimize, with the penalty.
        """

        def penalized(vector):
            return function(self.project(vector)) + self.value_and_grad(vector)[0]

        return penalized

    def objective_and_gradient(self, function: Callable) -> Callable:
        """
        ``function``, which returns the figure of merit to minimize and its gradient, with
        the penalty.
        """

        def penalized(vector):
            projected, moves = self._project(vector)
            value, gradient = function(projected)
            penalty, penalty_gradient = self.value_and_grad(vector)
            return value + penalty, self._gradient_from(gradient, moves) + penalty_gradient

        return penalized

    @staticmethod
    def _gradient_from(gradient, moves) -> np.ndarray:
        """
        The gradient with respect to the vector, from that at the projected vector: the
        part along the radius of a ball is zero beyond it.
        """
        gradient = np.array(gradient, dtype=float)
        for indices, factor, direction in reversed(moves):
            pair = gradient[indices]
            gradient[indices] = factor * (pair - direction * (direction @ pair))
        return gradient
