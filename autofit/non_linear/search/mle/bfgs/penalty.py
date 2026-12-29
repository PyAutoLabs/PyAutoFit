"""
The penalty that keeps ``BFGS`` and ``LBFGS`` inside the balls which the classes of a model
declare (``__model_ball_constraints__``, see :mod:`autofit.mapper.prior_model.constraint`).
"""

from typing import Callable, List, Tuple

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

    ``strength`` was chosen from 144 fits of a toy figure of merit whose minimum is at the
    limit (slopes of 2 to 2e4, both methods, exact and finite difference gradients):

    - Without a penalty 132 of them stop beyond a magnitude of 1. With a strength of 1, 1e2,
      1e3, 1e4 and 1e6 it is 31, 6, 4, 1 and 0.
    - Without a penalty 3 of them stop more than 1 above the minimum, because the slope
      changes at the limit. With a penalty it is 6, 6, 7, 13 and 22: a strong one is too stiff.

    The few fits which stop just beyond the limit return the nearest point in the ball
    (``project``), where the objective is never higher.

    Parameters
    ----------
    pairs
        ``(index_0, index_1, radius)`` for every ball, as
        ``AbstractPriorModel.ball_constraint_index_pairs`` returns them.
    """

    strength = 1.0e2

    def __init__(self, pairs):
        self.pairs = tuple(pairs)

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
