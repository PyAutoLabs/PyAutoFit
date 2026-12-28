from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from autofit.graphical.factor_graphs.factor import Factor
from autofit.mapper.variable import Variable
from autofit.messages.normal import NormalMessage

from .utils import LOG_2PI, fixed_array, flat_natural_parameters, normal_messages


class _LinearGaussian:
    """
    The function wrapped by a `LinearGaussianFactor`, called with the value of each `x`
    and then, if it is a variable, of `y`.
    """

    __name__ = "linear_gaussian"

    def __init__(
        self,
        matrices: List[Optional[np.ndarray]],
        b: np.ndarray,
        y: Optional[np.ndarray],
        sigma: np.ndarray,
        normalised: bool,
    ):
        self.matrices = matrices
        self.b = b
        self.y = y
        self.sigma = sigma
        self.normalised = normalised

    def _split(self, args) -> tuple:
        """
        The `x` arguments and `y`.
        """
        n = len(self.matrices)
        return args[:n], self.y if self.y is not None else args[n]

    def _check_shape(self, matrix, x_shape, y_shape):
        if matrix is None:
            if x_shape != y_shape:
                raise ValueError(
                    f"without a matrix x must have the shape of y, "
                    f"got {x_shape} and {y_shape}"
                )
        elif matrix.shape != y_shape + x_shape:
            raise ValueError(
                f"the matrix has shape {matrix.shape}, but y {y_shape} and x {x_shape} "
                f"need {y_shape + x_shape}"
            )

    def _log_norm(self, y_shape) -> float:
        """
        The constant of the log density, summed over the elements of `y`.
        """
        if not self.normalised:
            return 0.0
        sigma = np.broadcast_to(self.sigma, y_shape)
        return -np.sum(np.log(sigma)) - 0.5 * sigma.size * LOG_2PI

    def _residual(self, args) -> np.ndarray:
        """
        `(A x + b - y) / sigma`
        """
        xs, y = self._split(args)
        y_shape = np.shape(y)
        residual = self.b - y
        for matrix, x in zip(self.matrices, xs):
            self._check_shape(matrix, np.shape(x), y_shape)
            residual = residual + (
                x if matrix is None else np.tensordot(matrix, x, axes=np.ndim(x))
            )
        return residual / self.sigma

    def __call__(self, *args) -> float:
        residual = self._residual(args)
        return self._log_norm(np.shape(residual)) - 0.5 * np.sum(residual ** 2)

    def factor_jacobian(self, *args) -> Tuple[float, Tuple[np.ndarray, ...]]:
        """
        The log density and its gradient with respect to each argument.
        """
        residual = self._residual(args)
        value = self._log_norm(np.shape(residual)) - 0.5 * np.sum(residual ** 2)
        grad_y = residual / self.sigma
        gradients = tuple(
            -grad_y
            if matrix is None
            else -np.tensordot(grad_y, matrix, axes=np.ndim(grad_y))
            for matrix in self.matrices
        )
        if self.y is None:
            gradients += (grad_y,)
        return value, gradients

    @staticmethod
    def has_exact_projection(*messages) -> bool:
        return all(isinstance(message, NormalMessage) for message in messages)

    def calc_exact_projection(self, *cavity) -> Tuple[NormalMessage, ...]:
        """
        The exact mean and variance of each variable under the factor times its cavity.

        The tilted distribution is a Gaussian whose covariance is full. `y` is
        integrated out first, which leaves the precision matrix of all the `x`,

            P = diag(1 / v_x) + A^T diag(1 / (sigma^2 + v_y)) A

        with `v_y = 0` for data. The mean and variance of `y` are then taken over that
        full covariance; only the marginals returned are cut to a diagonal.

        The log of the integral of the tilted distribution is the `log_norm` of the
        first message.
        """
        from scipy.linalg import cho_factor, solve_triangular

        xs, y = self._split(cavity)
        y_shape = np.shape(y)
        size = int(np.prod(y_shape, dtype=int))

        design = []
        for matrix, x in zip(self.matrices, xs):
            self._check_shape(matrix, x.shape, y_shape)
            design.append(
                np.eye(size) if matrix is None else matrix.reshape(size, x.size)
            )
        A = np.concatenate(design, axis=1)
        b = np.broadcast_to(self.b, y_shape).ravel()
        s2 = np.broadcast_to(self.sigma, y_shape).ravel() ** 2

        eta_x, precision_x = np.concatenate([flat_natural_parameters(x) for x in xs], axis=1)
        # A variable no other factor constrains has a flat cavity, of density 1.
        flat = precision_x == 0.0
        mean_x = np.where(flat, 0.0, eta_x / np.where(flat, 1.0, precision_x))

        if self.y is None:
            eta_y, precision_y = flat_natural_parameters(y)
            if (precision_y == 0.0).any():
                raise ValueError(
                    "y is constrained by no other factor, so this one says nothing "
                    "about x: leave it out of the graph"
                )
            mean_y, variance_y = eta_y / precision_y, 1.0 / precision_y
        else:
            mean_y, variance_y = np.ravel(y), 0.0

        weight = 1.0 / (s2 + variance_y)
        residual = mean_y - A @ mean_x - b

        # Scaled to a unit diagonal, so a mix of large and small x is well conditioned.
        P = np.diag(precision_x) + (A * weight[:, None]).T @ A
        diagonal = np.diagonal(P)
        if not (diagonal > 0.0).all():
            raise ValueError("x is not determined by the factor and the other factors")
        scale = diagonal ** -0.5
        L, _ = cho_factor(P * scale * scale[:, None], lower=True)
        L = np.tril(L)

        # The covariance of x is `root.T @ root`.
        root = solve_triangular(L, np.diag(scale), lower=True)
        shift = root.T @ (root @ (A.T @ (weight * residual)))
        posterior_mean = mean_x + shift

        # Both quadratic terms are positive, so nothing cancels.
        log_norm = 0.5 * (
            np.sum(np.log(weight) - LOG_2PI)
            + np.sum(np.log(precision_x[~flat]))
            + np.sum(flat) * LOG_2PI
            + 2 * np.sum(np.log(scale) - np.log(np.diagonal(L)))
            - np.sum(weight * (residual - A @ shift) ** 2)
            - np.sum(precision_x * shift ** 2)
        )
        if not self.normalised:
            log_norm += 0.5 * np.sum(np.log(s2) + LOG_2PI)

        means, variances = [posterior_mean], [np.sum(root ** 2, axis=0)]
        if self.y is None:
            gain = variance_y / (s2 + variance_y)
            means.append(gain * (A @ posterior_mean + b) + (1 - gain) * mean_y)
            variances.append(gain * s2 + gain ** 2 * np.sum((root @ A.T) ** 2, axis=0))

        return normal_messages(
            np.concatenate(means), np.concatenate(variances), cavity, log_norm
        )


class LinearGaussianFactor(Factor):
    def __init__(
        self,
        x: Union[Variable, Sequence[Variable]],
        y: Union[Variable, np.ndarray, float],
        sigma: Union[np.ndarray, float],
        A=None,
        b: Union[np.ndarray, float] = 0.0,
        normalised: bool = True,
        name: str = "",
    ):
        """
        A normal distribution of `y` about a linear function of one or more variables,

            log f = -1/2 ||(A x + b - y) / sigma||^2 - sum(log(sigma sqrt(2 pi)))

        where the last sum is over the elements of `y`. For example, a value theta_i
        scattered about the regression `x_i . w` on known covariates `x_i` is
        `LinearGaussianFactor(w, y=theta_i, sigma=sigma, A=x_i)`.

        When every cavity message is a `NormalMessage` its EP update is exact
        (`ExactFactorFit`, which `EPOptimiser.from_meanfield` selects). The moments and
        the evidence are those of the joint Gaussian of all its variables, whose
        covariance is full. EP keeps the marginal variances only, so a graph where
        several factors share two or more of the same variables has exact means but
        approximate variances. Correlated variables belong in one factor. To hold
        several variables `theta_i ~ N(x_i . w, sigma)` in one factor, make each of them
        another `x`, with `y = 0` and minus the identity's columns as matrices.

        With cavities of any other family the factor is a function with an analytic
        gradient, for an optimiser such as `LaplaceOptimiser`.

        The exact update solves for all the elements of `x` at once, at a cost of
        the cube of their number. The factor has no plates, so it cannot be split by a
        `StochasticEPOptimiser`.

        Parameters
        ----------
        x
            A variable, or several, whose terms `A x` are added.
        y
            Data, or a variable.
        sigma
            The standard deviation of `y`, as fixed values that broadcast to its shape.
            A variable is refused: with an unknown width the update is not a Gaussian.
        A
            The matrix, of shape `y.shape + x.shape`: `(n, p)` for `n` values of `y` and
            a vector of length `p`, and `(p,)` when `y` is a number. `None` is the
            identity. For several variables, a list with a matrix or `None` for each.
        b
            A fixed offset that broadcasts to the shape of `y`. An unknown offset is
                another `x`.
        normalised
            If `False` the last sum above is left out, of the density and of the
            evidence alike. It makes no difference to a posterior, but evidences of
            models with different `sigma` can be compared only when it is included.
        name
            The name of the factor.
        """
        if isinstance(x, Variable):
            xs, A = [x], [A]
        else:
            xs = list(x)
            A = [None] * len(xs) if A is None else list(A)
            if not xs or len(A) != len(xs):
                raise ValueError(
                    f"A must hold one matrix for each x, got {len(A)} for {len(xs)}"
                )

        y_is_variable = isinstance(y, Variable)
        variables = [*xs, y] if y_is_variable else xs
        if len(set(variables)) != len(variables):
            raise ValueError("a variable can appear only once in x and y")

        sigma = fixed_array(
            "sigma",
            sigma,
            "an unknown scatter has no exact Gaussian update, use a HierarchicalFactor",
        )
        if not (sigma > 0.0).all():
            raise ValueError("sigma must be positive")

        function = _LinearGaussian(
            matrices=[
                None
                if matrix is None
                else fixed_array("A", matrix, "the factor must be linear")
                for matrix in A
            ],
            b=fixed_array("b", b, "pass an unknown offset as another x"),
            y=None if y_is_variable else fixed_array("y", y, "pass it alone"),
            sigma=sigma,
            normalised=normalised,
        )
        super().__init__(
            function,
            *variables,
            name=name,
            arg_names=[f"x{i}" for i in range(len(xs))] + ["y"] * y_is_variable,
            factor_jacobian=function.factor_jacobian,
        )
