from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from autofit.graphical.factor_graphs.factor import Factor
from autofit.mapper.variable import Variable
from autofit.messages.normal import NormalMessage

from .utils import (
    LOG_2PI,
    broadcast_setting,
    check_variables,
    fixed_array,
    flat_natural_parameters,
    normal_messages,
)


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
        sigma = broadcast_setting("sigma", self.sigma, y_shape)
        return -np.sum(np.log(sigma)) - 0.5 * sigma.size * LOG_2PI

    def _residual(self, args) -> np.ndarray:
        """
        `(A x + b - y) / sigma`
        """
        xs, y = self._split(args)
        y_shape = np.shape(y)
        residual = broadcast_setting("b", self.b, y_shape) - y
        for matrix, x in zip(self.matrices, xs):
            self._check_shape(matrix, np.shape(x), y_shape)
            residual = residual + (
                x if matrix is None else np.tensordot(matrix, x, axes=np.ndim(x))
            )
        return residual / broadcast_setting("sigma", self.sigma, y_shape)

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

            P = J^T J,    J = [ A / sqrt(sigma^2 + v_y) ; diag(1 / sqrt(v_x)) ]

        with `v_y = 0` for data. It is inverted through the QR decomposition of `J`:
        `P` itself has the square of its condition number, which is large when the data
        leave a combination of the `x` to a prior much wider than `sigma`. The mean and
        variance of `y` are then taken over the full covariance; only the marginals
        returned are cut to a diagonal.

        A `y` that no other factor constrains is predicted: it has no weight in `J`.

        The log of the integral of the tilted distribution is the `log_norm` of the
        first message.
        """
        from scipy.linalg import qr, solve_triangular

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
        b = broadcast_setting("b", self.b, y_shape).ravel()
        s2 = broadcast_setting("sigma", self.sigma, y_shape).ravel() ** 2

        # A variable no other factor constrains has a flat cavity, of density 1.
        eta_x, precision_x = np.concatenate([flat_natural_parameters(x) for x in xs], axis=1)
        flat_x = precision_x == 0.0
        mean_x = eta_x / np.where(flat_x, 1.0, precision_x)

        if self.y is None:
            eta_y, precision_y = flat_natural_parameters(y)
            flat_y = precision_y == 0.0
            mean_y = eta_y / np.where(flat_y, 1.0, precision_y)
            # `v_y / (sigma^2 + v_y)` and `1 / (sigma^2 + v_y)`, for an infinite `v_y` too.
            gain = 1.0 / (1.0 + s2 * precision_y)
            weight = gain * precision_y
        else:
            flat_y = np.zeros(size, dtype=bool)
            mean_y, weight = np.ravel(y), 1.0 / s2

        residual = mean_y - A @ mean_x - b

        # The columns are scaled to unit length, so a mix of large and small x is well
        # conditioned.
        J = np.concatenate([A * np.sqrt(weight)[:, None], np.diag(np.sqrt(precision_x))])
        length = np.sqrt(np.sum(J ** 2, axis=0))
        J /= np.where(length > 0.0, length, 1.0)
        # Any prior, however wide, makes the posterior proper. Without one it is this
        # factor that has to determine x.
        n_flat = np.sum(flat_x)
        if n_flat and np.linalg.matrix_rank(J[:, flat_x]) < n_flat:
            raise ValueError(
                "x is not determined: no other factor constrains some of its elements, "
                "and this one leaves a combination of them free"
            )
        # With pivoting, and the rows of the data first, the much smaller rows of a wide
        # prior are not lost.
        Q, R, order = qr(J, mode="economic", pivoting=True)

        # The covariance of x is `root @ root.T`.
        root = np.empty_like(R)
        root[order] = solve_triangular(R, np.eye(len(R)))
        root /= length[:, None]
        shift = root @ (Q[:size].T @ (np.sqrt(weight) * residual))
        posterior_mean = mean_x + shift

        # Both quadratic terms are positive, so nothing cancels.
        log_norm = 0.5 * (
            np.sum(np.log(weight[~flat_y]) - LOG_2PI)
            + np.sum(np.log(precision_x[~flat_x]))
            + np.sum(flat_x) * LOG_2PI
            - 2 * np.sum(np.log(length) + np.log(np.abs(np.diagonal(R))))
            - np.sum(weight * (residual - A @ shift) ** 2)
            - np.sum(precision_x * shift ** 2)
        )
        if not self.normalised:
            log_norm += 0.5 * np.sum(np.log(s2) + LOG_2PI)

        means, variances = [posterior_mean], [np.sum(root ** 2, axis=1)]
        if self.y is None:
            means.append(gain * (A @ posterior_mean + b) + s2 * weight * mean_y)
            variances.append(gain * s2 + gain ** 2 * np.sum((A @ root) ** 2, axis=1))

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
        (`ExactFactorFit`, which `EPOptimiser.from_meanfield` selects, and
        `FactorGraphModel.optimise` for `GaussianPrior`s). The moments and
        the evidence are those of the joint Gaussian of all its variables, whose
        covariance is full. EP keeps the marginal variances only, so a graph where
        several factors share two or more of the same variables has exact means but
        approximate variances. Correlated variables belong in one factor. To hold
        several variables `theta_i ~ N(x_i . w, sigma)` in one factor, make each of them
        another `x`, with `y = 0` and minus the identity's columns as matrices.

        With cavities of any other family the factor is a function with an analytic
        gradient, for an optimiser such as `LaplaceOptimiser`.

        A `y` that no other factor constrains is a prediction: its message is the
        distribution of `A x + b` with the scatter `sigma`, and the factor changes neither
        `x` nor the evidence.

        The exact update solves for all the elements of `x` at once, at a cost of
        the cube of their number. The factor has no plates, so it cannot be split by a
        `StochasticEPOptimiser`.

        Parameters
        ----------
        x
            A variable, or a list of several, whose terms `A x` are added.
        y
            Data, or a variable.
        sigma
            The standard deviation of `y`, as fixed values that broadcast to its shape.
            A variable is refused: with an unknown width the update is not a Gaussian.
        A
            The matrix, of shape `y.shape + x.shape`: `(n, p)` for `n` values of `y` and
            a vector of length `p`, and `(p,)` when `y` is a number. `None` is the
            identity. For several variables, a list with a matrix or `None` for each,
            not one array.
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
            xs = list(x) if isinstance(x, (list, tuple)) else [x]
            if not isinstance(A, (list, tuple, type(None))):
                raise TypeError(
                    "with a list of x, A must be a list with a matrix (or None) for each "
                    f"of them, got {type(A).__name__}"
                )
            A = [None] * len(xs) if A is None else list(A)
            if not xs or len(A) != len(xs):
                raise ValueError(
                    f"A must hold one matrix for each x, got {len(A)} for {len(xs)}"
                )

        check_variables("x", xs, "express a multiple or an offset with A and b")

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

        b = fixed_array("b", b, "pass an unknown offset as another x")
        if not y_is_variable:
            y = fixed_array("y", y, "pass it alone")
            sigma = broadcast_setting("sigma", sigma, y.shape)
            b = broadcast_setting("b", b, y.shape)

        function = _LinearGaussian(
            matrices=[
                None
                if matrix is None
                else fixed_array("A", matrix, "the factor must be linear")
                for matrix in A
            ],
            b=b,
            y=None if y_is_variable else y,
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
