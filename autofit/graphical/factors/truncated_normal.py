import math
from typing import Tuple, Union

import numpy as np

from autofit.graphical.factor_graphs.factor import Factor
from autofit.mapper.variable import Variable
from autofit.messages.normal import NormalMessage
from autofit.messages.truncated_normal import truncated_normal_moments

from .utils import (
    LOG_2PI,
    broadcast_setting,
    check_variables,
    fixed_array,
    flat_natural_parameters,
    normal_messages,
)


def _limit(name: str, value) -> float:
    """
    A limit as a float, which may be infinite. A prior is refused, as `float` would take
    its median.
    """
    if not isinstance(value, Variable) and np.ndim(value) == 0:
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    raise TypeError(
        f"{name} must be a fixed number, the same for every element of x, got "
        f"{type(value).__name__}"
    )


class _TruncatedNormal:
    """
    The function wrapped by a `TruncatedNormalFactor`.
    """

    __name__ = "truncated_normal"

    def __init__(self, mean, sigma, lower_limit: float, upper_limit: float):
        self.mean = mean
        self.sigma = sigma
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit
        self._log_mass = truncated_normal_moments(
            mean, sigma, lower_limit, upper_limit
        )[2]

    def _broadcast(self, shape) -> Tuple[np.ndarray, np.ndarray]:
        """
        The mean and sigma of each element of `x`.
        """
        return (
            broadcast_setting("mean", self.mean, shape),
            broadcast_setting("sigma", self.sigma, shape),
        )

    def _log_norm(self, shape) -> float:
        return np.sum(
            np.broadcast_to(
                -np.log(self.sigma) - 0.5 * LOG_2PI - self._log_mass, shape
            )
        )

    def __call__(self, x) -> float:
        mean, sigma = self._broadcast(np.shape(x))
        if np.any((x < self.lower_limit) | (x > self.upper_limit)):
            return -np.inf
        z = (x - mean) / sigma
        return self._log_norm(np.shape(z)) - 0.5 * np.sum(z ** 2)

    def factor_jacobian(self, x) -> Tuple[float, Tuple[np.ndarray]]:
        return self(x), ((self.mean - x) / self.sigma ** 2,)

    @staticmethod
    def has_exact_projection(message) -> bool:
        return isinstance(message, NormalMessage)

    def calc_exact_projection(self, cavity: NormalMessage) -> Tuple[NormalMessage]:
        """
        The mean and variance of the truncated normal times its cavity, which is
        another truncated normal with the same limits.
        """
        mean, sigma = (value.ravel() for value in self._broadcast(cavity.shape))
        s2 = sigma ** 2
        log_mass = np.broadcast_to(self._log_mass, cavity.shape).ravel()
        eta, precision = flat_natural_parameters(cavity)

        total = precision + 1.0 / s2
        moments = truncated_normal_moments(
            (eta + mean / s2) / total,
            total ** -0.5,
            self.lower_limit,
            self.upper_limit,
        )

        # The integral of the two Gaussians without limits. A flat cavity has density 1.
        flat = precision == 0.0
        variance = s2 + 1.0 / np.where(flat, 1.0, precision)
        offset = mean - eta / np.where(flat, 1.0, precision)
        overlap = np.where(
            flat, 0.0, -0.5 * (LOG_2PI + np.log(variance) + offset ** 2 / variance)
        )
        return normal_messages(
            moments[0],
            moments[1],
            (cavity,),
            np.sum(overlap + moments[2] - log_mass),
        )


class TruncatedNormalFactor(Factor):
    def __init__(
        self,
        x: Variable,
        mean: Union[np.ndarray, float],
        sigma: Union[np.ndarray, float],
        lower_limit: float = -math.inf,
        upper_limit: float = math.inf,
        name: str = "",
    ):
        """
        A normal distribution of `x` cut to an interval, for a variable that the graph
        approximates with a `NormalMessage`.

        It puts limits on a variable whose messages must stay Normal, such as one that a
        `LinearGaussianFactor` connects to others. A `TruncatedGaussianPrior` instead
        makes every message of its variable truncated.

        When the cavity is a `NormalMessage` the EP update is exact: the mean, variance
        and evidence of the truncated distribution, also far in a tail (see
        `truncated_normal_moments`). The posterior EP reports is a Gaussian of that mean and variance, so it has
        some mass outside the limits.

        Parameters
        ----------
        x
            A variable.
        mean, sigma
            Fixed values, those of the normal distribution before it is cut, that
            broadcast to the shape of `x`.
        lower_limit, upper_limit
            The limits, fixed numbers which are the same for every element of `x`.
        name
            The name of the factor.
        """
        sigma = fixed_array("sigma", sigma, "an unknown width has no exact update")
        if not (sigma > 0.0).all():
            raise ValueError("sigma must be positive")
        check_variables("x", [x], "an array of values is one variable")
        lower_limit = _limit("lower_limit", lower_limit)
        upper_limit = _limit("upper_limit", upper_limit)
        if not lower_limit < upper_limit:
            raise ValueError("lower_limit must be below upper_limit")

        function = _TruncatedNormal(
            fixed_array("mean", mean, "use a LinearGaussianFactor and limits of its own"),
            sigma,
            lower_limit,
            upper_limit,
        )
        super().__init__(
            function,
            x,
            name=name,
            arg_names=["x"],
            factor_jacobian=function.factor_jacobian,
        )
