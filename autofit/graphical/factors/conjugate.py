from typing import Tuple, Union

import numpy as np

from autofit.graphical.factor_graphs.factor import Factor
from autofit.mapper.variable import Variable
from autofit.messages.beta import BetaMessage
from autofit.messages.gamma import GammaMessage

from .utils import check_variables, fixed_array


def _count_array(name: str, value) -> np.ndarray:
    array = fixed_array(name, value, "it is data")
    if (array < 0).any() or (array != np.round(array)).any():
        raise ValueError(f"{name} must be whole numbers that are not negative")
    return array


def _sum_observations(array: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """
    The sum of an array of observations over the axes its variable does not have, which
    come first.
    """
    n_axes = array.ndim - len(shape)
    if n_axes < 0 or array.shape[n_axes:] != shape:
        raise ValueError(
            f"the data has shape {array.shape}, which must end with the shape of the "
            f"variable, {shape}"
        )
    return array.sum(axis=tuple(range(n_axes)))


class _PoissonCount:
    """
    The function wrapped by a `PoissonCountFactor`.
    """

    __name__ = "poisson_count"

    def __init__(self, counts: np.ndarray, exposure: np.ndarray):
        from scipy.special import gammaln

        self.counts = counts
        self.exposure = exposure
        # The terms of the log likelihood without the rate.
        self.constant = np.sum(counts * np.log(exposure) - gammaln(counts + 1))

    def _sums(self, shape) -> Tuple[np.ndarray, np.ndarray]:
        return (
            _sum_observations(self.counts, shape),
            _sum_observations(self.exposure, shape),
        )

    def __call__(self, rate) -> float:
        from scipy.special import xlogy

        counts, exposure = self._sums(np.shape(rate))
        if np.any(rate < 0):
            return -np.inf
        return self.constant + np.sum(xlogy(counts, rate) - exposure * rate)

    def factor_jacobian(self, rate) -> Tuple[float, Tuple[np.ndarray]]:
        counts, exposure = self._sums(np.shape(rate))
        return self(rate), (counts / rate - exposure,)

    @staticmethod
    def has_exact_projection(message) -> bool:
        return isinstance(message, GammaMessage)

    def calc_exact_projection(self, cavity: GammaMessage) -> Tuple[GammaMessage]:
        """
        The Gamma distribution of the rate given the counts.
        """
        counts, exposure = self._sums(cavity.shape)
        posterior = GammaMessage(
            cavity.alpha + counts, cavity.beta + exposure, id_=cavity.id
        )
        # A variable that no other factor constrains has a flat cavity, of density 1.
        flat = (cavity.alpha == 1.0) & (cavity.beta == 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            cavity_partition = np.where(flat, 0.0, cavity.log_partition())
        posterior.log_norm = self.constant + np.sum(
            posterior.log_partition() - cavity_partition
        )
        return (posterior,)


class PoissonCountFactor(Factor):
    def __init__(
        self,
        rate: Variable,
        counts: Union[np.ndarray, int],
        exposure: Union[np.ndarray, float] = 1.0,
        name: str = "",
    ):
        """
        Poisson counts of an unknown rate, `counts ~ Poisson(rate * exposure)`.

        When the cavity is a `GammaMessage` its EP update is exact (`ExactFactorFit`,
        which `EPOptimiser.from_meanfield` selects): the posterior is the Gamma
        distribution with `alpha + sum(counts)` and `beta + sum(exposure)`. With any
        other cavity it is a function with an analytic gradient.

        Parameters
        ----------
        rate
            A variable.
        counts
            The data, of the shape of `rate` or with further axes before it, over which
            the counts are repeated observations of the same rate.
        exposure
            The time, area or efficiency of each count, that broadcasts to their shape.
        name
            The name of the factor.
        """
        check_variables("rate", [rate], "express a multiple with exposure")
        counts = _count_array("counts", counts)
        exposure = np.broadcast_to(
            fixed_array("exposure", exposure, "it must be known"), counts.shape
        )
        if not (exposure > 0.0).all():
            raise ValueError("exposure must be positive")

        function = _PoissonCount(counts, exposure)
        super().__init__(
            function,
            rate,
            name=name,
            arg_names=["rate"],
            factor_jacobian=function.factor_jacobian,
        )


class _Binomial:
    """
    The function wrapped by a `BinomialFactor`.
    """

    __name__ = "binomial"

    def __init__(self, successes: np.ndarray, trials: np.ndarray):
        from scipy.special import gammaln

        self.successes = successes
        self.failures = trials - successes
        # The log of the binomial coefficients.
        self.constant = np.sum(
            gammaln(trials + 1)
            - gammaln(self.successes + 1)
            - gammaln(self.failures + 1)
        )

    def _sums(self, shape) -> Tuple[np.ndarray, np.ndarray]:
        return (
            _sum_observations(self.successes, shape),
            _sum_observations(self.failures, shape),
        )

    def __call__(self, probability) -> float:
        from scipy.special import xlog1py, xlogy

        successes, failures = self._sums(np.shape(probability))
        if np.any((probability < 0) | (probability > 1)):
            return -np.inf
        return self.constant + np.sum(
            xlogy(successes, probability) + xlog1py(failures, -probability)
        )

    def factor_jacobian(self, probability) -> Tuple[float, Tuple[np.ndarray]]:
        successes, failures = self._sums(np.shape(probability))
        return (
            self(probability),
            (successes / probability - failures / (1 - probability),),
        )

    @staticmethod
    def has_exact_projection(message) -> bool:
        return isinstance(message, BetaMessage)

    def calc_exact_projection(self, cavity: BetaMessage) -> Tuple[BetaMessage]:
        """
        The Beta distribution of the probability given the successes and failures.
        """
        successes, failures = self._sums(cavity.shape)
        posterior = BetaMessage(
            cavity.alpha + successes, cavity.beta + failures, id_=cavity.id
        )
        posterior.log_norm = self.constant + np.sum(
            posterior.log_partition() - cavity.log_partition()
        )
        return (posterior,)


class BinomialFactor(Factor):
    def __init__(
        self,
        probability: Variable,
        successes: Union[np.ndarray, int],
        trials: Union[np.ndarray, int] = 1,
        name: str = "",
    ):
        """
        The number of successes in trials of an unknown probability,
        `successes ~ Binomial(trials, probability)`. With the default of one trial it is
        a Bernoulli factor, of outcomes 0 or 1.

        When the cavity is a `BetaMessage` its EP update is exact (`ExactFactorFit`,
        which `EPOptimiser.from_meanfield` selects): the posterior is the Beta
        distribution with `alpha + sum(successes)` and `beta + sum(failures)`. With any
        other cavity it is a function with an analytic gradient.

        Parameters
        ----------
        probability
            A variable.
        successes
            The data, of the shape of `probability` or with further axes before it, over
            which the outcomes are repeated observations of the same probability.
        trials
            The number of trials of each, that broadcasts to the shape of `successes`.
        name
            The name of the factor.
        """
        check_variables("probability", [probability], "it has no other form")
        successes = _count_array("successes", successes)
        trials = np.broadcast_to(_count_array("trials", trials), successes.shape)
        if (successes > trials).any():
            raise ValueError("successes cannot be more than trials")

        function = _Binomial(successes, trials)
        super().__init__(
            function,
            probability,
            name=name,
            arg_names=["probability"],
            factor_jacobian=function.factor_jacobian,
        )
