from typing import Sequence, Tuple

import numpy as np

from autofit.mapper.variable import Variable
from autofit.messages.normal import NormalMessage

LOG_2PI = np.log(2 * np.pi)

# The least a factor narrows each marginal, as a fraction of the cavity's precision.
MIN_GAIN = 1e-12


def fixed_array(name: str, value, advice: str) -> np.ndarray:
    """
    A setting of a factor as an array of finite floats, refused if it is a variable.
    """
    values = value if isinstance(value, (list, tuple, np.ndarray)) else [value]
    if any(isinstance(v, Variable) for v in np.ravel(np.array(values, dtype=object))):
        raise TypeError(f"{name} must be a fixed number or array, not a variable: {advice}")
    try:
        array = np.array(value, dtype=float)
    except (TypeError, ValueError) as e:
        raise TypeError(
            f"{name} must be a fixed number or array, got {type(value).__name__}: "
            f"{advice}"
        ) from e
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def broadcast_setting(name: str, value: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """
    A setting of a factor broadcast to the shape of the value it applies to. A larger
    one is refused, as it would count that value more than once.
    """
    try:
        return np.broadcast_to(value, shape)
    except ValueError as e:
        raise ValueError(
            f"{name} has shape {value.shape}, which does not broadcast to {shape}"
        ) from e


def check_variables(name: str, variables: Sequence, advice: str):
    """
    Refuse anything but variables, such as a number or arithmetic on a prior.
    """
    for variable in variables:
        if not isinstance(variable, Variable):
            raise TypeError(
                f"{name} must be a variable, got {type(variable).__name__}: {advice}"
            )


def flat_natural_parameters(message: NormalMessage) -> np.ndarray:
    """
    The flattened `mean / variance` and `1 / variance` of a message, which are finite
    when its variance is infinite.
    """
    eta1, eta2 = message.natural_parameters()
    eta1, precision = (
        np.broadcast_to(value, message.shape).ravel() for value in (eta1, -2.0 * eta2)
    )
    if not (np.isfinite(eta1) & np.isfinite(precision) & (precision >= 0.0)).all():
        raise ValueError(f"the cavity {message} is not a normal distribution")
    return np.array([eta1, precision])


def normal_messages(
    mean: np.ndarray,
    variance: np.ndarray,
    cavity: Sequence[NormalMessage],
    log_norm: float,
) -> Tuple[NormalMessage, ...]:
    """
    A message for each cavity message out of the concatenated means and variances. The
    first carries the `log_norm`.

    EP divides the cavity out of these. Where the factor says nothing about an element
    the quotient would be flat, which a `NormalMessage` cannot represent: EP would keep
    the factor's previous message, at first the one the fit started with. The variance is
    held just below the cavity's instead, so the quotient is a very wide message.
    """
    messages = []
    start = 0
    for message in cavity:
        index = slice(start, start + message.size)
        start += message.size
        precision = flat_natural_parameters(message)[1]
        widest = np.divide(
            1.0 - MIN_GAIN,
            precision,
            out=np.full(message.size, np.inf),
            where=precision > 0.0,
        )
        sigma = np.sqrt(np.minimum(variance[index], widest))
        # `[()]` makes a scalar of an array without dimensions.
        messages.append(
            NormalMessage(
                mean[index].reshape(message.shape)[()],
                sigma.reshape(message.shape)[()],
                log_norm=log_norm if not messages else 0.0,
                id_=message.id,
            )
        )
    return tuple(messages)
