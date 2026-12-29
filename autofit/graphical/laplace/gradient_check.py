"""
Detection of a finite-difference gradient lost to floating-point precision
(PyAutoFit#1823).

`Factor` differentiates itself by forward differences with a step ``eps`` of 1e-8.
A likelihood computed in 32-bit cannot resolve that step, in its output or in its
input, so every difference is exactly zero and the optimiser takes the start point
for a mode. The dtype of the output does not show it (``float(...)`` hides a 32-bit
calculation), so the factor is evaluated at larger steps instead.
"""
from operator import attrgetter
from typing import Optional

import numpy as np

from autofit.graphical.factor_graphs.factor import Factor
from autofit.mapper.variable import Variable
from autofit.mapper.variable_operator import VariableData

#: A change of the factor's value below this fraction of the value is taken as
#: rounding noise of a 32-bit calculation.
RELATIVE_NOISE = 16 * float(np.finfo(np.float32).eps)

#: The least displacement of the mode, in units of its own width, that a non-zero
#: gradient has to imply before it is reported.
MIN_DISPLACEMENT = 0.1

#: The least ratio of the changes on the two sides of a point with a slope.
MIN_SLOPE_RATIO = 0.25


def uses_finite_differences(factor) -> bool:
    """Whether a factor is differentiated by the forward differences of `Factor`."""
    return (
        isinstance(factor, Factor)
        and not factor._vjp
        and factor._factor_jacobian == factor._numerical_factor_jacobian
    )


def _is_displaced(value_at, x: float, f0: float, eps: float, width: float) -> bool:
    """
    Whether the factor has a slope in one parameter that matters, given that its
    finite difference with a step of ``eps`` is zero.

    The step is raised tenfold at a time, up to the width of the mean field, until
    the factor's change stands clear of 32-bit rounding. The slope and curvature at
    that step say how far the mode is from ``x``.
    """
    step = 10 * eps
    while step <= width:
        f_plus, f_minus = value_at(x + step), value_at(x - step)
        if not (np.isfinite(f_plus) and np.isfinite(f_minus)):
            return False
        noise = RELATIVE_NOISE * max(abs(f0), abs(f_plus), abs(f_minus))
        rise, fall = f_plus - f0, f0 - f_minus
        if max(abs(rise), abs(fall)) > noise:
            # A slope lost by the small step shows on both sides of the point. A kink
            # or an edge next to a flat region, or a skewed mode, does not.
            smaller, larger = sorted((abs(rise), abs(fall)))
            has_slope = rise * fall > 0 and smaller > MIN_SLOPE_RATIO * larger
            # Less the noise, which a small step would turn into a huge curvature
            curvature = max(fall - rise - noise, 0.0) / step**2 + width**-2
            displacement = abs(rise + fall) / (2 * step) / np.sqrt(curvature)
            return bool(
                has_slope
                and abs(rise + fall) > noise
                and displacement > MIN_DISPLACEMENT
            )
        step *= 10
    return False


def lost_gradient_variable(factor_approx, state, widths) -> Optional[Variable]:
    """
    A variable whose gradient the factor's finite-difference step lost, or ``None``.

    Applies when every element of the factor's own numerical gradient is exactly zero
    at the parameters of ``state``. At a true stationary point, or for a factor that
    does not depend on its parameters, larger steps show no slope either and the
    answer is ``None``. A factor with deterministic variables, or with a gradient of
    its own, is not checked.

    Parameters
    ----------
    factor_approx
        The factor and its cavity.
    state
        The state at which the optimiser stopped.
    widths
        The standard deviation of the mean field, for each free variable.
    """
    factor = getattr(factor_approx, "factor", None)
    if not uses_finite_differences(factor) or factor.deterministic_variables:
        return None

    values = {**factor_approx.fixed_values, **state.parameters}
    # Cached by the factor: the optimiser has just evaluated this point.
    value, jacobian = factor.func_jacobian(values)
    f0 = float(np.sum(value))
    gradient = jacobian.grad()
    if not np.isfinite(f0) or any(
        np.any(np.asarray(gradient.get(v, 0.0)) != 0) for v in state.parameters
    ):
        return None

    for v in sorted(state.parameters, key=attrgetter("id")):
        x0 = np.asarray(state.parameters[v], dtype=float)
        width = np.broadcast_to(np.asarray(widths[v], dtype=float), x0.shape)
        cavity = factor_approx.cavity_dist.get(v)

        for index in np.ndindex(x0.shape):

            def value_at(x):
                shifted = x0.copy()
                shifted[index] = x
                parameters = VariableData({**state.parameters, v: shifted})
                if not state.update(parameters=parameters).valid or (
                    cavity is not None
                    and not np.all(np.isfinite(cavity.logpdf(shifted)))
                ):
                    return np.nan  # outside the variable's support
                return float(np.sum(factor({**values, v: shifted})))

            if not np.isfinite(width[index]):
                continue
            try:
                with np.errstate(all="ignore"):
                    if _is_displaced(
                        value_at, float(x0[index]), f0, factor.eps, float(width[index])
                    ):
                        return v
            except Exception:
                # The factor cannot be evaluated there. The optimiser did not ask
                # for these points, so they must not end the fit.
                continue
    return None
