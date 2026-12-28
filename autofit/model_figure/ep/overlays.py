"""
The opt-in numbers of the EP state figure, each read from the run itself.

=============  ===========================================================================
overlay        what it draws, and where the number comes from
=============  ===========================================================================
``mean_std``   ``mean ± std`` on every variable: the mean field of ``model_approx``, reduced
               as ``mean_field_history.csv`` reduces it
``precision``  the width of every edge: the precision of the message the factor currently
               sends the variable, as a fraction of the variable's whole precision
``kl``         a sparkline on every factor: ``FactorHistory.kl_divergences``, the KL
               divergence between its consecutive updates
=============  ===========================================================================

This module reads one number per variable, per (factor, variable) pair and per factor. Which
member of a plate a node then shows is decided in
:mod:`~autofit.model_figure.ep.presentation`: never an average.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np

from autofit.model_figure.ep.spec import EPGraphSpec, label_for_variable

__all__ = [
    "OVERLAYS",
    "EPOverlays",
    "check_overlays",
    "precision_of",
]

#: The overlays that can be asked for.
OVERLAYS = ("mean_std", "precision", "kl")

#: The overlays read from the mean field, which need a ``model_approx``.
MEAN_FIELD_OVERLAYS = ("mean_std", "precision")


def check_overlays(overlays: Union[None, str, Iterable[str]]) -> Tuple[str, ...]:
    """
    ``overlays`` as a tuple in the order of :data:`OVERLAYS`, without repeats.

    Raises
    ------
    ValueError
        If one of them is not an overlay.
    """
    if overlays is None:
        return ()
    names = {overlays} if isinstance(overlays, str) else set(overlays)
    unknown = sorted(str(name) for name in names if name not in OVERLAYS)
    if unknown:
        raise ValueError(
            f"Unknown EP figure overlay {', '.join(map(repr, unknown))}. The overlays "
            f"are {', '.join(map(repr, OVERLAYS))}."
        )
    return tuple(name for name in OVERLAYS if name in names)


def precision_of(message) -> float:
    """
    The precision of a message, the lowest one if it is an array.

    For the Gaussian family it is the natural parameter that EP adds up over the factors, so
    the precisions the factors give a variable sum to the variable's own. A transformed
    message (e.g. of a ``UniformPrior``) adds up in the space of its base message, so the
    precision is taken there. It is negative for an improper message. For any other family it
    is one over the variance.
    """
    from autofit.messages.normal import NormalMessage
    from autofit.messages.truncated_normal import TruncatedNormalMessage

    base = getattr(message, "base_message", message)
    if isinstance(base, (NormalMessage, TruncatedNormalMessage)):
        precision = -2.0 * np.asarray(base.natural_parameters()[1], dtype=float)
    else:
        precision = 1.0 / np.asarray(message.variance, dtype=float)
    return float(np.min(precision))


@dataclass(frozen=True)
class EPOverlays:
    """
    Attributes
    ----------
    names
        The overlays that were asked for.
    mean_std
        ``(factor key, variable key)`` to ``(mean, std)`` of the variable that factor calls
        by that node. In a plate every member has its own.
    precision
        ``(factor key, variable key)`` to ``(precision, share)``: what the factor's message
        gives the variable, and that divided by the precision of the variable's mean field.
    kl
        Factor key to its KL divergences, oldest first. ``None`` where one of the two updates
        compared did not land.
    """

    names: Tuple[str, ...] = ()
    mean_std: Dict[Tuple[str, str], Tuple[float, float]] = field(default_factory=dict)
    precision: Dict[Tuple[str, str], Tuple[float, float]] = field(default_factory=dict)
    kl: Dict[str, Tuple[Optional[float], ...]] = field(default_factory=dict)

    @classmethod
    def from_run(
        cls,
        names: Tuple[str, ...],
        spec: EPGraphSpec,
        ep_history,
        factor_graph,
        factor_by_key: Dict[str, Any],
        model_approx=None,
    ) -> "EPOverlays":
        """
        Read the overlays in ``names`` from a run.

        Parameters
        ----------
        spec
            The structure the numbers are drawn on.
        ep_history
            ``EPOptimiser.ep_history``, read for ``kl``.
        factor_graph
            The graph the optimiser swept.
        factor_by_key
            Spec factor key to live factor.
        model_approx
            The latest ``EPMeanField``, read for ``mean_std`` and ``precision``.
        """
        needing = [name for name in names if name in MEAN_FIELD_OVERLAYS]
        if needing and model_approx is None:
            raise ValueError(
                f"The {' and '.join(map(repr, needing))} overlay reads the mean field, so "
                f"EPPlotter needs model_approx: the EPMeanField EPOptimiser.run returns, or "
                f"result.updated_ep_mean_field of a FactorGraphModel fit."
            )

        mean_std, precision = {}, {}
        if needing:
            mean_field = model_approx.mean_field
            factor_mean_field = model_approx.factor_mean_field

            for incidence, factor, variable in _incident(
                spec, factor_graph, factor_by_key
            ):
                pair = (incidence.factor_key, incidence.variable_key)
                if "mean_std" in names:
                    mean_std[pair] = _mean_std(mean_field[variable])
                if "precision" in names:
                    value = precision_of(factor_mean_field[factor][variable])
                    total = precision_of(mean_field[variable])
                    share = value / total if total > 0 else 0.0
                    # A prior stub stands for one prior factor per member: the lowest.
                    precision[pair] = min(
                        (value, share),
                        precision.get(pair, (value, share)),
                        key=lambda item: item[1],
                    )

        kl = {}
        if "kl" in names:
            for node in spec.factors:
                history = ep_history.history.get(factor_by_key.get(node.key))
                if history is not None:
                    kl[node.key] = tuple(
                        None if value is None else float(np.sum(value))
                        for value in history.kl_divergences
                    )

        return cls(names=names, mean_std=mean_std, precision=precision, kl=kl)


def _mean_std(message) -> Tuple[float, float]:
    from autofit.graphical.expectation_propagation.diagnostics import _scalar_mean_std

    return _scalar_mean_std(message)


def _incident(spec: EPGraphSpec, factor_graph, factor_by_key):
    """
    Every ``(incidence, live factor, live variable)`` of the figure. A prior stub yields one
    for each of the prior factors it stands for.
    """
    from autofit.graphical.declarative.factor.prior import PriorFactor

    prior_factors = {
        variable: factor
        for factor in factor_graph.factors
        if isinstance(factor, PriorFactor)
        for variable in factor.variables
    }
    variables: Dict[str, list] = {}
    stubs = []

    for incidence in spec.incidences:
        factor = factor_by_key.get(incidence.factor_key)
        if factor is None:
            stubs.append(incidence)
            continue
        for variable in factor.variables:
            if label_for_variable(factor, variable) == incidence.label:
                drawn = variables.setdefault(incidence.variable_key, [])
                if variable not in drawn:
                    drawn.append(variable)
                yield incidence, factor, variable

    for incidence in stubs:
        for variable in variables.get(incidence.variable_key, ()):
            if variable in prior_factors:
                yield incidence, prior_factors[variable], variable
