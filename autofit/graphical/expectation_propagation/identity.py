"""
What an EP run's output folder is named after.

EP reloads the factor searches that already finished in its output folder, so the folder
name has to change whenever the fit does (PyAutoFit#1870).
"""

import json
from typing import Dict, List, Optional

from autofit.graphical.factor_graphs.factor import Factor
from autofit.mapper.identifier import Identifier, settings_for_model


def ep_identity_from(factors: List[Factor], optimisers: Dict, updater) -> List[str]:
    """
    Everything that decides the result of an EP run, as strings to hash into its identifier.

    For each factor, in the order EP visits them: its model, which of its priors are shared
    and with which other factors, and its optimiser. Then the updater. Two priors with the
    same limits hash alike, so the models do not show the sharing: each prior is numbered by
    its first appearance in the graph instead.

    Prior factors come last, ordered by the number of their prior. The graph orders them by
    prior id, which can differ between two runs of one script.

    ``max_steps`` and the stopping tolerances are left out, so a run can be extended. The
    data are left out, as they are for any fit: a reloaded factor search is checked against
    them (``SearchFactorOptimiser``). A factor with a closed form update has no search to
    check, so all its settings are included.

    Parameters
    ----------
    factors
        The factors of the graph, in the order they are optimised.
    optimisers
        The optimiser of each factor.
    updater
        The policy that controls how strongly each factor updates the mean field.
    """
    from autofit.graphical.declarative.factor.exact import ExactModelFactor
    from autofit.graphical.declarative.factor.prior import PriorFactor

    numbers = {}

    def number_of(prior):
        return numbers.setdefault(prior.id, len(numbers))

    identity = []
    prior_factors = []

    for factor in factors:
        if isinstance(factor, PriorFactor):
            prior_factors.append(factor)
            continue
        identity.append(type(factor).__name__)
        model = getattr(factor, "prior_model", None)
        if model is not None:
            identity.extend(Identifier(model).hash_list)
            paths = sorted(
                model.path_priors_tuples, key=lambda item: tuple(map(str, item[0]))
            )
            identity.extend(f"prior_{number_of(prior)}" for _, prior in paths)
            if model.gathered_assertions():
                # Earlier versions ignored them, so their results must not be reloaded.
                identity.append("assertions_enforced")
        if isinstance(factor, ExactModelFactor):
            # Its settings and data are not in the model.
            identity.extend(factor.identity)
        optimiser = settings_for_model(optimisers[factor], model)
        identity.extend(Identifier(optimiser).hash_list)

    for factor in sorted(prior_factors, key=lambda factor: number_of(factor.prior)):
        identity.extend([type(factor).__name__, f"prior_{number_of(factor.prior)}"])
        identity.extend(Identifier(optimisers[factor]).hash_list)

    identity.extend(updater.identity_from(factors))
    return identity


def analysis_tag_from(factors: List[Factor]) -> Optional[str]:
    """
    The analysis tag (``Analysis.identifier_tag``) of an EP run, or ``None`` if no analysis
    has one.

    EP fits each analysis on its own, so their tags may differ. Then the run's tag lists
    them all.
    """
    from autofit.graphical.declarative.factor.analysis import AnalysisFactor
    from autofit.non_linear.analysis import identifier_tag_of

    tags = [
        identifier_tag_of(factor.analysis, model=factor.prior_model)
        for factor in factors
        if isinstance(factor, AnalysisFactor)
    ]
    if len(set(tags)) <= 1:
        return next(iter(tags), None)
    return json.dumps(tags)
