from typing import List

import numpy as np

from autofit.graphical.factor_graphs.factor import Factor
from autofit.mapper.model import ModelInstance
from autofit.mapper.prior.abstract import Prior
from autofit.mapper.prior_model.collection import Collection
from autofit.messages.interface import MessageInterface
from autofit.non_linear.paths.abstract import AbstractPaths
from autofit.tools.namer import namer

from .abstract import AbstractModelFactor


def _identity_of(value) -> List[str]:
    """
    A setting of a factor as strings to hash: an array by its shape and bytes, as a matrix
    can be large.
    """
    from hashlib import md5

    from autofit.mapper.identifier import Identifier

    if isinstance(value, MessageInterface):
        # The id of a message differs between two runs of one script.
        base = getattr(value, "base_message", value)
        return [
            type(base).__name__,
            *_identity_of(list(base.parameters)),
            *Identifier(list(getattr(value, "transforms", ()))).hash_list,
        ]
    if isinstance(value, (list, tuple)):
        return [part for item in value for part in _identity_of(item)]
    if value is None or isinstance(value, (str, bool)):
        return [str(value)]
    if isinstance(value, (int, float, np.ndarray, np.generic)):
        array = np.asarray(value, dtype=float)
        return [str(array.shape), md5(array.tobytes()).hexdigest()]
    return Identifier(value).hash_list


class ExactModelFactor(AbstractModelFactor):
    def __init__(self, factor: Factor):
        """
        A factor with a closed form EP update, such as a `LinearGaussianFactor`, as part of
        a `FactorGraphModel`, which wraps the ones it is given in this class.

        It has the model and the analysis that the other factors of such a graph have. The
        model is a collection of the factor's priors, named after its arguments, and the
        log likelihood is the factor's log density. A fit of the whole graph with one search
        therefore includes the factor.

        Parameters
        ----------
        factor
            A factor whose variables are all priors, with a `calc_exact_projection` or a
            `calc_exact_update` (`autofit/graphical/README.md` §3.2).
        """
        name = factor.name
        if name == getattr(factor._factor, "__name__", None):
            # Without a name of its own it has the name of its function, which another
            # factor of the graph may have too.
            name = namer(type(factor).__name__)

        if factor._calc_exact_projection is None and factor._calc_exact_update is None:
            raise TypeError(
                f"{name} has no closed form update, so it cannot be in a "
                f"FactorGraphModel: use an AnalysisFactor for a likelihood"
            )
        for variable in factor.args:
            if not isinstance(variable, Prior):
                raise TypeError(
                    f"every variable of {name} must be a prior to be in a "
                    f"FactorGraphModel, got {type(variable).__name__}"
                )
        if factor.deterministic_variables or factor.plates:
            raise TypeError(
                f"{name} has plates or deterministic variables, which a "
                f"FactorGraphModel does not support"
            )

        self.exact_factor = factor
        self._prior_model = Collection(dict(zip(factor.arg_names, factor.args)))
        self.optimiser = None
        self._include_prior_factors = True
        self._use_jax = False
        self.label = name

        derivatives = {}
        if factor._vjp:
            derivatives["vjp"] = True
            derivatives["factor_vjp"] = factor.__dict__.get("_factor_vjp")
        elif factor._factor_jacobian != factor._numerical_factor_jacobian:
            derivatives["factor_jacobian"] = factor._factor_jacobian

        Factor.__init__(
            self,
            factor._factor,
            *factor.args,
            name=name,
            arg_names=list(factor.arg_names),
            eps=factor.eps,
            **derivatives,
        )

    # The wrapped function takes its arguments by position.
    _factor_args = Factor._factor_args

    @property
    def analysis(self) -> "ExactModelFactor":
        """
        The factor is its own analysis.
        """
        return self

    def log_likelihood_function(self, instance: ModelInstance, shared=None) -> float:
        """
        The log density of the factor.

        Parameters
        ----------
        instance
            A value for each prior, named after the arguments of the factor.
        shared
            The state shared between the factors of the graph, which is not used.
        """
        return self._factor(*(getattr(instance, name) for name in self.arg_names))

    def name_for_variable(self, variable) -> str:
        return f"{self.name}.{self.arg_names[self.args.index(variable)]}"

    @property
    def identity(self) -> List[str]:
        """
        The settings of the factor, such as the matrix and the data of a
        `LinearGaussianFactor`, as strings to hash into the identifier of an EP run.
        """
        settings = self._factor
        if not isinstance(settings, MessageInterface):
            settings = [
                item
                for name, value in sorted(getattr(settings, "__dict__", {}).items())
                if not callable(value)
                for item in (name, value)
            ]
        return _identity_of(settings)

    def visualize(
        self, paths: AbstractPaths, instance: ModelInstance, during_analysis: bool
    ):
        pass
