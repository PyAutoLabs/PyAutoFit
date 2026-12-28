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
    A setting of a factor as strings to hash: a number, a text, a message or an array, or a
    list of them. An array has its shape and bytes, as a matrix can be large.

    Raises
    ------
    TypeError
        If it is anything else, which need not look the same in the next run of a script.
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
        array = np.asarray(value)
        if array.dtype.kind in "biuf":
            array = array.astype(float)
            return [str(array.shape), md5(array.tobytes()).hexdigest()]
        if array.dtype.kind in "US":
            return [str(array.shape), str(array.tolist())]
    raise TypeError(type(value).__name__)


def _rounded(values) -> List[str]:
    """
    Numbers as strings to hash, without the last digits, which differ between machines.
    """
    return [f"{float(value):.10g}" for value in np.ravel(values)]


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

        reserved = [
            argument
            for argument in factor.arg_names
            if argument.startswith("_") or hasattr(Collection(), argument)
        ]
        if reserved:
            raise TypeError(
                f"{name} has arguments with names that a model uses itself "
                f"({', '.join(reserved)}): give others with arg_names"
            )

        # A density that cannot be evaluated here may be right elsewhere, or not needed
        # for the closed form.
        try:
            shape = np.shape(factor._factor(*(p.value_for(0.5) for p in factor.args)))
        except Exception:
            shape = ()
        if shape not in ((), (1,)):
            raise TypeError(
                f"the log density of {name} has the shape {shape}, but it has to be one "
                f"number: priors are scalars, so a vector is a list of priors"
            )

        self.exact_factor = factor
        self._prior_model = Collection(dict(zip(factor.arg_names, factor.args)))
        self.optimiser = None
        self._include_prior_factors = True
        self._use_jax = False
        self.label = name

        derivatives = {}
        factor_vjp = factor.__dict__.get("_factor_vjp")
        if factor._vjp or factor_vjp is not None:
            derivatives["vjp"] = True
            derivatives["factor_vjp"] = factor_vjp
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

        try:
            messages = self._update_at_priors()
        except Exception as e:
            raise TypeError(
                f"the closed form update of {name} fails for the messages of its priors, "
                f"which are scalars: {type(e).__name__}: {e}"
            ) from e
        if any(np.size(message.mean) != 1 for message in messages):
            raise TypeError(
                f"the closed form update of {name} returns arrays: priors are scalars, so "
                f"a vector is a list of priors"
            )

    def _update_at_priors(self) -> tuple:
        """
        What the closed form returns for the messages of the priors, or nothing if it has
        none for them.
        """
        messages = [prior.message for prior in self.args]
        if self._has_exact_projection and not self._has_exact_projection(*messages):
            return ()
        return tuple((self._calc_exact_projection or self._calc_exact_update)(*messages))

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
        What identifies the factor, as strings to hash into the identifier of an EP run.

        That is its class, its settings which are numbers, arrays, texts or messages, and
        what it does: its log density at a few quantiles of its priors, and its closed form
        update for their messages. The last two depend on settings of any kind, such as a
        function.
        """
        cls = type(self._factor)
        identity = [f"{cls.__module__}.{cls.__qualname__}"]
        if isinstance(self._factor, MessageInterface):
            identity.extend(_identity_of(self._factor))
        else:
            for name, value in sorted(getattr(self._factor, "__dict__", {}).items()):
                try:
                    identity.extend([name, *_identity_of(value)])
                except TypeError:
                    identity.append(type(value).__name__)

        n = len(self.args)
        quantiles = np.concatenate(
            [
                np.full((3, n), [[0.2], [0.5], [0.8]]),
                np.random.default_rng(0).uniform(0.1, 0.9, size=(5, n)),
            ]
        )
        for units in quantiles:
            values = [prior.value_for(unit) for prior, unit in zip(self.args, units)]
            try:
                identity.extend(_rounded(self._factor(*values)))
            except Exception as e:
                identity.append(type(e).__name__)
        for message in self._update_at_priors():
            identity.extend(_rounded([*message.parameters, message.log_norm]))
        return identity

    def visualize(
        self, paths: AbstractPaths, instance: ModelInstance, during_analysis: bool
    ):
        pass
