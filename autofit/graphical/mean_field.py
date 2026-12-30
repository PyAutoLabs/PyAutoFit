import logging
from collections import ChainMap
from copy import deepcopy
from numbers import Real
from typing import Dict, Tuple, Optional, Union, Iterable
from operator import attrgetter

import numpy as np

from autonerves import cached_property
from autofit import exc
from autofit.graphical.factor_graphs.abstract import AbstractNode
from autofit.graphical.factor_graphs.factor import Factor
from autofit.graphical.factor_graphs.jacobians import AbstractJacobian
from autofit.graphical.utils import (
    StatusFlag,
    prod,
    OptResult,
    Status,
    LogWarnings,
)
from autofit.mapper.prior.abstract import Prior
from autofit.mapper.prior_model.collection import Collection
from autofit.mapper.variable import (
    Variable,
    Plate,
    VariableData,
    FactorValue,
)
from autofit.mapper.variable_operator import VariableFullOperator
from autofit.messages.abstract import AbstractMessage
from autofit.messages.fixed import FixedMessage
from autofit.messages.interface import MessageInterface

VariableFactorDist = Dict[str, Dict[Factor, AbstractMessage]]
Projection = Dict[str, AbstractMessage]

logger = logging.getLogger(__name__)

_log_projection_warnings = logger.debug

Delta = Union[float, "MeanField"]

#: What `MeanField.update_factor_mean_field` does with a variable whose new factor
#: message is invalid (e.g. of negative precision).
INVALID_PROJECTION_MODES = ("revert", "flat", "damp")

#: The precision of a flat message as a fraction of the cavity's. It is not exactly
#: zero because a Normal message of zero precision has no finite normalisation, which
#: would make the evidence NaN, and the product of two of them has no mean.
FLAT_PRECISION = 1e-12

#: How many times ``"damp"`` halves delta before it reverts to the previous message.
MAX_DELTA_HALVINGS = 10


def is_message(message):
    return isinstance(message, MessageInterface)


def _log_det_correlation(precision) -> float:
    """
    The log determinant of the correlation matrix of a Gaussian: what its correlations
    add to twice the log of its integral. It is the same in the base coordinates
    of transformed messages, as each of those is a function of one parameter.

    Parameters
    ----------
    precision
        The inverse of the covariance, over all variables. If it is not positive definite,
        which only a quasi-Newton estimate can be, 0 is returned.
    """
    if precision.is_diagonal:
        return 0.0
    matrix = precision.to_full().operator.to_dense()
    try:
        chol = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return 0.0
    variance = np.diag(np.linalg.inv(matrix))
    return -float(2 * np.sum(np.log(np.diag(chol))) + np.sum(np.log(variance)))


# Does this need to be a Factor?
class MeanField(Collection, Dict[Variable, AbstractMessage], Factor):
    """For a factor with multiple variables, this class represents the
    the mean field approximation to that factor,

    f(x₁, x₂, x₃) = q(x₁, x₂, x₃) = q₁(x₁) q₂(x₂) q₃(x₃)

    Internally these variables approximations are stored in a
    dictionary with the variables as keys and the message or
    variable distribution as values


    Methods
    -------
    keys()
        returns the variables of the mean_field

    logpdf({x₁: x1, x₂: x2, x₃: x3})
        returns the q(x₁, x₂, x₃), axis defines the axes over which
        to reduce the return, if the meanfield is duplicated over multiple
        plates.

    logpdf_gradient({x₁: x1, x₂: x2, x₃: x3})
        returns the q(x₁, x₂, x₃) and the gradients for each input.
        to save memory the gradients are always the shape of the input
        values (i.e. this does not calculate the Jacobian)
    """

    def __init__(
        self,
        dists: Dict[Variable, Union[AbstractMessage, float]],
        plates: Optional[Tuple[Plate, ...]] = None,
        log_norm: np.ndarray = 0.0,
    ):
        dict.__init__(self, dists)
        Factor.__init__(self, self._logpdf, *self, arg_names=[])
        Collection.__init__(self)

        if isinstance(dists, MeanField):
            self.log_norm = dists.log_norm
            self._plates = dists.plates
        else:
            self.log_norm = log_norm
            self._plates = self.sorted_plates if plates is None else plates

    def copy(self) -> "MeanField":
        return type(self)(self)

    def __radd__(self, other):
        return self + other

    def __add__(self, other):
        return type(self)(
            {variable: message + other for variable, message in self.items()},
            plates=self.plates,
            log_norm=self.log_norm,
        )

    def __rsub__(self, other):
        return (-self) + other

    def __sub__(self, other):
        return self + (-other)

    def __neg__(self):
        return type(self)(
            {variable: -message for variable, message in self.items()},
            plates=self.plates,
            log_norm=self.log_norm,
        )

    @cached_property
    def fixed_values(self):
        return VariableData(
            {k: dist.mean for k, dist in self.items() if isinstance(dist, FixedMessage)}
        )

    @classmethod
    def from_priors(
        cls, priors: Iterable[Prior], log_norm: float = 0.0
    ) -> "MeanField":
        """
        Create a MeanField from a list of priors.

        This works because priors are a kind of variable and
        messages can be derived from priors.

        Parameters
        ----------
        priors
            A list of priors
        log_norm
            The log-normalisation carried by this mean field. For a
            search-driven factor update this is the sampler's log-evidence of
            the tilted-distribution fit — the per-factor ``Ẑₐ`` of README §5
            Eq. (14), which the projection is documented to carry on
            ``MeanField.log_norm`` (#1332 F7(b)); NaN when the search
            estimates none. Defaults to 0.0, for a mean field that is not the
            result of a fit.

        Returns
        -------
        A mean field
        """
        return MeanField(
            {prior: prior.message for prior in priors},
            log_norm=log_norm,
        )

    pop = dict.pop
    values = dict.values
    items = dict.items
    __getitem__ = dict.__getitem__
    __len__ = dict.__len__

    @property
    def shapes(self):
        return {v: np.shape(m) for v, m in self.items()}

    @property
    def sizes(self):
        return {v: np.size(m) for v, m in self.items()}
    
    @property 
    def names(self):
        return {v.name: m for v, m in self.items()}

    def __getitem__(self, index):
        if isinstance(index, Variable):
            return dict.__getitem__(self, index)
        else:
            return self.subset(self.variables, plates_index=index)

    def __setitem__(self, index, value):
        if isinstance(index, Variable):
            dict.__setitem__(self, index, value)
        elif isinstance(value, MeanField):
            self.update_mean_field(value, index)

    def merge(self, index, mean_field):
        new_dist = dict(self)
        if index:
            plate_sizes = VariableData.plate_sizes(self)
            for v, message in mean_field.items():
                i = v.make_indexes(index, plate_sizes)
                new_dist[v] = new_dist[v].merge(i, message)
        else:
            new_dist.update(mean_field)

        return MeanField(new_dist)

    def update_mean_field(self, mean_field, plates_index=None):
        if plates_index:
            plate_sizes = VariableData.plate_sizes(self)
            for v, new_message in mean_field.items():
                index = v.make_indexes(plates_index, plate_sizes)
                self[v][index] = new_message
        else:
            self.update(mean_field)

        return self

    def subset(self, variables=None, plates_index=None):
        cls = type(self) if isinstance(self, MeanField) else MeanField
        variables = variables or self.variables
        if plates_index:
            plate_sizes = VariableData.plate_sizes(self)
            variable_index = (
                (v, v.make_indexes(plates_index, plate_sizes)) for v in variables
            )
            mean_field = dict((v, self[v][index]) for v, index in variable_index)

            return cls(mean_field)

        return cls((v, self[v]) for v in variables if v in self.keys())

    def rescale(self, rescale: Dict[Variable, float]) -> "MeanField":
        rescaled = {}
        for v, message in self.items():
            scale = rescale.get(v, 1)
            if scale == 1:
                rescaled[v] = message
            elif scale == 0:
                rescaled[v] = 1.0
            else:
                rescaled[v] = message ** scale

        return MeanField(rescaled)
    
    def map(self, func):
        return VariableData({v: func(dist) for v, dist in self.items()})

    def attr(self, attr: str):
        return MeanField.map(self, attrgetter(attr))

    @property
    def mean(self):
        return self.attr("mean")

    @property
    def variance(self):
        return self.attr("variance")

    @property
    def std(self):
        return self.attr("std")

    @property
    def scale(self):
        return self.attr("scale")

    @property
    def lower_limit(self):
        return self.map(
            lambda m: np.full(m.shape, m.lower_limit) if m.shape else m.lower_limit
        )

    @property
    def upper_limit(self):
        return self.map(
            lambda m: np.full(m.shape, m.upper_limit) if m.shape else m.upper_limit
        )
    
    def zeros_like(self):
        return MeanField.map(self, lambda m: m.zeros_like())

    def precision(self, variables=None):
        variables = variables or self.all_variables
        variances = MeanField.attr(self, "variance").subset(variables)
        return VariableFullOperator.from_diagonal(variances ** -1)

    @property
    def arguments(self) -> Dict[Variable, Prior]:
        """
        Arguments that can be used to update a Model
        """
        return {v: dist for v, dist in self.items()}

    def _logpdf(self, *args: np.ndarray) -> np.ndarray:
        return self.logpdf(dict(zip(self.args, args)))

    def logpdf(self, values: Dict[Variable, np.ndarray],) -> np.ndarray:
        """Calculates the logpdf of the passed values for messages

        the result is broadcast to the appropriate shape given the variable
        plates
        """
        return sum(np.sum(m.logpdf(values[v])) for v, m in self.items())

    def logpdf_gradient(self, values: Dict[Variable, np.ndarray], **kwargs):
        logl = 0
        gradl = {}
        for v, m in self.items():
            lv, gradl[v] = m.logpdf_gradient(values[v])
            logl += np.sum(lv)

        return logl, gradl

    def __repr__(self):
        reprdict = "{\n" + "\n".join(f"  {k}: {v}" for k, v in self.items()) + "\n  }"
        classname = type(self).__name__
        return f"{classname}({reprdict}, log_norm={self.log_norm})"

    @property
    def is_valid(self):
        return all(d.is_valid for d in self.values())

    def prod(self, *approxs: "MeanField", default=None) -> "MeanField":
        dists = [
            (
                key,
                prod(
                    (other_mean_field.get(key, 1.0) for other_mean_field in approxs),
                    message,
                ),
            )
            for key, message in self.items()
        ]
        if default is not None:
            dists = [
                (key, message if is_message(message) else default[key])
                for key, message in dists
            ]
        return MeanField({k: m for k, m in dists if is_message(m)})

    __mul__ = prod

    def __truediv__(self, other: "MeanField") -> "MeanField":
        # log_norm must be passed by keyword: the second positional ctor slot
        # is `plates`, and passing it positionally silently dropped the
        # evidence AND stored a float in `_plates` (#1332 F1).
        return type(self)(
            {k: m / other.get(k, 1.0) for k, m in self.items()},
            log_norm=self.log_norm - other.log_norm,
        )

    def __pow__(self, other: Union[float, "MeanField"]) -> "MeanField":
        if isinstance(other, Real):
            return type(self)(
                {k: m ** other for k, m in self.items()},
                log_norm=self.log_norm * other,
            )
        # Per-variable exponents: there is no meaningful scalar aggregate of
        # the two mean-field log_norms (the per-message log_norms carry
        # through each message's __pow__); the previous
        # `self.log_norm * other.log_norm` was not a meaningful quantity and
        # additionally landed in the plates slot (#1332 F1).
        return type(self)(
            {key: value ** other[key] for key, value in self.items()},
            log_norm=0.0,
        )

    def log_normalisation(self, other: "MeanField") -> float:
        return sum(np.sum(dist.log_normalisation(other[v])) for v, dist in self.items())

    def update_invalid(self, other: "MeanField") -> "MeanField":
        mean_field = {}
        for k, m in self.items():
            m2 = other.get(k)
            mean_field[k] = m.update_invalid(m2) if m2 else m

        return type(self)(mean_field, log_norm=self.log_norm)

    def check_valid(self):
        return VariableData((v, m.check_valid()) for v, m in self.items())

    def check_changed(self, other: "MeanField") -> VariableData:
        """
        Per variable, whether this mean field's message differs from `other`'s.

        Messages are compared on their natural parameters — the one
        parameterisation every family exposes, `TransformedMessage` included,
        and the one `update_invalid` copies from. The comparison is exact:
        a reverted parameter is taken bit-for-bit out of the previous message,
        so a tolerance would only let a genuine — if tiny — update read as no
        change. A variable `other` does not carry counts as changed.
        """
        changed = {}
        for v, m in self.items():
            m2 = other.get(v) if other is not None else None
            changed[v] = not is_message(m2) or not np.array_equal(
                m.natural_parameters(), m2.natural_parameters()
            )

        return VariableData(changed)

    def project_mode(self, res: OptResult):
        return self.from_mode_covariance(res.mode, res.hess_inv, res.log_norm)

    def from_opt_state(self, state):
        """
        The Laplace projection at ``state``: the mode with the widths of the inverse
        Hessian there, and as ``log_norm`` the Laplace integral of the tilted
        distribution, whose value at the mode is ``state.value``.

        The projection has no correlations, but the integral is that of the Gaussian with
        the whole covariance. It is over the free variables: a deterministic variable
        is a function of them.
        """
        # Per-variable marginal blocks of the inverse Hessian: a full (e.g.
        # Cholesky-factorised) Hessian is inverted as one matrix so that its
        # off-diagonal coupling is accounted for; only the diagonal of each
        # block is consumed by `from_mode`.
        projection = self.from_mode_covariance(
            state.all_parameters, state.inv_hessian_blocks()
        )
        projection.log_norm = float(
            state.value
            - sum(np.sum(projection[v].logpdf(x)) for v, x in state.parameters.items())
            + 0.5 * _log_det_correlation(state.hessian)
        )
        return projection

    def from_mode_covariance(
        self,
        mode: Dict[Variable, np.ndarray],
        covar: Dict[Variable, np.ndarray],
        fun: Optional[float] = None,
    ):
        """
        Projects the mode and covariance.

        With the log value at the mode ``fun``, ``log_norm`` is the integral of a density
        without correlations and without deterministic variables (`from_opt_state`).
        """
        mode = ChainMap(mode, self.fixed_values)
        projection = MeanField(
            {
                v: self[v].from_mode(
                    mode[v],
                    covar.get(v),
                    id_=self[v].id,
                    lower_limit=self[v].lower_limit,
                    upper_limit=self[v].upper_limit,
                )
                for v in self.keys() & mode.keys()
            }
        )
        if fun is not None:
            projection.log_norm = fun - projection(mode).log_value

        return projection

    def from_weighted_nodes(
        self,
        nodes: Dict[Variable, np.ndarray],
        log_weights: np.ndarray,
        log_norm: float = 0.0,
    ) -> "MeanField":
        """
        Moment-matching projection of a weighted node set onto this mean
        field's message families.

        Each variable in ``nodes`` is projected with its own message's
        ``project`` — the exponential-family member whose expected sufficient
        statistics match the weighted nodes (a ``TransformedMessage`` maps the
        physical nodes to its base space itself; a truncated message keeps its
        limits). The log weights are shifted so every projected message has
        ``log_norm`` 0, and the returned mean field carries ``log_norm``: the
        tilted normalisation estimate Ẑ (``logsumexp`` of the weights for a
        quadrature rule). Fixed-value variables are carried over unchanged.

        Parameters
        ----------
        nodes
            Per variable, the node values, leading axis the node index.
        log_weights
            One log weight per node (shape ``(n_nodes,)``), e.g. quadrature
            log weights plus the tilted log-density.
        log_norm
            The projection's log normalisation.
        """
        log_weights = np.asarray(log_weights, dtype=float)
        n_nodes = log_weights.shape[0]
        # `project` takes the *mean* of the unshifted weights as its log_norm:
        # shift so that mean is 1.
        log_w_max = np.max(log_weights)
        shifted = (
            log_weights
            - (log_w_max + np.log(np.sum(np.exp(log_weights - log_w_max))))
            + np.log(n_nodes)
        )
        dists = {}
        for v in self.keys() & nodes.keys():
            message = self[v]
            values = np.asarray(nodes[v], dtype=float)
            weights = np.broadcast_to(
                shifted.reshape((n_nodes,) + (1,) * (values.ndim - 1)), values.shape
            )
            dists[v] = message.project(
                values, weights, id_=message.id, **message._support_kwargs
            )
        for v, value in self.fixed_values.items():
            if v in self and v not in dists:
                dists[v] = self[v]
        return MeanField(dists, log_norm=log_norm)

    def sample(self, n_samples=None):
        return VariableData({v: dist.sample(n_samples) for v, dist in self.items()})

    def kl(self, mean_field: "MeanField") -> np.ndarray:
        """
        The KL divergence between two mean fields, summed over variables:

            KL(self || mean_field) = Σᵢ KL( self[xᵢ] || mean_field[xᵢ] )

        which is exact because both mean fields factorise over variables.

        Direction contract: ``message.kl(other)`` means ``KL(message || other)``
        for every message family. ``EPHistory`` uses this sum between
        successive global mean fields as its convergence criterion.
        """
        return sum(np.sum(dist.kl(mean_field[k])) for k, dist in self.items())

    __hash__ = Factor.__hash__

    def __getstate__(self):
        # The model's state comes first in the resolution order, not the factor's.
        state = super().__getstate__()
        state.pop("_hash", None)
        return state

    def __deepcopy__(self, memo):
        # A factor copies its attributes, which do not include the messages.
        result = super().__deepcopy__(memo)
        dict.update(result, deepcopy(dict(self), memo))
        return result

    @classmethod
    def from_dist(
        cls, dist: Union[Dict[Variable, AbstractMessage], "MeanField"]
    ) -> "MeanField":
        return dist if isinstance(dist, cls) else MeanField(dist)

    def update_factor_mean_field(
        self,
        cavity_dist: "MeanField",
        last_dist: Optional["MeanField"] = None,
        delta: Delta = 1.0,
        status: Status = Status(),
        invalid_projection: str = "revert",
        kept_dist: Optional["MeanField"] = None,
    ) -> Tuple["MeanField", Status]:
        """
        The EP factor update: given ``self`` = the newly-fitted model
        distribution q* (the moment-matched projection of the tilted
        distribution), divide out the cavity to recover the factor's new
        message, damped by ``delta``:

            q_a_new = (q*)^δ · (q_a_old)^(1−δ) / (cavity)^δ

        which on natural parameters is an exponential moving average,

            η_a ← (1 − δ)·η_a + δ·(η_q* − η_cavity)

        ``delta`` may be a scalar or a per-variable ``MeanField`` of scalars
        (see ``DynamicUpdater``). At ``delta == 1`` this reduces to the
        undamped ``q* / cavity``.

        The natural-parameter subtraction is not closed in the family (it can
        produce e.g. a negative variance). If the result is invalid, the
        invalid parameters are reverted per-parameter to ``last_dist`` via
        ``update_invalid`` and the status is flagged ``BAD_PROJECTION``.
        ``invalid_projection`` can replace them instead. The status is flagged
        ``BAD_PROJECTION`` all the same, so such an update never counts as
        converged.

        ``self.log_norm`` is ``log Ẑₐ``, the log evidence of the tilted distribution.
        The returned distribution's ``log_norm`` is instead the log scale of the
        factor's message, which is what ``EPMeanField.log_evidence`` sums:

            log sₐ = log Ẑₐ − Σᵢ log ∫ qₐᵢ(xᵢ) q^{\\a}(xᵢ) dxᵢ

        It is evaluated for the message actually kept, after any damping or revert,
        so that ``sₐ qₐ`` integrates against this cavity to ``Ẑₐ``.

        Parameters
        ----------
        cavity_dist
            The cavity distribution: the product of every other factor's
            messages on this factor's variables.
        last_dist
            The factor's previous message distribution ``q_a_old`` (required
            when ``delta < 1`` and as the fallback for invalid projections).
        delta
            Damping coefficient in [0, 1]; scalar or per-variable MeanField. With 0
            the message stays as it is and the status is ``held``, so that a run does
            not take it for convergence.
        status
            Status carried through from the factor optimisation.
        invalid_projection
            What to do with the invalid parameters of the new message. ``"revert"``
            keeps those of ``last_dist``. ``"flat"`` takes a message that carries no
            information: the cavity's, with ``FLAT_PRECISION`` of its precision.
            ``"damp"`` halves ``delta`` for them until they are valid, at most
            ``MAX_DELTA_HALVINGS`` times. Parameters still invalid revert.
        kept_dist
            The part of the factor's message that this update does not refit, if
            ``self`` and ``last_dist`` include one (a batch of a stochastic run
            refits only its share). A flat message replaces only the rest.

        Returns
        -------
        The factor's new message distribution and the updated status.
        """
        if invalid_projection not in INVALID_PROJECTION_MODES:
            raise ValueError(
                f"invalid_projection must be one of {INVALID_PROJECTION_MODES}, "
                f"got {invalid_projection!r}"
            )
        success, messages, _, flag = status
        updated = False
        # Per-variable mask of whether this update *accepted* each variable's
        # projection, carried on the returned Status for the (factor, variable)
        # staleness warning. A valid projection accepts every one of its
        # variables, whether or not the message moved — landing on a fixed
        # point is not a rejection. An invalid projection accepts exactly the
        # variables `check_valid` passes, read before `update_invalid` reverts
        # the rest. None when the update never reached the projection.
        changed = None
        if not status.success and last_dist is not None:
            # The optimiser did not succeed (failed line search, bad Hessian,
            # exception): keep the previous message rather than projecting a
            # start point or a guess. The flag is the optimiser's own.
            messages += ("factor update skipped: optimisation did not succeed",)
            return (
                last_dist,
                Status(
                    success=False,
                    messages=messages,
                    updated=False,
                    flag=flag,
                    result=status.result,
                    changed=status.changed,
                ),
            )
        # Kept as it is on purpose, which is no sign of convergence
        held = any(
            np.all(d == 0)
            for d in (delta.values() if isinstance(delta, MeanField) else (delta,))
        )
        if held:
            messages += ("a factor message is held: its delta is 0",)
        try:
            with LogWarnings(
                logger=_log_projection_warnings, action="always"
            ) as caught_warnings:
                factor_dist = self._damped_quotient(cavity_dist, last_dist, delta)

            for m in caught_warnings.messages:
                messages += (f"project_mean_field warning: {m}",)

            if not factor_dist.is_valid:
                success = False
                messages += (f"model projection for {self} is invalid",)
                # Name the variables `update_invalid` reverts, with the
                # precisions that made the quotient invalid (a projected
                # marginal wider than the cavity has negative factor precision).
                valid = factor_dist.check_valid()
                reverted = [v for v, v_valid in valid.items() if not np.all(v_valid)]
                outcomes = {}
                if invalid_projection != "revert":
                    factor_dist, outcomes = self._replace_invalid(
                        factor_dist,
                        reverted,
                        cavity_dist,
                        last_dist,
                        delta,
                        invalid_projection,
                        kept_dist,
                    )
                    valid = factor_dist.check_valid()
                messages += self._reverted_variable_messages(
                    reverted, cavity_dist, outcomes
                )
                # The acceptance mask is the projection's validity, read
                # *before* the revert: a variable is accepted only if every one
                # of its parameters survived, or was replaced by a flat or
                # further damped one. `check_valid` after the revert is
                # true by construction — the reverted parameters come from a
                # valid message — so it cannot be the signal (PyAutoFit#1571).
                changed = VariableData(
                    {v: bool(np.all(v_valid)) for v, v_valid in valid.items()}
                )
                factor_dist = factor_dist.update_invalid(last_dist)
                # `updated` stays on the numerical comparison: a projection
                # whose every parameter was reverted moved nothing and counts
                # as skipped.
                moved = factor_dist.check_changed(last_dist)
                if moved.any():
                    updated = True
                    n_changed = moved.sum()
                    n_total = moved.size
                    logger.debug(
                        "meanfield with variables: %r ,"
                        "partially updated %d variables "
                        "out of %d total, %.0%%",
                        tuple(self.variables),
                        n_changed,
                        n_total,
                        n_changed / n_total,
                    )
                else:
                    messages += (
                        "factor update skipped: every parameter reverted",
                    )

                flag = StatusFlag.BAD_PROJECTION
            else:
                updated = True
                # A valid projection is accepted for every variable, moved or
                # not: reproducing a message exactly is a fixed point, not a
                # rejection.
                changed = VariableData({v: True for v in factor_dist})

            # `.keys()`: `in` on a `MeanField` does not test its variables.
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                factor_dist.log_norm = self.log_norm - sum(
                    np.sum(factor_dist[v].log_normalisation(message))
                    for v, message in cavity_dist.items()
                    if v in factor_dist.keys()
                )

        except exc.MessageException as e:
            logger.exception(e)
            factor_dist = last_dist

        return (
            factor_dist,
            Status(
                success=success,
                messages=messages,
                updated=updated,
                flag=flag,
                result=status.result,
                changed=changed,
                held=held,
            ),
        )

    def _damped_quotient(
        self, cavity_dist: "MeanField", last_dist: "MeanField", delta: Delta
    ) -> "MeanField":
        """
        This mean field divided by the cavity, damped by ``delta``.
        """
        if not isinstance(delta, MeanField):
            delta = dict.fromkeys(self.keys(), delta)
        last_dist, dists = {} if last_dist is None else last_dist, {}
        for v, message in self.items():
            last, cavity = last_dist.get(v, 1.0), cavity_dist.get(v, 1.0)
            # A message to the power zero has no finite mean, so a delta of exactly one
            # or zero must not multiply by one.
            if np.all(delta[v] == 0):
                dists[v] = last
            elif np.all(delta[v] == 1):
                dists[v] = message / cavity
            else:
                dists[v] = (
                    message ** delta[v] * last ** (1 - delta[v])
                ) / cavity ** delta[v]
        return type(self)(dists)

    def _replace_invalid(
        self,
        factor_dist: "MeanField",
        variables: Iterable[Variable],
        cavity_dist: "MeanField",
        last_dist: "MeanField",
        delta: Delta,
        mode: str,
        kept_dist: Optional["MeanField"] = None,
    ) -> Tuple["MeanField", Dict[Variable, str]]:
        """
        ``factor_dist`` with the invalid parameters of ``variables`` replaced as
        ``mode`` (``"flat"`` or ``"damp"``) asks, and what became of each variable.

        Only invalid parameters are replaced, so the valid elements of an array
        message keep their update. Those that no replacement makes valid are left for
        the caller to revert.
        """
        dists, outcomes = dict(factor_dist), {}
        for v in variables:
            outcomes[v] = (
                "previous message kept, as this message cannot be made flat"
                if mode == "flat"
                else f"previous message kept after {MAX_DELTA_HALVINGS} halvings of delta"
            )
            tilted, cavity = MeanField({v: self[v]}), cavity_dist.get(v)
            if not is_message(cavity):
                continue
            message = dists[v]
            n_attempts = 1 if mode == "flat" else MAX_DELTA_HALVINGS
            for n in range(1, n_attempts + 1):
                try:
                    with np.errstate(all="ignore"):
                        if mode == "flat":
                            new = cavity ** FLAT_PRECISION
                            if kept_dist is not None:
                                new = new * kept_dist[v]
                            outcome = "replaced by a flat message"
                        else:
                            delta_v = delta[v] if isinstance(delta, MeanField) else delta
                            delta_v = delta_v * 0.5 ** n
                            new = tilted._damped_quotient(
                                MeanField({v: cavity}),
                                MeanField({v: last_dist[v]}),
                                delta_v,
                            )[v]
                            outcome = f"damped to delta={delta_v:.3g}"
                        message = message.update_invalid(new)
                        is_valid = np.all(message.check_valid())
                except (
                    exc.MessageException,
                    ArithmeticError,
                    NotImplementedError,
                    TypeError,
                    ValueError,
                ) as e:
                    logger.debug("no %s message for %s: %s", mode, v.name, e)
                    break
                if is_valid:
                    outcomes[v] = outcome
                    break
            dists[v] = message

        return (
            type(factor_dist)(
                dists, plates=factor_dist.plates, log_norm=factor_dist.log_norm
            ),
            outcomes,
        )

    def _reverted_variable_messages(
        self,
        variables: Iterable[Variable],
        cavity_dist: "MeanField",
        outcomes: Optional[Dict[Variable, str]] = None,
    ) -> Tuple[str, ...]:
        """
        One status message per variable whose projected factor message was
        invalid, quoting the projected and cavity precisions where both are
        messages with a variance. ``outcomes`` says what became of a variable that
        was not simply reverted to its previous message.
        """
        outcomes = outcomes or {}
        out = []
        for v in variables:
            m, c = self.get(v), cavity_dist.get(v)
            detail = ""
            if is_message(m) and is_message(c):
                try:
                    with np.errstate(divide="ignore"):
                        pq = float(np.min(1 / np.asanyarray(m.variance, dtype=float)))
                        pc = float(np.max(1 / np.asanyarray(c.variance, dtype=float)))
                    detail = f": precision(q*)={pq:.4g}, precision(cavity)={pc:.4g}"
                except (AttributeError, NotImplementedError, TypeError):
                    pass
            out.append(
                f"model projection for {v.name} is invalid, "
                f"{outcomes.get(v, 'previous message kept')}{detail}"
            )
        return tuple(out)


class FactorApproximation(AbstractNode):
    """
    This class represents the 'tilted distribution' in EP,

    When approximating a model distribution of the form,

    m(x) = ∏ₐ fₐ(xₐ)

    we can define an approximating distribution as the product of
    factor distributions,

    q(x) = ∏ₐ qₐ(xₐ)

    the 'cavity distribution' q⁻ᵃ for a factor can be viewed as a
    prior distribution for the factor,

    q⁻ᵃ(xₐ) = ∏_{ᵦ ≠ a} qᵦ(xᵦ)

    so the model can be approximated by the 'tilted distribution'

    q⁺ᵃ(xₐ) = fₐ(xₐ) q⁻ᵃ(xₐ)

    Parameters
    ----------
    factor: Factor
        fₐ(xₐ)
    cavity_dist: MeanField
        q⁻ᵃ(xₐ)
    factor_dist: MeanField
        qₐ(xₐ)
    model_dist: MeanField
        q(xₐ)

    Methods
    -------
    __call__(values={xₐ: x₀})
        returns q⁺ᵃ(x₀)

    func_jacobian(values={xₐ: x₀}, variables=(xₐ,))
        returns q⁺ᵃ(x₀), {xₐ: dq⁺ᵃ(x₀)/dxₐ}

    project_mean_field(mean_field, delta=1., status=Status())
        for qᶠ = mean_field, finds qᶠₐ such that qᶠₐ * q⁻ᵃ = qᶠ
        delta controls how much to change from the previous factor
        distribution qₐ, so qʳₐ = (qᶠₐ)ᵟ * (qₐ)¹⁻ᵟ

        returns qʳₐ, status
    """

    def __init__(
        self,
        factor: Factor,
        cavity_dist: MeanField,
        factor_dist: MeanField,
        model_dist: MeanField,
    ):
        # Have to seperate FactorApproximation into two classes
        # in order to be able to redefine __new__
        self.factor = factor
        self.cavity_dist = MeanField.from_dist(cavity_dist)
        self.factor_dist = MeanField.from_dist(factor_dist)
        self.model_dist = MeanField.from_dist(model_dist)

        self.fixed_values = self.factor_dist.fixed_values

        super().__init__(**factor._kwargs)

    @property
    def variables(self):
        return self.factor.variables

    @property
    def deterministic_variables(self):
        return self.factor.deterministic_variables

    @property
    def all_variables(self):
        return self.factor.all_variables

    @property
    def mean_field(self):
        return self.model_dist

    @property
    def name(self):
        return f"FactorApproximation({self.factor.name})"

    @property
    def deterministic_dist(self):
        """
        the `MeanField` approximation of the deterministic variables
        """
        return MeanField({v: self.cavity_dist[v] for v in self.deterministic_variables})

    def __call__(self, values: Dict[Variable, np.ndarray],) -> FactorValue:
        variable_dict = {**self.fixed_values, **values}
        fval = self.factor(variable_dict)
        log_meanfield = self.cavity_dist({**variable_dict, **fval.deterministic_values})
        return np.sum(fval) + np.sum(log_meanfield)

    def func_jacobian(
        self, values: Dict[Variable, np.ndarray]
    ) -> Tuple[FactorValue, AbstractJacobian]:
        raise NotImplementedError()

    def func_gradient(
        self, values: Dict[Variable, np.ndarray],
    ) -> Tuple[FactorValue, VariableData]:
        variable_dict = {**self.fixed_values, **values}
        fval, fjac = self.factor.func_jacobian(variable_dict)

        variable_dict.update(fval.deterministic_values)
        log_cavity, grad_cavity = self.cavity_dist.logpdf_gradient(
            {**variable_dict, **fval.deterministic_values}
        )

        logl = np.sum(fval) + np.sum(log_cavity)

        # Only the cavity gradient of the factor's deterministic variables is a
        # cotangent of one of its outputs and so belongs in the VJP seed; the
        # cavity gradient of the free variables is added after the pull-back.
        deterministic_grad = VariableData(
            {
                v: grad_cavity[v]
                for v in self.deterministic_variables
                if v in grad_cavity
            }
        )
        grad = fjac.grad(deterministic_grad)
        for v, g in grad_cavity.items():
            if v not in deterministic_grad:
                grad[v] = grad.get(v, 0) + g

        return logl, grad

    def project_mean_field(
        self,
        model_dist: MeanField,
        delta: Delta = 1.0,
        status: Status = Status(),
        invalid_projection: str = "revert",
    ) -> Tuple["FactorApproximation", Status]:
        factor_dist, status = model_dist.update_factor_mean_field(
            self.cavity_dist,
            last_dist=self.factor_dist,
            delta=delta,
            status=status,
            invalid_projection=invalid_projection,
        )
        new_approx = FactorApproximation(
            self.factor,
            self.cavity_dist,
            factor_dist=factor_dist,
            model_dist=model_dist,
        )
        return new_approx, status

    project = project_mean_field

    def __repr__(self):
        # TODO make this nicer
        return f"{type(self).__name__}({self.factor}, ...)"
