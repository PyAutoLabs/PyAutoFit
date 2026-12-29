"""
The storage behind ``EPMeanField``: every factor's messages, versioned.

An EP run makes one new ``EPMeanField`` per factor update, and ``EPHistory``
keeps them all. Successive versions differ in one factor's messages, so they
share the rest of their structure (``PersistentVector``) instead of copying it,
and quantities that are sums over the graph (the evidence, the KL divergence
between two versions) are brought up to date from the terms that differ
(PyAutoFit#1823). The messages on a variable shared by very many factors are
summed in a tree (``MessageSums``), so that the product of all but one is a few
additions too. No version is ever modified: an update in place would alias
the versions the history holds, whose KL divergence would then be zero.
"""
from collections.abc import Mapping
from functools import reduce
from operator import add
from typing import (
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from autofit.graphical.mean_field import MeanField, is_message
from autofit.messages.abstract import AbstractMessage
from autofit.messages.fixed import FixedMessage

_BITS = 5
_WIDTH = 1 << _BITS

#: A variable with more messages than this has them summed in a tree (`MessageSums`).
#: The product of up to this many is worked out message by message.
MAX_DIRECT_MESSAGES = 100
_SUM_WIDTH = 8


class PersistentVector:
    """
    An immutable sequence of fixed length, held as a tree of tuples of up to 32
    items. ``set`` returns a new vector which shares every other branch, and
    ``diff`` skips the branches two vectors share, so both are O(log n).
    """

    __slots__ = ("_root", "_shift", "_length")

    def __init__(self, items: Iterable):
        nodes = tuple(items)
        self._length = len(nodes)
        self._shift = 0
        while len(nodes) > _WIDTH:
            nodes = tuple(
                nodes[i: i + _WIDTH] for i in range(0, len(nodes), _WIDTH)
            )
            self._shift += _BITS
        self._root = nodes

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int):
        node = self._root
        for shift in range(self._shift, 0, -_BITS):
            node = node[(index >> shift) & (_WIDTH - 1)]
        return node[index & (_WIDTH - 1)]

    def __iter__(self) -> Iterator:
        def items(node, shift):
            if shift:
                for child in node:
                    yield from items(child, shift - _BITS)
            else:
                yield from node

        return items(self._root, self._shift)

    def set(self, index: int, value) -> "PersistentVector":
        def replaced(node, shift):
            i = (index >> shift) & (_WIDTH - 1)
            child = replaced(node[i], shift - _BITS) if shift else value
            return node[:i] + (child,) + node[i + 1:]

        new = object.__new__(type(self))
        new._root = replaced(self._root, self._shift)
        new._shift = self._shift
        new._length = self._length
        return new

    def diff(self, other: "PersistentVector") -> Iterator[int]:
        """
        The indices at which two vectors of one length hold different objects.
        """

        def indices(a, b, shift, start):
            if a is b:
                return
            for i, (x, y) in enumerate(zip(a, b)):
                if x is not y:
                    if shift:
                        yield from indices(x, y, shift - _BITS, start + (i << shift))
                    else:
                        yield start + i

        return indices(self._root, other._root, self._shift, 0)


class SumTree:
    """
    An immutable sequence of arrays and their sum, held as a tree of the sums of up to
    8 items. ``set`` returns a new tree which shares every other branch, and
    ``total_without`` adds up the branches that do not hold the index, so both are
    O(log n).

    Nothing is ever subtracted: a message far more precise than all the others together
    does not take their digits with it, and no error builds up over the updates.
    """

    __slots__ = ("_levels", "_length", "total")

    def __init__(self, items: Iterable):
        # The items in groups of 8, then the sums of those in groups of 8, and so on
        groups = self._grouped(tuple(items))
        self._length = sum(map(len, groups))
        self._levels = [PersistentVector(groups)]
        while len(groups) > 1:
            groups = self._grouped(tuple(self._sum(group) for group in groups))
            self._levels.append(PersistentVector(groups))
        self.total = self._sum(groups[0])

    @staticmethod
    def _grouped(items: tuple) -> tuple:
        return tuple(
            items[i: i + _SUM_WIDTH] for i in range(0, len(items), _SUM_WIDTH)
        )

    @staticmethod
    def _sum(items):
        return reduce(add, items)

    def __len__(self) -> int:
        return self._length

    def set(self, index: int, value) -> "SumTree":
        new = object.__new__(type(self))
        new._length = self._length
        new._levels = []
        for level in self._levels:
            index, i = divmod(index, _SUM_WIDTH)
            group = level[index]
            group = group[:i] + (value,) + group[i + 1:]
            new._levels.append(level.set(index, group))
            value = self._sum(group)
        new.total = value
        return new

    def total_without(self, index: int):
        """
        The sum of all the items but one, of at least two.
        """
        others = []
        for level in self._levels:
            index, i = divmod(index, _SUM_WIDTH)
            group = level[index]
            others.extend(group[:i] + group[i + 1:])
        return self._sum(others)


class MessageSums(NamedTuple):
    """
    What the products of the messages on one variable are made from: the sum of their
    natural parameters, and that of their log normalisations.
    """

    kind: Tuple
    natural_parameters: SumTree
    log_normalisations: SumTree

    @staticmethod
    def kind_of(message) -> Optional[Tuple]:
        """
        What messages have to have in common for their product to follow from the sum of
        their natural parameters. None for one whose product does not.
        """
        if not is_message(message) or isinstance(message, FixedMessage):
            return None
        return (
            type(message),
            type(getattr(message, "base_message", message)),
            tuple(message._support_kwargs.items()),
            np.shape(message.natural_parameters()),
        )

    @staticmethod
    def _terms(message):
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            return (
                np.asarray(message.natural_parameters()),
                message.log_base_measure - message.log_partition(),
            )

    @classmethod
    def of(cls, messages) -> Optional["MessageSums"]:
        """
        The sums for messages of one kind; None for others.
        """
        kind = cls.kind_of(messages[0])
        if kind is None or any(cls.kind_of(m) != kind for m in messages[1:]):
            return None
        natural_parameters, log_normalisations = zip(*map(cls._terms, messages))
        return cls(kind, SumTree(natural_parameters), SumTree(log_normalisations))

    def set(self, index: int, message) -> Optional["MessageSums"]:
        """
        The sums with another message at one index; None if it is of another kind.
        """
        if self.kind_of(message) != self.kind:
            return None
        natural_parameters, log_normalisation = self._terms(message)
        return MessageSums(
            self.kind,
            self.natural_parameters.set(index, natural_parameters),
            self.log_normalisations.set(index, log_normalisation),
        )


class FactorLayout:
    def __init__(self, factor_mean_field: Mapping, variables: Tuple):
        """
        Where everything is: the position of each factor, and the factors that hold
        a message on each variable, in factor order.

        Factors are looked up by equality, as the declarative ``graph`` rebuilds its
        ``PriorFactor`` objects each time it is asked for.

        Parameters
        ----------
        factor_mean_field
            The messages of each factor. The variables of each are read from its mean
            field, which may lack some of the factor's own.
        variables
            Every variable of the graph, in the order of its mean field.
        """
        self.factors = tuple(factor_mean_field)
        self.positions = {factor: i for i, factor in enumerate(self.factors)}
        variable_factors: Dict = {}
        for i, mean_field in enumerate(factor_mean_field.values()):
            for variable in mean_field.keys():
                variable_factors.setdefault(variable, []).append(i)
        self.variable_factors = variable_factors
        self.min_message_count = min(
            (len(variable_factors.get(v, ())) for v in variables), default=0
        )

        # The variables with a tree of their messages: its position among the trees,
        # and that of each factor's message in it.
        self.hubs = {
            variable: (hub, {factor: i for i, factor in enumerate(factors)})
            for hub, (variable, factors) in enumerate(
                item
                for item in variable_factors.items()
                if len(item[1]) > MAX_DIRECT_MESSAGES
            )
        }

        self.variables = variables
        self.variable_positions = {v: i for i, v in enumerate(variables)}
        # Whether every variable of the graph, and no other, has a message.
        self.is_complete = self.variable_positions.keys() == variable_factors.keys()

        self.evidence = LogEvidence()
        # The last set of evidence terms warned about, by `EPMeanField._warn_nonfinite`
        self.reported_nonfinite: Optional[FrozenSet] = None

    def __getstate__(self):
        # The warnings of another process are not shown in this one
        return {**self.__dict__, "reported_nonfinite": None}

    def has_variables_of(self, other: "FactorLayout") -> bool:
        """
        Whether positions mean the same variables in both layouts.
        """
        return self.variables is other.variables or self.variables == other.variables


class FactorMessages(Mapping):
    def __init__(self, factor_mean_field: Mapping, variables: Iterable):
        """
        An immutable mapping from each factor to its ``MeanField``. ``replaced`` gives
        the mapping with another mean field for one factor, sharing all the rest.

        The marginal (the product of a variable's messages) and log evidence of each
        variable are computed when first asked for and passed on by ``replaced``, which
        only marks those of the replaced factor's variables out of date.
        """
        self.layout = FactorLayout(factor_mean_field, tuple(variables))
        self.mean_fields = PersistentVector(factor_mean_field.values())
        # (values by variable position, positions that are out of date)
        self._marginals: Tuple[Optional[PersistentVector], FrozenSet[int]] = (
            None,
            frozenset(),
        )
        self._evidences = self._marginals
        self._log_evidence = None
        # By hub: its `MessageSums`, None when they do not apply, or 0 if not asked for
        self._sums = PersistentVector([0] * len(self.layout.hubs))

    def __getitem__(self, factor) -> MeanField:
        return self.mean_fields[self.layout.positions[factor]]

    def __iter__(self):
        return iter(self.layout.factors)

    def __len__(self):
        return len(self.layout.factors)

    def __contains__(self, factor):
        return factor in self.layout.positions

    def items(self):
        return zip(self.layout.factors, self.mean_fields)

    def values(self):
        return iter(self.mean_fields)

    def copy(self) -> Dict:
        return dict(self.items())

    def __getstate__(self):
        return {**self.__dict__, "_log_evidence": None}

    def replaced(self, factor, mean_field: MeanField) -> "FactorMessages":
        """
        These messages with ``mean_field`` for ``factor``.

        Passing the mean field already held marks its variables out of date, which is
        needed after its messages were changed in place.
        """
        position = self.layout.positions.get(factor)
        if (
            position is None
            or self.mean_fields[position].keys() != mean_field.keys()
        ):
            factor_mean_field = self.copy()
            factor_mean_field[factor] = mean_field
            return type(self)(factor_mean_field, self.layout.variables)

        new = object.__new__(type(self))
        new.layout = self.layout
        new.mean_fields = self.mean_fields.set(position, mean_field)
        positions = self.layout.variable_positions
        stale = frozenset(positions[v] for v in mean_field.keys() if v in positions)
        for name in ("_marginals", "_evidences"):
            values, already_stale = getattr(self, name)
            if values is not None:
                already_stale = already_stale | stale
            setattr(new, name, (values, already_stale))
        new._log_evidence = None
        new._sums = self._sums
        if self.layout.hubs:
            for variable, message in mean_field.items():
                hub, indices = self.layout.hubs.get(variable, (None, None))
                sums = self._sums[hub] if hub is not None else None
                if sums:
                    sums = sums.set(indices[position], message)
                    new._sums = new._sums.set(hub, sums)
        return new

    def _sums_of(self, variable) -> Tuple[Optional[MessageSums], Dict[int, int]]:
        """
        The sums over the messages on one variable, and the index in them of each
        factor's; None for the sums of a variable with few messages, or with messages of
        different kinds.
        """
        if variable not in self.layout.hubs:
            return None, {}
        hub, indices = self.layout.hubs[variable]
        sums = self._sums[hub]
        if sums == 0:
            sums = MessageSums.of(self.messages(variable))
            self._sums = self._sums.set(hub, sums)
        return sums, indices

    def messages(self, variable) -> list:
        """
        The messages on one variable, in factor order.
        """
        return [
            self.mean_fields[i][variable]
            for i in self.layout.variable_factors.get(variable, ())
        ]

    def product(self, variable, excluded=None):
        """
        The product of the messages on one variable, less that of the ``excluded``
        factor; 1.0 if there are none. Up to `MAX_DIRECT_MESSAGES` of them are multiplied
        in factor order. More are summed in a tree, in another order, so the last digits
        differ from those of ``direct_product``.
        """
        sums, indices = self._sums_of(variable)
        if sums is None:
            return self.direct_product(variable, excluded=excluded)

        excluded = None if excluded is None else self.layout.positions[excluded]
        if excluded in indices:
            total = sums.natural_parameters.total_without(indices[excluded])
        else:
            total = sums.natural_parameters.total
        # The product takes the id and the limits of the first message
        first = next(i for i in self.layout.variable_factors[variable] if i != excluded)
        message = self.mean_fields[first][variable]
        return message.from_natural_parameters(
            total, id_=message.id, **message._support_kwargs
        )

    def direct_product(self, variable, excluded=None):
        """
        The product of the messages on one variable, multiplied in factor order, less
        that of the ``excluded`` factor; 1.0 if there are none.
        """
        excluded = None if excluded is None else self.layout.positions[excluded]
        result = 1.0
        for i in self.layout.variable_factors.get(variable, ()):
            if i != excluded:
                result = result * self.mean_fields[i][variable]
        return result

    def _brought_up_to_date(self, state, calculate: Callable):
        values, stale = state
        variables = self.layout.variables
        if values is None:
            values = PersistentVector([calculate(v) for v in variables])
        else:
            for position in stale:
                values = values.set(position, calculate(variables[position]))
        return values, frozenset()

    @property
    def marginals(self) -> PersistentVector:
        """
        The product of each variable's messages, by variable position.
        """
        self._marginals = self._brought_up_to_date(self._marginals, self.product)
        return self._marginals[0]

    @property
    def variable_evidences(self) -> PersistentVector:
        """
        The log evidence ``log Zᵢ`` of each variable, by variable position.
        """

        def evidence(variable):
            sums, _ = self._sums_of(variable)
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                if sums is not None:
                    # `AbstractMessage.log_normalisation` of all the messages
                    product = self.product(variable)
                    return np.sum(
                        sums.log_normalisations.total
                        - (product.log_base_measure - product.log_partition())
                    )
                return np.sum(
                    AbstractMessage.log_normalisation(*self.messages(variable))
                )

        self._evidences = self._brought_up_to_date(self._evidences, evidence)
        return self._evidences[0]

    def log_evidence(
        self, on_nonfinite: Optional[Callable[["NonfiniteTerms"], None]] = None
    ) -> Optional[float]:
        """
        The log evidence, from the terms that changed since it was last computed for a
        version of these messages. NaN when a term is not finite. None when it is not a
        sum of doubles, or overflows, in which case ``EPMeanField.log_evidence`` has to
        be used.

        ``on_nonfinite`` is called with the terms that are not finite, if there are any,
        when the evidence of this version is first computed.
        """
        if self._log_evidence is None and self.layout.is_complete:
            self._log_evidence, nonfinite = self.layout.evidence(self)
            if nonfinite and on_nonfinite:
                on_nonfinite(nonfinite)
        return self._log_evidence


class RunningSum:
    """
    ``sum`` over the terms of a sequence of which few change between calls.

    The terms are added in order, one by one, so the result is that of ``sum`` to the
    last bit; what is saved is their computation. The versions of an approximation share
    one, so it must not be used by several threads at a time.
    """

    def __init__(self):
        self._vectors = None
        self._terms = None
        # The indices of the terms that are not finite: NaN, and positive or negative
        # infinity, kept apart as every factor may have a NaN one.
        self.nan = {}
        self.infinite: Dict[int, float] = {}

    def __getstate__(self):
        return {"_vectors": None, "_terms": None, "nan": {}, "infinite": {}}

    def __call__(
        self, vectors: Tuple[PersistentVector, ...], term: Callable
    ) -> Optional[float]:
        """
        The sum of ``term(*items)`` over the items the vectors hold at each index, or
        None if a term is not a double.
        """
        last, self._vectors = self._vectors, None
        if last is None or [*map(len, last)] != [*map(len, vectors)]:
            changed = range(len(vectors[0]))
            self._terms = np.zeros(len(vectors[0]))
            self.nan, self.infinite = {}, {}
        else:
            changed = {i for v0, v1 in zip(last, vectors) for i in v0.diff(v1)}

        for i in changed:
            value = term(*(vector[i] for vector in vectors))
            if not isinstance(value, float):
                # E.g. a `FactorValue`, which a Laplace fit's `log_norm` is.
                value = None if value is None else np.asarray(value)
                if value is None or value.shape or value.dtype != np.float64:
                    return None
            self._terms[i] = value
            self.nan.pop(i, None)
            self.infinite.pop(i, None)
            if not np.isfinite(value):
                (self.nan if np.isnan(value) else self.infinite)[i] = value

        # Only now, so that an exception from a term means a fresh start.
        self._vectors = vectors
        if not len(self._terms):
            return 0
        with np.errstate(invalid="ignore", over="ignore"):
            # `accumulate` adds in order, `np.sum` does not.
            return 0.0 + np.add.accumulate(self._terms)[-1]


class LogEvidence:
    """
    ``EPMeanField.log_evidence`` for successive versions of one set of messages.
    """

    def __init__(self):
        self._factors = RunningSum()
        self._variables = RunningSum()

    def __call__(
        self, factor_messages: FactorMessages
    ) -> Tuple[Optional[float], Optional["NonfiniteTerms"]]:
        """
        The log evidence, as `FactorMessages.log_evidence` describes it, and its terms
        that are not finite, if any.
        """
        factor_sum = self._factors(
            (factor_messages.mean_fields,),
            lambda mean_field: np.sum(mean_field.log_norm),
        )
        variable_sum = self._variables(
            (factor_messages.variable_evidences,), lambda evidence: evidence
        )
        if factor_sum is None or variable_sum is None:
            return None, None
        # Any term that is not finite makes the total so.
        total = factor_sum + variable_sum
        if np.isfinite(total):
            return total, None
        nonfinite = NonfiniteTerms(factor_messages, self._variables, self._factors)
        return (float("nan"), nonfinite) if nonfinite else (None, None)


class NonfiniteTerms:
    def __init__(
        self, factor_messages: FactorMessages, variables: RunningSum, factors: RunningSum
    ):
        """
        The terms of the log evidence of one version that are not finite. Valid until
        the evidence of another version is computed.
        """
        self._layout = factor_messages.layout
        self._variables = variables
        self._factors = factors

    def __bool__(self):
        return any(
            terms
            for sum_ in (self._variables, self._factors)
            for terms in (sum_.nan, sum_.infinite)
        )

    @property
    def has_nan_factor(self) -> bool:
        return bool(self._factors.nan)

    @property
    def others(self) -> Dict:
        """
        ``{term: value}`` for each but the factors with a NaN term, of which there may
        be as many as there are factors.
        """
        variables, factors = self._layout.variables, self._layout.factors
        return {
            **{variables[i]: value for i, value in self._variables.nan.items()},
            **{variables[i]: value for i, value in self._variables.infinite.items()},
            **{factors[i]: value for i, value in self._factors.infinite.items()},
        }

    @property
    def terms(self) -> Dict:
        """
        ``{term: value}`` for all of them.
        """
        factors = self._layout.factors
        return {
            **self.others,
            **{factors[i]: value for i, value in self._factors.nan.items()},
        }


class ChangedEvidenceTerms:
    """
    The terms of the log evidence that changed between two versions, for a reader that
    follows a run.
    """

    def __init__(self):
        self._last = None

    def __call__(self, factor_messages: FactorMessages) -> Tuple[Dict, Dict]:
        """
        ``{variable: log Zᵢ}`` and ``{factor: log_norm}``, in the order of the graph, for
        the terms that may differ from those of the last call: all in the first.
        """
        # Taken back at the end: after an error the next call gives all terms
        last, self._last = self._last, None
        layout = factor_messages.layout
        evidences = factor_messages.variable_evidences
        mean_fields = factor_messages.mean_fields
        if last is None or last.layout is not layout:
            changed = range(len(evidences)), range(len(mean_fields))
        else:
            changed = (
                evidences.diff(last.variable_evidences),
                mean_fields.diff(last.mean_fields),
            )
        terms = (
            {layout.variables[i]: evidences[i] for i in changed[0]},
            {layout.factors[i]: np.sum(mean_fields[i].log_norm) for i in changed[1]},
        )
        self._last = factor_messages
        return terms


class MeanFieldKL:
    """
    The KL divergence between the mean fields of two ``EPMeanField`` versions, equal to
    ``current.mean_field.kl(previous.mean_field)``.

    Terms are kept between calls, so a call costs the variables at which either version
    differs from that of the last call. Each reader of a run (its history, its
    diagnostics) should keep one of its own, as it compares versions a fixed number of
    updates apart.
    """

    def __init__(self):
        self._sum = RunningSum()

    def __call__(self, current, previous):
        a = getattr(current, "_factor_mean_field", None)
        b = getattr(previous, "_factor_mean_field", None)
        if (
            isinstance(a, FactorMessages)
            and isinstance(b, FactorMessages)
            and a.layout.has_variables_of(b.layout)
            and a.layout.is_complete
            and b.layout.is_complete
        ):
            result = self._sum(
                (a.marginals, b.marginals),
                lambda m1, m2: np.sum(m1.kl(m2)) if is_message(m1) else None,
            )
            if result is not None:
                return result
        return current.mean_field.kl(previous.mean_field)
