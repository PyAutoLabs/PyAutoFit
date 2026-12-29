import logging
import weakref
from typing import Callable, Dict, Tuple, Optional, List

import numpy as np

from autonerves import cached_property
from autofit.graphical.factor_graphs.factor import Factor
from autofit.graphical.factor_graphs.graph import FactorGraph
from autofit.graphical.mean_field import MeanField, FactorApproximation, is_message
from autofit.graphical.utils import Status
from autofit.mapper.variable import Variable, Plate, VariableData
from autofit.messages.abstract import AbstractMessage
from .factor_messages import ChangedEvidenceTerms, FactorMessages, NonfiniteTerms

logger = logging.getLogger(__name__)

#: Non-finite evidence terms already reported by ``EPMeanField.log_evidence``,
#: keyed weakly on the factor graph (one fit = one graph, shared by every mean
#: field the EP updates build over it) with the set of reported
#: ``(label, kind)`` sets as the value — so each is logged once per fit rather
#: than on every EP update, and nothing is kept alive once the fit's graph is
#: gone (PyAutoFit#1713).
_reported_nonfinite = weakref.WeakKeyDictionary()

#: Why an evidence term is non-finite, for the warning and ``ep_diagnostics.results``.
_NONFINITE_EVIDENCE_CAUSES = (
    "Either a factor's search estimates no evidence (an MCMC search; use a nested "
    "sampler on every factor to compare models), or a message's log-partition is "
    "non-finite in floating point (e.g. a truncated message whose mass inside its "
    "support underflows)."
)


class EPMeanField(FactorGraph):
    """
    this class encode the EP mean-field approximation to a factor graph


    Attributes
    ----------
    factor_graph: FactorGraph
        the base factor graph being approximated

    factor_mean_field: Dict[Factor, MeanField]
        the mean-field approximation for each factor in the factor graph

    mean_field: MeanField
        the mean-field approximation of the full factor graph
        i.e. the product of the factor mean-field approximations

    variables: Set[Variable]
        the variables of the approximation

    deterministic_variables: Set[Variable]
        the deterministic variables

    log_evidence: float
        the approximate log evidence of the approximation

    is_valid: bool
        returns whether the factor mean-field approximations are all valid

    Methods
    -------
    from_approx_dists(factor_graph, approx_dists)
        create a EPMeanField object from the passed factor_graph
        using approx_dists to initialise the factor mean-field approximations

    factor_approximation(factor)
        create the FactorApproximation for the factor

    project_factor_approx(factor_approximation)
        given the passed FactorApproximation, return a new `EPMeanField`
        object encoding the updated mean-field approximation
    """

    def __init__(
            self, factor_graph: FactorGraph, factor_mean_field: Dict[Factor, MeanField]
    ):
        self._factor_graph = factor_graph
        self._adopt_graph(factor_graph)

        # Versions made by an update share their messages and the index of them.
        if not isinstance(factor_mean_field, FactorMessages):
            factor_mean_field = FactorMessages(factor_mean_field, self.all_variables)
        self._factor_mean_field = factor_mean_field

    def _adopt_graph(self, factor_graph: FactorGraph):
        """
        Take the structure of the graph being approximated, rather than work it out
        again from its factors for every version of the approximation.
        """
        for name in (
            "_name",
            "_factors",
            "_factor_all_variables",
            "_call_sequence",
            "_plates",
            "_kwargs",
            "_factor_out",
        ):
            setattr(self, name, getattr(factor_graph, name))
        self.id = next(self._id)

    @property 
    def parameters(self):
        return {
            'factor_graph': self._factor_graph, 
            'factor_mean_field': self._factor_mean_field
        }

    def copy(self):
        return type(self)(**{k: val.copy() for k, val in self.parameters.items()})

    def subset(self, plates_index: Dict[Plate, List[int]]) -> "EPMeanFieldSubset":
        """Given a dictionary of Plates with a subset of indexes 
        returns the EPMeanFieldSubset that corresponds to the subset of indexes.
        """
        factor_subset_factor = {}
        factor_mean_field_subset = {}
        factor_mean_field_rescale = {}
        for factor, mean_field in self.factor_mean_field.items():
            plate_sizes = VariableData.plate_sizes(mean_field)
            factor_subset_factor[factor] = subset_factor = factor.subset(
                plates_index, plate_sizes
            )

            mean_field_subset = mean_field.subset(plates_index=plates_index)
            factor_mean_field_subset[subset_factor] = mean_field_subset
            mean_field_size = VariableData.prod(plate_sizes)
            subset_size = VariableData.prod(VariableData.plate_sizes(mean_field_subset))
            scale_factor = subset_size / mean_field_size
            factor_mean_field_rescale[subset_factor] = VariableData({
                v: scale_factor * mean_field[v].size / message.size
                for v, message in mean_field_subset.items()
            })

        subset_factor_graph = FactorGraph(factor_subset_factor.values())
        return EPMeanFieldSubset(
            subset_factor_graph,
            factor_mean_field_subset,
            factor_mean_field_rescale,
            factor_subset_factor,
            self,
            plates_index,
        )

    __getitem__ = subset

    def __setitem__(self, index, subset_approx):
        subset_fac_meanfield = subset_approx.factor_mean_field 
        for factor, subset_fac  in subset_approx._factor_subset_factor.items():
            new_dist = subset_fac_meanfield[subset_fac]
            self.update_factor_mean_field(factor, new_dist, index)

    def update(self, subset_approx):
        self[subset_approx.plates_index] = subset_approx
        return self 

    def merge(self, index, subset_approx):
        factor_mean_field = self.factor_mean_field
        subset_fac_mean_field = subset_approx.factor_mean_field 
        for factor, subset_fac  in subset_approx._factor_subset_factor.items():
            new_dist = subset_fac_mean_field[subset_fac]
            old_dist = factor_mean_field[factor] 
            factor_mean_field[factor] = old_dist.merge(index, new_dist)

        return type(self)(
            self.factor_graph, 
            factor_mean_field, 
        )

    def update_factor_mean_field(
            self,
            factor: Factor,
            new_dist: MeanField,
            index: Optional[Dict[Plate, List[int]]] = None, 
    ):
        """
        Replace a factor's mean field in this object, or the plates of it at `index`.

        The latter writes into the messages themselves, which any version made from
        this one by an update of another factor shares. The cavities of such a version do
        not see it for a variable with more than `MAX_DIRECT_MESSAGES` messages, as it
        keeps their sums.
        """
        if index:
            factor_dist = self._factor_mean_field[factor]
            factor_dist[index] = new_dist
            factor_dist.__dict__.pop("fixed_values", None)
            new_dist = factor_dist

        self._factor_mean_field = self._factor_mean_field.replaced(factor, new_dist)
        self.__dict__.pop("fixed_values", None)

    @property
    def name(self):
        return f"EP_{self.factor_graph.name}"

    @cached_property
    def fixed_values(self):
        return {
            k: v for mf in self._factor_mean_field.values() 
            for k, v in mf.fixed_values.items()
        }

    @property
    def all_variables(self):
        return self.factor_graph.all_variables

    @property
    def variables(self):
        return self.factor_graph.variables

    @property
    def deterministic_variables(self):
        return self.factor_graph.deterministic_variables

    @property
    def factor_mean_field(self) -> Dict[Factor, MeanField]:
        return self._factor_mean_field.copy()

    @property
    def factor_graph(self) -> FactorGraph:
        return self._factor_graph

    @classmethod
    def from_approx_dists(
            cls,
            factor_graph: FactorGraph,
            approx_dists: Dict[Variable, AbstractMessage],
    ) -> "EPMeanField":
        factor_mean_field = {
            factor: MeanField({v: approx_dists[v].copy() for v in factor.all_variables})
            for factor in factor_graph.factors
        }

        return cls(factor_graph, factor_mean_field)

    from_kws = from_approx_dists

    def factor_approximation(self, factor: Factor) -> FactorApproximation:
        """
        Create an approximation for one factor.

        This comprises:
        - The factor
        - The factor's variable distributions
        - The cavity distribution, which is the product of the distributions
          for each variable for all other factors
        - The model distribution, which is the product of the distributions
          for each variable for all factors

        Parameters
        ----------
        factor
            Some factor

        Returns
        -------
        An object comprising distributions with a specific distribution excluding
        that factor
        """
        factor_dist = self._factor_mean_field[factor]
        cavity_dist = self._cavity_dist(factor, factor_dist)
        model_dist = factor_dist.prod(cavity_dist, default=factor)

        return FactorApproximation(factor, cavity_dist, factor_dist, model_dist)

    get_factor_approx = factor_approximation

    def _cavity_dist(self, factor: Factor, factor_dist: MeanField) -> MeanField:
        """
        The product of every other factor's messages on the variables of `factor`,
        without those variables on which no other factor has a message.
        """
        products = (
            (v, self._factor_mean_field.product(v, excluded=factor))
            for v in factor_dist.all_variables
        )
        return MeanField({v: m for v, m in products if is_message(m)})

    def project_mean_field(
        self,
        new_dist: MeanField,
        factor_approx: FactorApproximation,
        delta: float = 1.0,
        status: Status = Status(),
        invalid_projection: str = "revert",
    ) -> Tuple["EPMeanField", Status]:

        new_factor_dist, status = new_dist.update_factor_mean_field(
            factor_approx.cavity_dist,
            factor_approx.factor_dist,
            delta=delta,
            status=status,
            invalid_projection=invalid_projection,
        )
        new_approx = type(self)(
            factor_graph=self._factor_graph,
            factor_mean_field=self._factor_mean_field.replaced(
                factor_approx.factor, new_factor_dist
            ),
        )
        return new_approx, status

    def project_factor_approx(
            self,
            projection: FactorApproximation,
            status: Optional[Status] = None,
    ) -> Tuple["EPMeanField", Status]:
        """ """
        new_approx = type(self)(
            factor_graph=self._factor_graph,
            factor_mean_field=self._factor_mean_field.replaced(
                projection.factor, projection.factor_dist
            ),
        )
        return new_approx, status

    project = project_factor_approx

    @property
    def mean_field(self) -> MeanField:
        products = (
            (v, self._factor_mean_field.direct_product(v)) for v in self.all_variables
        )
        return MeanField({v: m for v, m in products if is_message(m)})

    model_dist = mean_field

    @property
    def variable_messages(self) -> Dict[Variable, List[AbstractMessage]]:
        variable_messages = {v: [] for v in self.all_variables}
        for meanfield in self.factor_mean_field.values():
            for v, message in meanfield.items():
                variable_messages[v].append(message)

        return variable_messages

    def message_count(self, variable: Variable) -> int:
        """
        The number of factors with a message on one variable
        """
        return len(self._factor_mean_field.layout.variable_factors.get(variable, ()))

    @property
    def min_message_count(self) -> int:
        """
        The smallest number of messages on any variable of the graph
        """
        return self._factor_mean_field.layout.min_message_count

    @property
    def variable_message_count(self) -> Dict[Variable, int]:
        """
        The number of messages (i.e. the number of factors) associated with each
        variable
        """
        return {
            variable: len(messages)
            for variable, messages
            in self.variable_messages.items()
        }

    @property
    def variable_evidence(self) -> Dict[Variable, np.ndarray]:
        return {
            v: AbstractMessage.log_normalisation(*ms)
            for v, ms in self.variable_messages.items()
        }

    @property
    def factor_evidence(self) -> Dict[Factor, np.ndarray]:
        """
        Each factor's contribution to ``log_evidence``: the log scale ``log sₐ`` of its
        message. This is not the evidence ``log Ẑₐ`` of the factor's own fit.
        """
        return {
            factor: meanfield.log_norm
            for factor, meanfield in self.factor_mean_field.items()
        }

    def _evidence_terms(self) -> Tuple[Dict[Variable, float], Dict[Factor, float]]:
        """
        The per-variable log evidences ``log Zᵢ`` and per-factor ``log_norm``
        sums that ``log_evidence`` combines.

        Evaluated under ``np.errstate`` so a message whose log-partition is
        non-finite does not emit numpy ``RuntimeWarning``s here; such a term
        is reported by name by ``log_evidence`` instead.
        """
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            variable_evidence = {
                v: np.sum(logz) for v, logz in self.variable_evidence.items()
            }
            factor_log_norm = {
                factor: np.sum(meanfield.log_norm)
                for factor, meanfield in self.factor_mean_field.items()
            }
        return variable_evidence, factor_log_norm

    @staticmethod
    def _nonfinite_kind(value) -> str:
        return "nan" if np.isnan(value) else ("+inf" if value > 0 else "-inf")

    @classmethod
    def _nonfinite_terms(cls, variable_evidence, factor_log_norm) -> Dict:
        """
        ``{term: kind}`` for every non-finite evidence term, keyed by the
        ``Variable`` or ``Factor`` itself; ``kind`` is ``"nan"``, ``"+inf"``
        or ``"-inf"``.
        """
        nonfinite = {}
        for term, value in list(variable_evidence.items()) + list(
            factor_log_norm.items()
        ):
            if not np.isfinite(value):
                nonfinite[term] = cls._nonfinite_kind(value)
        return nonfinite

    @staticmethod
    def _term_label(term) -> str:
        if isinstance(term, Factor):
            return f"factor '{term.name}' log_norm"
        return f"variable '{term.name}'"

    @property
    def nonfinite_evidence_terms(self) -> Dict[str, str]:
        """
        The non-finite terms of ``log_evidence`` as ``{label: kind}``, e.g.
        ``{"variable 'sigma'": "+inf"}``; empty when the evidence is finite.

        A variable's term is its log evidence ``log Zᵢ`` (the log
        normalisation of the product of its messages); a factor's is its mean
        field's ``log_norm``.
        """
        return self._labelled_nonfinite_terms(*self._evidence_terms())

    @classmethod
    def _labelled_nonfinite_terms(cls, variable_evidence, factor_log_norm):
        nonfinite = cls._nonfinite_terms(variable_evidence, factor_log_norm)
        return {cls._term_label(term): kind for term, kind in nonfinite.items()}

    def changed_nonfinite_evidence_terms(
        self, changed: ChangedEvidenceTerms
    ) -> Dict[str, str]:
        """
        ``nonfinite_evidence_terms`` among those that changed since ``changed`` was last
        used, which each reader of a run has one of.
        """
        if not self._factor_mean_field.layout.is_complete:
            return self.nonfinite_evidence_terms
        return self._labelled_nonfinite_terms(*changed(self._factor_mean_field))

    @property
    def log_evidence(self):
        """
        Calculates evidence for the EP approximation

        Evidence for a variable, xᵢ,

        Zᵢ = ∫ ∏ₐ m_{a → i} (xᵢ) dxᵢ

        Scale of the messages of a factor, f_a, set when they were last updated
        against the normalised cavity q^{\\a} (`MeanField.update_factor_mean_field`)

                  ∫ fₐ(xₐ) ∏_{i ∈ a} q^{\\a}(xᵢ) dxₐ
        sₐ = -------------------------------------------
              ∏_{i ∈ a} ∫ m_{a → i} (xᵢ) q^{\\a}(xᵢ) dxᵢ

        Evidence for model

        Z = ∏ᵢ Zᵢ ∏ₐ sₐ

        It is meaningful once every factor has been updated, by optimisers that
        estimate an evidence.

        Non-finite terms
        ----------------
        If any variable's ``log Zᵢ`` or any factor's ``log_norm`` is NaN or
        ±inf the sum is undefined (a ``+inf`` variable term and the ``-inf``
        it induces in every adjacent factor term add to NaN). The evidence is
        then returned as an explicit ``float("nan")`` without numpy
        ``RuntimeWarning``s, and the offending terms are named in one
        ``logger.warning`` per distinct set of terms, where all factors with a
        NaN ``log_norm`` count as one (so once per fit, not once per EP
        update). There are two usual causes:

        - A factor's search estimates no evidence (an MCMC search), so its
          ``log_norm`` is NaN and there is no total to report (PyAutoFit#1874).
        - A message's log-partition is non-finite in floating point — e.g. a
          truncated message whose mass inside its support underflows to zero
          (PyAutoFit#1713).

        Only the evidence readout is affected: the mean field and its
        posteriors are computed without it.
        """
        variable_evidence, factor_log_norm = self._evidence_terms()

        nonfinite = self._nonfinite_terms(variable_evidence, factor_log_norm)
        if nonfinite:
            nan_factors = {
                term
                for term, kind in nonfinite.items()
                if isinstance(term, Factor) and kind == "nan"
            }
            self._warn_nonfinite(
                bool(nan_factors),
                {t: kind for t, kind in nonfinite.items() if t not in nan_factors},
                lambda: nonfinite,
            )
            return float("nan")

        with np.errstate(invalid="ignore", over="ignore"):
            return sum(factor_log_norm.values()) + sum(variable_evidence.values())

    @property
    def tracked_log_evidence(self):
        """
        ``log_evidence``, brought up to date from the version of this approximation it
        was last computed for, whatever the size of the graph.

        The two are equal, to the last bit unless a variable has more than
        `MAX_DIRECT_MESSAGES` messages, which are then summed in another order. Only
        ``log_evidence`` sees a message changed in place other than by
        ``update_factor_mean_field``, or the ``log_norm`` set of a mean field it already
        holds. Not safe to read from several threads at a time.
        """

        def warn(nonfinite: NonfiniteTerms):
            self._warn_nonfinite(
                nonfinite.has_nan_factor,
                {t: self._nonfinite_kind(v) for t, v in nonfinite.others.items()},
                lambda: {
                    t: self._nonfinite_kind(v) for t, v in nonfinite.terms.items()
                },
            )

        log_evidence = self._factor_mean_field.log_evidence(on_nonfinite=warn)
        return self.log_evidence if log_evidence is None else log_evidence

    def _warn_nonfinite(
        self, has_nan_factor: bool, others: Dict, all_terms: Callable[[], Dict]
    ) -> None:
        """
        Log the non-finite evidence terms, from ``all_terms``, once per distinct set of
        terms.

        Every EP update builds a new ``EPMeanField`` over the same graph, and
        the history re-evaluates past evidences, so the key is the set of
        offending (term, kind) pairs rather than the instance. The factors whose
        ``log_norm`` is NaN count as one term: with MCMC searches the set grows by
        one factor per step of the first sweep, which would warn at each.
        """
        key = frozenset(
            [(self._term_label(term), kind) for term, kind in others.items()]
            + ([("factors", "nan")] if has_nan_factor else [])
        )
        # The graph takes a time to hash that grows with its size, so not at each update
        layout = self._factor_mean_field.layout
        if key == layout.reported_nonfinite:
            return
        layout.reported_nonfinite = key
        try:
            reported = _reported_nonfinite.setdefault(self.factor_graph, set())
        except TypeError:  # a graph that cannot be weakly referenced
            reported = set()
        if key in reported:
            return
        reported.add(key)
        terms = ", ".join(
            sorted(
                f"{self._term_label(term)} ({kind})"
                for term, kind in all_terms().items()
            )
        )
        logger.warning(
            f"EP log evidence is non-finite and is reported as NaN: {terms}. "
            f"{_NONFINITE_EVIDENCE_CAUSES} The mean field and its posteriors are "
            f"unaffected; only the evidence readout is. Reported once per fit; "
            f"ep_diagnostics.results names every term (PyAutoFit#1713, "
            f"PyAutoFit#1874)."
        )

    def __repr__(self) -> str:
        clsname = type(self).__name__
        try:
            log_evidence = self.log_evidence
        except Exception as e:
            logger.exception(e)
            log_evidence = float("nan")
        return f"{clsname}({self.factor_graph}, " f"log_evidence={log_evidence})"


class EPMeanFieldSubset(EPMeanField):
    """
    this class encode the EP mean-field approximation to a factor graph


    Attributes
    ----------
    factor_graph: FactorGraph
        the base factor graph being approximated

    factor_mean_field: Dict[Factor, MeanField]
        the mean-field approximation for each factor in the factor graph

    mean_field: MeanField
        the mean-field approximation of the full factor graph
        i.e. the product of the factor mean-field approximations

    variables: Set[Variable]
        the variables of the approximation

    deterministic_variables: Set[Variable]
        the deterministic variables

    log_evidence: float
        the approximate log evidence of the approximation

    is_valid: bool
        returns whether the factor mean-field approximations are all valid

    Methods
    -------
    from_approx_dists(factor_graph, approx_dists)
        create a EPMeanField object from the passed factor_graph
        using approx_dists to initialise the factor mean-field approximations

    factor_approximation(factor)
        create the FactorApproximation for the factor

    project_factor_approx(factor_approximation)
        given the passed FactorApproximation, return a new `EPMeanField`
        object encoding the updated mean-field approximation
    """

    def __init__(
        self,
        factor_graph: FactorGraph,
        factor_mean_field: Dict[Factor, MeanField],
        factor_rescale: Dict[Factor, Dict[Variable, float]],
        factor_subset_factor: Dict[Factor, Factor],
        ep_mean_field: EPMeanField,
        plates_index: Dict[Plate, List[int]],
    ):
        super().__init__(factor_graph, factor_mean_field)

        self._factor_rescale = factor_rescale
        self._factor_subset_factor = factor_subset_factor
        self._ep_mean_field = ep_mean_field
        self._plates_index = plates_index

    
    @property 
    def parameters(self):
        return {
            "factor_graph": self._factor_graph, 
            "factor_mean_field": self._factor_mean_field,
            "factor_rescale": self._factor_rescale,
            "factor_subset_factor": self._factor_subset_factor,
            "ep_mean_field": self._ep_mean_field,
            "plates_index": self._plates_index,
        }

    @property 
    def plates_index(self):
        return self._plates_index.copy()

    @property 
    def factor_rescale(self):
        return self._factor_rescale.copy()

    @property 
    def factor_subset_factor(self):
        return self._factor_subset_factor.copy()

    def project_mean_field(
        self,
        new_model_dist: MeanField,
        factor_approx: FactorApproximation,
        delta: float = 1.0,
        status: Status = Status(),
        invalid_projection: str = "revert",
    ) -> Tuple["EPMeanField", Status]:

        factor_mean_field = self.factor_mean_field
        
        # We're fitting the full factor_dist, not the subset factor_dist
        rescale1 = {
            v: 1 - scale 
            for v, scale in self._factor_rescale[factor_approx.factor].items()
        }
        last_factor_dist = factor_mean_field.pop(factor_approx.factor)
        subset_cavity_dist = last_factor_dist.rescale(rescale1)
        
        if delta < 1:
            # This is a more stable update that effectively performs an
            # Exponential moving average of the natural parameters of the
            # factor message with delta as the EMA coefficient
            factor_mean_field[factor_approx.factor], status = (
                new_model_dist * subset_cavity_dist
            ).update_factor_mean_field(
                factor_approx.cavity_dist,
                factor_approx.factor_dist * subset_cavity_dist,
                delta=delta,
                status=status,
                invalid_projection=invalid_projection,
                kept_dist=subset_cavity_dist,
            )
        else:
            new_factor_dist, status = new_model_dist.update_factor_mean_field(
                factor_approx.cavity_dist,
                factor_approx.factor_dist,
                delta=delta,
                status=status,
                invalid_projection=invalid_projection,
            )
            factor_mean_field[factor_approx.factor] = new_factor_dist  * subset_cavity_dist
            
        new_approx = type(self)(
            factor_graph=self._factor_graph,
            factor_mean_field=factor_mean_field,
            factor_rescale=self._factor_rescale,
            factor_subset_factor=self._factor_subset_factor, 
            ep_mean_field=self._ep_mean_field,
            plates_index=self._plates_index,
        )
        return new_approx, status

    def factor_approximation(self, factor: Factor) -> FactorApproximation:
        """
        Create an approximation for one factor.

        This comprises:
        - The factor
        - The factor's variable distributions
        - The cavity distribution, which is the product of the distributions
          for each variable for all other factors
        - The model distribution, which is the product of the distributions
          for each variable for all factors

        Parameters
        ----------
        factor
            Some factor

        Returns
        -------
        An object comprising distributions with a specific distribution excluding
        that factor
        """
        factor = self._factor_subset_factor.get(factor, factor)

        factor_dist = self._factor_mean_field[factor]
        cavity_dist = dict(self._cavity_dist(factor, factor_dist))
        model_dist = factor_dist.prod(cavity_dist)

        factor_dist = dict(factor_dist)
        for v, scale in self._factor_rescale[factor].items():
            if scale < 1:
                cavity_dist[v] = cavity_dist[v] * factor_dist[v] ** (1 - scale)
                factor_dist[v] = factor_dist[v] ** scale

        return FactorApproximation(
            factor, MeanField(cavity_dist), MeanField(factor_dist), model_dist
        )
