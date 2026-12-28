"""
Reuse of a compiled JAX likelihood between the factor searches of an EP run.

EP fits the same ``AnalysisFactor`` once per sweep, and every fit builds a new ``Fitness``,
whose jitted objectives are its own. Without this module the same likelihood is therefore
compiled at every sweep. ``SearchFactorOptimiser`` gives each ``AnalysisFactor`` one
``CompiledObjectives``, and the ``Fitness`` of each of its searches takes its compiled
objectives from it.

EP changes the priors at every step (the cavity distribution), so what a compiled objective
has baked in decides whether it can be reused:

- An objective that returns the **log likelihood** (the nested samplers) maps a physical
  parameter vector to an instance and calls the analysis. It reads the id of each prior, for
  the order of the vector, and nothing else of it. It is reused.
- An objective that returns the **log posterior** (MCMC) has the parameters of the priors
  baked in as constants. It is made of the reused log likelihood and a small function with
  the priors, which is compiled at every step (``Fitness._with_priors``), unless the two
  would share an expression (``shares_a_square``). Its gradient, which only the minimizers
  use, is never put in the cache: EP does not take them.
- The function of the **latent variables** (``analysis.latent``) is given a model, and could
  read the parameters of its priors. It is compiled with a model whose priors have none. If
  it asks for one it is compiled at every step.

A search that compiles its own loop around the likelihood (NUTS, SMC, NSS and
``MultiStartGradient``) still compiles that loop at every step.

A reused objective also has the constants, classes and assertions of the model, and the state
of the analysis, baked in. They are fingerprinted (``fingerprint_of``) at every step and any
change compiles again, also of state that a class leaves out of its pickles. An analysis with
state that cannot be read (a lock, an object of a compiled extension) is compiled at every
step. Two things are not seen: a changed module global and a changed class attribute.
"""
import copy
import hashlib
import os
import pickle
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from types import (
    BuiltinFunctionType,
    FunctionType,
    MemberDescriptorType,
    MethodType,
    ModuleType,
)
from typing import Callable, Hashable, Optional

import numpy as np

#: Set to ``0`` to compile the likelihood again at every EP factor step.
EP_COMPILE_CACHE_ENV = "PYAUTO_JAX_EP_COMPILE_CACHE"

#: The most objectives one factor keeps. A search uses one or two kinds, as many again if its
#: analysis has a fallback, and the function of the latent variables.
MAX_OBJECTIVES = 5

#: The ``CompiledObjectives`` for the latent variables of the fit in progress.
_latent_objectives = ContextVar("latent_objectives", default=None)


class _Digest:
    """
    A file that only hashes what is written to it, so that fingerprinting a large dataset
    does not copy it.
    """

    def __init__(self):
        self._hash = hashlib.sha256()

    def write(self, data) -> int:
        if isinstance(data, pickle.PickleBuffer):
            # How an array of 64 KiB or more arrives, which may be in Fortran order
            data = data.raw()
        self._hash.update(data)
        return memoryview(data).nbytes

    def hexdigest(self) -> str:
        return self._hash.hexdigest()


#: Packages whose own classes pickle everything they hold. Many are written in C, so pickling
#: is the only way to read them.
_TRUSTED_PACKAGES = frozenset(
    (
        "builtins",
        "collections",
        "datetime",
        "decimal",
        "functools",
        "itertools",
        "jax",
        "jaxlib",
        "logging",
        "numpy",
        "operator",
        "random",
        "re",
        "types",
    )
)

#: How to read what an instance of a subclass of a built-in type holds as that type.
_BUILT_IN_CONTENT = {
    object: lambda obj: None,
    dict: lambda obj: list(dict.items(obj)),
    list: lambda obj: list(list.__iter__(obj)),
    tuple: lambda obj: list(tuple.__iter__(obj)),
    set: lambda obj: list(set.__iter__(obj)),
    frozenset: lambda obj: list(frozenset.__iter__(obj)),
    str: str.__str__,
    bytes: lambda obj: bytes(memoryview(obj)),
    int: int.__int__,
    float: float.__float__,
    np.ndarray: lambda obj: np.ndarray.view(obj, np.ndarray),
}

_HEAP_TYPE = 1 << 9  # Py_TPFLAGS_HEAPTYPE
_ABSENT = "absent slot"


def _built_in_base(cls):
    """
    The first class in the MRO of ``cls`` that is written in C.
    """
    for base in cls.__mro__:
        new = base.__new__
        if not base.__flags__ & _HEAP_TYPE or (
            isinstance(new, BuiltinFunctionType) and new.__self__ is base
        ):
            return base


def _raw_state(obj):
    """
    Everything ``obj`` holds, read from its ``__dict__``, its slots and the built-in type it
    extends, and not from ``__getstate__`` or ``__reduce__``: these may leave out state that
    the likelihood reads.

    Raises
    ------
    PicklingError
        If the class keeps state in C, where it cannot be read.
    """
    cls = type(obj)
    base = _built_in_base(cls)
    has_dict = hasattr(obj, "__dict__")

    if base not in _BUILT_IN_CONTENT or not (
        has_dict or any("__slots__" in vars(parent) for parent in cls.__mro__)
    ):
        raise pickle.PicklingError(f"The state of a {cls} cannot be read")

    slots = [
        (name, _slot_value(slot, obj))
        for parent in cls.__mro__
        for name, slot in vars(parent).items()
        if isinstance(slot, MemberDescriptorType)
    ]
    return _BUILT_IN_CONTENT[base](obj), obj.__dict__ if has_dict else None, slots


def _slot_value(slot, obj):
    try:
        return slot.__get__(obj)
    except AttributeError:
        return _ABSENT


def _raw_object(cls):
    """
    Stands in a fingerprint for the constructor of an object. Never called.
    """


class _FingerprintPickler(pickle.Pickler):
    def __init__(self, file, priors_by_id: bool):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.priors_by_id = priors_by_id
        # Kept alive with the fingerprint, so that no other object can take their `id`.
        self.references = []
        self._described = set()

    def persistent_id(self, obj):
        """
        Classes, functions and modules are compared by identity: one defined in a script or in
        another function has no importable name to pickle. What a function closes over, its
        defaults and its attributes are compared by value.

        With ``priors_by_id``, a prior is its id and a constant its value: every EP step gives
        a constant a new id.
        """
        if isinstance(obj, (type, ModuleType)):
            self.references.append(obj)
            return "type or module", id(obj)

        if isinstance(obj, MethodType):
            # Pickled by its name, which can mean another function of the same object
            return "method", obj.__self__, obj.__func__

        if isinstance(obj, (FunctionType, _LRU_CACHE_TYPE)) or _is_jitted(obj):
            if id(obj) in self._described:
                return "function", id(obj)
            self._described.add(id(obj))
            self.references.append(obj)
            closure = getattr(obj, "__closure__", None) or ()
            code = getattr(obj, "__code__", None)
            self.references.append(code)
            return (
                "function",
                id(obj),
                id(code),
                tuple(cell.cell_contents for cell in closure),
                getattr(obj, "__defaults__", None),
                getattr(obj, "__kwdefaults__", None),
                # The options a function was jitted with: fixed, and not to be pickled.
                {k: v for k, v in vars(obj).items() if k != "_jit_info"},
            )

        if self.priors_by_id:
            from autofit.mapper.prior.abstract import Prior
            from autofit.mapper.prior.constant import Constant

            if isinstance(obj, Prior):
                return "prior", obj.id
            if type(obj) is Constant:
                return "constant", float(obj), type(obj.value), obj.value

        return None

    def reducer_override(self, obj):
        """
        Everything but the types of ``_TRUSTED_PACKAGES`` is compared by its raw state.

        With ``priors_by_id``, a model is compared without its ``id``, its label (a relational
        prior is given a numbered one), whether it is frozen and what it has cached: none
        reaches an instance, and they differ between two EP steps.
        """
        from autofit.mapper.model import AbstractModel
        from autofit.mapper.prior.tuple_prior import TuplePrior

        cls = type(obj)
        # An array of a subclass, e.g. `np.recarray`, does not pickle its attributes.
        is_array_subclass = isinstance(obj, np.ndarray) and cls is not np.ndarray
        if (
            cls.__module__.partition(".")[0].lstrip("_") in _TRUSTED_PACKAGES
            and not is_array_subclass
            # A class made by `exec` can say that it is a built-in one
            and not (cls.__module__ == "builtins" and cls.__flags__ & _HEAP_TYPE)
        ):
            return NotImplemented

        content, attributes, slots = _raw_state(obj)

        if self.priors_by_id and isinstance(obj, (AbstractModel, TuplePrior)):
            ignored = {"_label", "_is_frozen", "_frozen_cache"}
            if isinstance(obj, AbstractModel):
                ignored.update(cls._cached_property_names())
            if type(attributes.get("id")) is int and "id" not in getattr(
                obj, "constructor_argument_names", ()
            ):
                # Not a parameter of that name
                ignored.add("id")
            attributes = {
                key: value for key, value in attributes.items() if key not in ignored
            }

        return _raw_object, (cls,), (content, attributes, slots)


_LRU_CACHE_TYPE = type(lru_cache(lambda: None))


def _is_jitted(obj) -> bool:
    cls = type(obj)
    return cls.__name__ == "PjitFunction" and cls.__module__.startswith("jaxlib")


class Fingerprint:
    def __init__(self, digest: str, references: list):
        self.digest = digest
        self.references = references

    def __eq__(self, other):
        return isinstance(other, Fingerprint) and self.digest == other.digest

    def __hash__(self):
        return hash(self.digest)


def fingerprint_of(obj, priors_by_id: bool = False) -> Optional[Fingerprint]:
    """
    A hash of everything ``obj`` holds, or ``None`` if some of it cannot be read (a lock, an
    open file, a leaked JAX tracer, an object of a compiled extension).

    State that a class leaves out of its pickles is part of the hash. A module global that a
    function reads and an attribute of a class are not.

    Parameters
    ----------
    obj
        A model or an analysis.
    priors_by_id
        Compare priors by their id only, ignoring their distribution and limits. For the
        model of a log likelihood, which reads nothing else of a prior. An analysis is
        compared in full, since it may read whatever it holds.
    """
    digest = _Digest()
    pickler = _FingerprintPickler(digest, priors_by_id=priors_by_id)
    try:
        pickler.dump(obj)
    except Exception:
        return None
    return Fingerprint(digest.hexdigest(), pickler.references)


class _Entry:
    def __init__(self, analysis, model_fingerprint, analysis_fingerprint):
        self.analysis = analysis
        self.model_fingerprint = model_fingerprint
        self.analysis_fingerprints = {analysis_fingerprint}
        self.objective = None
        self.reusable = True

    def matches(
        self, analysis, model_fingerprint, analysis_fingerprint, same_analysis: bool
    ) -> bool:
        if self.analysis is not analysis:
            # The objective traces the analysis it was built with, which may have changed since.
            if (
                same_analysis
                or fingerprint_of(self.analysis) not in self.analysis_fingerprints
            ):
                return False

        return (
            self.reusable
            and self.model_fingerprint == model_fingerprint
            and analysis_fingerprint in self.analysis_fingerprints
        )

    @contextmanager
    def trace(self):
        """
        Wraps every trace of the objective, which is when the state of the analysis is baked in.

        A likelihood may fill the caches of its analysis while it is traced, so the state it
        leaves behind also belongs to this objective. If the analysis is no longer in a known
        state when the trace starts, the objective is not given to a later step.
        """
        if fingerprint_of(self.analysis) not in self.analysis_fingerprints:
            self.reusable = False

        yield

        after = fingerprint_of(self.analysis)
        if after is not None:
            self.analysis_fingerprints.add(after)


class CompiledObjectives:
    def __init__(self):
        """
        The compiled log likelihood objectives and latent variables of one EP factor.

        It holds the latest objective of each ``key`` and at most ``MAX_OBJECTIVES`` of them.
        An objective closes over its analysis and a copy of the model, never over a
        ``Fitness`` or a sampler, which have to be freed after every factor step
        (PyAutoFit#1631). Pickling or copying a cache gives an empty one.
        """
        self._entries = {}

    def __reduce__(self):
        return CompiledObjectives, ()

    def __len__(self):
        return len(self._entries)

    def objective(
        self,
        key: Hashable,
        model,
        analysis,
        build: Callable,
        same_analysis: bool = True,
        also: Optional[Callable] = None,
    ) -> Optional[Callable]:
        """
        The compiled objective of ``key`` for this ``model`` and ``analysis``: the one kept
        from an earlier step if nothing baked into it has changed, else a new one.

        Parameters
        ----------
        key
            The settings baked into the objective, e.g. its kind.
        model
            The model of this step. Its priors are compared by id only.
        analysis
            The analysis, which has to be in the same state.
        build
            Returns a new objective. Called with a context manager to trace the likelihood in.
        same_analysis
            Whether the analysis also has to be the same object. ``False`` for a fallback
            analysis, which may be made anew at every step.
        also
            A function baked into the objective besides the analysis, compared in full.

        Returns
        -------
        ``None`` if the model, the analysis or ``also`` cannot be fingerprinted.
        """
        baked_in = fingerprint_of(model, priors_by_id=True), fingerprint_of(also)
        fingerprints = baked_in, fingerprint_of(analysis)
        if None in (*baked_in, fingerprints[1]):
            self._entries.pop(key, None)
            return None

        entry = self._entries.pop(key, None)
        if entry is None or not entry.matches(analysis, *fingerprints, same_analysis):
            entry = _Entry(analysis, *fingerprints)
            entry.objective = build(entry.trace)

        # Last in the dictionary is the latest used.
        self._entries[key] = entry
        while len(self._entries) > MAX_OBJECTIVES:
            del self._entries[next(iter(self._entries))]

        return entry.objective


def compiled_objectives_for(factor) -> Optional[CompiledObjectives]:
    """
    The ``CompiledObjectives`` that ``factor`` keeps between EP steps, or ``None`` if its
    likelihood may not be reused.

    A factor that is given the EP state before each step (``set_cavity_dist`` and
    ``set_model_approx``, e.g. ``EPAnalysisFactor``) is excluded: its likelihood reads values
    that change at every step. So is any factor that is not an ``AnalysisFactor``.
    """
    from autofit.graphical.declarative.factor.analysis import AnalysisFactor

    if (
        os.environ.get(EP_COMPILE_CACHE_ENV) == "0"
        or not isinstance(factor, AnalysisFactor)
        or not factor.is_jax
        or hasattr(factor, "set_cavity_dist")
        or hasattr(factor, "set_model_approx")
    ):
        return None

    return factor.__dict__.setdefault("_compiled_objectives", CompiledObjectives())


@contextmanager
def reuse_for_latents(compiled_objectives: Optional[CompiledObjectives]):
    """
    ``compiled_latents`` keeps what it compiles in ``compiled_objectives`` in this context.
    """
    token = _latent_objectives.set(compiled_objectives)
    try:
        yield
    finally:
        _latent_objectives.reset(token)


#: Arrays of constants with more elements are data, which XLA does not take apart.
_MAX_CONSTANTS = 100

#: Operations whose constants are not subtracted from anything.
_NOT_AN_OFFSET = frozenset(
    ("pow", "integer_pow", "mul", "div", "max", "min", "gt", "ge", "lt", "le", "eq", "ne")
)


def _constants_in(jaxpr, constants=()) -> set:
    """
    The magnitudes of the numbers written in a traced function, in any function it calls and
    in its small arrays, other than those of `_NOT_AN_OFFSET`.
    """
    values = [constant for constant in constants if np.size(constant) <= _MAX_CONSTANTS]
    found = set()
    for equation in jaxpr.eqns:
        if equation.primitive.name not in _NOT_AN_OFFSET:
            # A literal is the only variable with a value
            values.extend(v.val for v in equation.invars if hasattr(v, "val"))
        parameters = list(equation.params.values())
        while parameters:
            parameter = parameters.pop()
            if isinstance(parameter, (tuple, list)):
                parameters.extend(parameter)
            elif hasattr(getattr(parameter, "jaxpr", parameter), "eqns"):
                found |= _constants_in(
                    getattr(parameter, "jaxpr", parameter),
                    getattr(parameter, "consts", ()),
                )

    for value in values:
        value = np.asarray(value)
        if value.dtype.kind in "iuf" and value.size <= _MAX_CONSTANTS:
            found.update(np.abs(value.astype(np.float32)).ravel().tolist())
    return found


def _squared_means(model) -> set:
    """
    The magnitude of every ``mean`` in a log prior ``-(x - mean) ** 2 / (2 * sigma ** 2)`` of
    the ``model``, where ``x`` may also be the logarithm of the parameter.
    """
    from autofit.mapper.prior.log_gaussian import LogGaussianPrior
    from autofit.messages.normal import NormalMessage
    from autofit.messages.truncated_normal import TruncatedNormalMessage

    means = set()
    for prior in model.priors:
        message = prior.message
        if isinstance(prior, LogGaussianPrior):
            message = getattr(message, "base_message", message)
        if isinstance(message, (NormalMessage, TruncatedNormalMessage)):
            means.add(abs(float(np.float32(message.mean))))
    return means


def shares_a_square(model, log_likelihood: Callable, parameters) -> bool:
    """
    Whether the log likelihood may hold the same ``(x - mean) ** 2`` as a log prior of ``model``.

    In one compiled function XLA works out such a square once and combines it with the
    operations around it. In two functions it cannot, and the last bit of the log posterior
    can differ. It takes a mean of zero, as any likelihood may square a parameter, or a mean
    that is written in the likelihood. Neither is likely for the mean of an EP message.

    Parameters
    ----------
    model
        The model of this step, with its priors.
    log_likelihood
        The jitted log likelihood. It is traced if it has not been for such ``parameters``,
        and that trace serves the next call too.
    parameters
        What it is called with.
    """
    means = _squared_means(model)
    if not means:
        return False
    if 0.0 in means:
        return True

    traced = log_likelihood.trace(parameters).jaxpr
    return not means.isdisjoint(_constants_in(traced.jaxpr, traced.consts))


class _DistributionRead(BaseException):
    """
    A function that may be reused asked for the distribution of a prior.
    """


class _NoDistribution:
    """
    Stands for the distribution of a prior in a function that is reused.

    What it raises is not an ``AttributeError`` or any other ``Exception``, so that neither
    ``getattr(prior, "mean", 0.0)`` nor an ``except Exception`` goes on without the value.
    """

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise _DistributionRead(name)


def _without_distributions(model):
    """
    A copy of ``model`` whose priors have an id but no distribution.
    """
    model = copy.deepcopy(model)
    for prior in model.priors:
        prior.message = _NoDistribution()
        # Not None: `Prior.has_constructor_message` is then False, as in every EP step
        prior._constructor_message = _raw_object
    return model


def compiled_latents(
    transform: Callable, variables: Callable, analysis, model, batch_mode: str
) -> Callable:
    """
    The compiled function of the latent variables, from an earlier step of this EP factor if
    nothing baked into it has changed (``reuse_for_latents``), else a new one.

    Parameters
    ----------
    transform
        Compiles a function of one vector of parameters.
    variables
        ``Latent.variables``.
    analysis
        The analysis whose latent variables these are.
    model
        The model of the samples.
    batch_mode
        How ``transform`` evaluates several samples.
    """

    def new():
        def compute(parameters):
            return variables(analysis, parameters, model=model)

        return transform(compute)

    compiled_objectives = _latent_objectives.get()
    if compiled_objectives is None:
        return new()

    def build(trace):
        bare_model = _without_distributions(model)

        def compute(parameters):
            with trace():
                return variables(analysis, parameters, model=bare_model)

        return transform(compute)

    try:
        reused = compiled_objectives.objective(
            key=("latent variables", batch_mode),
            model=model,
            analysis=analysis,
            build=build,
            also=variables,
        )
    except Exception:
        # A model that has to have distributions to be copied
        reused = None

    if reused is None:
        return new()

    own = []

    def compute_latents(parameters):
        if not own:
            try:
                return reused(parameters)
            except (_DistributionRead, Exception):
                # If it is not that they read the distribution of a prior, the cause is
                # raised again by the function that is not reused.
                own.append(new())
        return own[0](parameters)

    return compute_latents
