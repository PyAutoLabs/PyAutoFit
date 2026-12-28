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
- An objective that returns the **log posterior** (MCMC, the minimizers) has the parameters
  of the priors baked in as constants. It is never put in the cache.

A reused objective also has the constants, classes and assertions of the model, and the state
of the analysis, baked in. They are fingerprinted (``fingerprint_of``) at every step and any
change compiles again. State that cannot be fingerprinted is never reused.
"""
import copyreg
import hashlib
import os
import pickle
from contextlib import contextmanager
from types import FunctionType, ModuleType
from typing import Callable, Hashable, Optional

#: Set to ``0`` to compile the likelihood again at every EP factor step.
EP_COMPILE_CACHE_ENV = "PYAUTO_JAX_EP_COMPILE_CACHE"

#: The most objectives one factor keeps. A search uses one or two kinds, and as many again
#: if its analysis has a fallback.
MAX_OBJECTIVES = 4


class _Digest:
    """
    A file that only hashes what is written to it, so that fingerprinting a large dataset
    does not copy it.
    """

    def __init__(self):
        self._hash = hashlib.sha256()

    def write(self, data) -> int:
        self._hash.update(data)
        return len(data)

    def hexdigest(self) -> str:
        return self._hash.hexdigest()


class _FingerprintPickler(pickle.Pickler):
    def __init__(self, file, priors_by_id: bool):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.priors_by_id = priors_by_id
        # Kept alive with the fingerprint, so that no other object can take their `id`.
        self.references = []

    def persistent_id(self, obj):
        """
        Classes, functions and modules are compared by identity: one defined in a script or in
        another function has no importable name to pickle. What a function closes over is
        compared by value.
        """
        if isinstance(obj, (type, ModuleType)):
            self.references.append(obj)
            return "type or module", id(obj)

        if isinstance(obj, FunctionType):
            self.references.append(obj)
            closure = tuple(cell.cell_contents for cell in obj.__closure__ or ())
            return "function", id(obj), closure, obj.__defaults__, obj.__kwdefaults__

        if self.priors_by_id:
            from autofit.mapper.prior.abstract import Prior

            if isinstance(obj, Prior):
                return "prior", obj.id

        return None

    def reducer_override(self, obj):
        """
        A model is compared without its ``id`` and whether it is frozen: neither reaches an
        instance, and both differ between the models of two EP steps.
        """
        from autofit.mapper.model import AbstractModel

        if not self.priors_by_id or not isinstance(obj, AbstractModel):
            return NotImplemented

        state = {
            key: value
            for key, value in obj.__getstate__().items()
            if key not in ("id", "_is_frozen")
        }
        return copyreg.__newobj__, (type(obj),), state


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
    A hash of everything ``obj`` holds, or ``None`` if some of it cannot be pickled (a lock,
    an open file, a leaked JAX tracer).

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

    def matches(self, analysis, model_fingerprint, analysis_fingerprint) -> bool:
        return (
            self.reusable
            and self.analysis is analysis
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
        The compiled log likelihood objectives of one EP factor.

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

    def objective(self, key: Hashable, model, analysis, build: Callable) -> Optional[Callable]:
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
            The analysis, which has to be the same object in the same state.
        build
            Returns a new objective. Called with a context manager to trace the likelihood in.

        Returns
        -------
        ``None`` if the model or the analysis cannot be fingerprinted.
        """
        fingerprints = fingerprint_of(model, priors_by_id=True), fingerprint_of(analysis)
        if None in fingerprints:
            self._entries.pop(key, None)
            return None

        entry = self._entries.pop(key, None)
        if entry is None or not entry.matches(analysis, *fingerprints):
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
