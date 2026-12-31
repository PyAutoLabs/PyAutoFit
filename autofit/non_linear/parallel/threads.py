"""
The BLAS / OpenMP threads each worker process may use.

numpy, scipy and scikit-learn each start a pool of threads, sized to every core of the machine
unless told otherwise. ``N`` worker processes then run ``N`` such pools on the same cores: on a
large shared node, where a job is allocated only a few of the cores, the fit can be tens of times
slower. So every worker PyAutoFit starts caps its own pools to
``max(1, cores this process may use // N)`` before it does any work (``wrap_initializer``).

- **The cap is applied inside the worker**, by ``threadpoolctl``: the libraries are loaded before
  the pool starts, so environment variables alone are read too late. The parent's pools are never
  changed. The variables are also set in the worker, for a library it loads later.
- **A value the user set is respected** (``THREAD_VARIABLES``), even one which oversubscribes the
  cores; the search warns about that (``autofit.non_linear.search.runtime``). A value PyAutoNerves
  set (``PYAUTO_SETUP=cpu``, right for one process) is not the user's: PyAutoNerves names those it
  set in ``LIBRARY_SET_VARIABLE``. A release of PyAutoNerves without that record leaves them
  looking like the user's, so they are kept and warned about.
- **A pool is only ever made smaller**, and nothing here can stop a fit: a failure is logged.
"""
import logging
import os
import sys
import warnings
from collections import abc
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import resources

logger = logging.getLogger(__name__)

THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# "NAME=VALUE,NAME=VALUE": the variables PyAutoNerves (``autonerves.jax_wrapper``) or a capped
# worker set. The name is written out because a released PyAutoNerves may not define it.
LIBRARY_SET_VARIABLE = "PYAUTO_NERVES_SET_THREADS"

# The variables each library reads, in the order it reads them.
_READ_BY_LIBRARY = {
    "openblas": ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"),
    "mkl": ("MKL_NUM_THREADS", "OMP_NUM_THREADS"),
    "blis": ("BLIS_NUM_THREADS", "OMP_NUM_THREADS"),
    "flexiblas": ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"),
    "openmp": ("OMP_NUM_THREADS",),
    "veclib": ("VECLIB_MAXIMUM_THREADS",),
    "numexpr": ("NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"),
}

_LIBRARY_NAMES = {
    "openblas": "OpenBLAS",
    "mkl": "MKL",
    "blis": "BLIS",
    "flexiblas": "FlexiBLAS",
}

# The cap of this process when it is itself a worker (e.g. of a grid search), which the workers of
# a search it runs share.
_worker_limit: Optional[int] = None


def exports_text() -> str:
    """
    The shell lines which give every library one thread.
    """
    return "\n".join(f"    export {name}=1" for name in THREAD_VARIABLES)


def blas_threads_per_worker(n_workers: int) -> int:
    """
    The threads each of ``n_workers`` processes may use so that together they do not use more
    than the cores this process may use (``resources.detected_cores``); at least 1.
    """
    cores = _worker_limit if _worker_limit is not None else resources.detected_cores()
    return max(1, cores // max(1, n_workers))


def _positive_int(value: Optional[str]) -> Optional[int]:
    """
    A thread variable's value; ``None`` when it is unset or is one the libraries ignore. The
    first number of a nested OpenMP value ("4,2") is the outer level's.
    """
    try:
        number = int((value or "").split(",")[0])
    except ValueError:
        return None
    return number if number > 0 else None


def _library_set() -> Dict[str, str]:
    """
    The values PyAutoNerves or a capped worker recorded that it set, by variable name.
    """
    record = os.environ.get(LIBRARY_SET_VARIABLE, "")
    return dict(item.split("=", 1) for item in record.split(",") if "=" in item)


def user_threads() -> Dict[str, int]:
    """
    The thread variables the user set, by name. A variable whose value is still the one the
    library recorded is not the user's.
    """
    library_set = _library_set()
    values = {}
    for name in {name for names in _READ_BY_LIBRARY.values() for name in names}:
        raw = os.environ.get(name)
        number = _positive_int(raw)
        if number is not None and library_set.get(name) != raw:
            values[name] = number
    return values


def _set_by(library: str, user: Dict[str, int]) -> Optional[str]:
    """
    The variable the user set which ``library`` reads, or ``None``.
    """
    names = _READ_BY_LIBRARY.get(library, ("OMP_NUM_THREADS",))
    return next((name for name in names if name in user), None)


def _allowed(library: str, limit: int, user: Dict[str, int]) -> int:
    """
    The threads ``library`` may use in a worker: the user's value, else ``limit``.
    """
    return user.get(_set_by(library, user), limit)


def _controller():
    """
    The loaded BLAS and OpenMP libraries. ``threadpoolctl`` warns here about two OpenMP runtimes
    in one process, which every worker would repeat.
    """
    from threadpoolctl import ThreadpoolController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ThreadpoolController()


def _set_variables(limit: int, user: Dict[str, int]):
    """
    Set the variables the user did not, in this worker's environment, for a library it loads
    after its cap, and record that the library set them.
    """
    library_set = _library_set()
    for library in ("openblas", "mkl", "openmp", "veclib", "numexpr"):
        name = _READ_BY_LIBRARY[library][0]
        if name in user:
            continue
        threads = _allowed(library, limit, user)
        current = _positive_int(os.environ.get(name))
        value = str(threads if current is None else min(current, threads))
        os.environ[name] = library_set[name] = value

    os.environ[LIBRARY_SET_VARIABLE] = ",".join(
        f"{name}={value}" for name, value in library_set.items()
    )


def _cap(limit: int) -> List[str]:
    """
    Cap this process's pools, and return a description of each one still above its cap.
    """
    user = user_threads()
    _set_variables(limit, user)

    controller = _controller()

    def above_cap():
        return [
            info
            for info in controller.info()
            if (info["num_threads"] or 0) > _allowed(info["internal_api"], limit, user)
        ]

    for info in above_cap():
        # Not a `with` block, which would restore the threads on its exit.
        controller.select(filepath=info["filepath"]).limit(
            limits=_allowed(info["internal_api"], limit, user)
        )

    # Unlike the others, numexpr is not one of threadpoolctl's libraries.
    numexpr = sys.modules.get("numexpr")
    if numexpr is not None:
        numexpr.set_num_threads(
            min(numexpr.nthreads, _allowed("numexpr", limit, user))
        )

    return [f"{info['internal_api']}: {info['num_threads']}" for info in above_cap()]


def cap_worker_threads(limit: int):
    """
    Cap the BLAS and OpenMP pools of this process, a worker, to ``limit`` threads for the rest of
    its life, except where the user set a value. Never raises.
    """
    global _worker_limit
    _worker_limit = limit

    try:
        ignored = _cap(limit)
        problem = f"still use more ({', '.join(ignored)})" if ignored else None
    except Exception as e:
        problem = f"could not be capped ({e!r})"

    if problem is not None:
        logger.warning(
            f"Worker process {os.getpid()} should use {limit} BLAS / OpenMP thread(s), but its "
            f"libraries {problem}, so the fit may be much slower. Set these variables to 1 "
            f"before starting Python: {', '.join(THREAD_VARIABLES)}."
        )


def _initialize_worker(limit, initializer, initargs):
    """
    The initializer of every worker: its cap, then the pool's own initializer.
    """
    cap_worker_threads(limit)
    if initializer is not None:
        initializer(*initargs)


def wrap_initializer(initializer, initargs, n_workers: int):
    """
    The ``(initializer, initargs)`` which cap the threads of each of a pool's ``n_workers``
    processes and then run the pool's own. Picklable whenever the pool's own are, so it works
    for every start method.

    Parameters
    ----------
    initializer
        The pool's own initializer, or ``None``.
    initargs
        Its arguments; ``None`` is none, and a single argument need not be in a tuple.
    n_workers
        The number of processes which run at the same time.
    """
    if initargs is None:
        initargs = ()
    elif not isinstance(initargs, abc.Iterable):
        initargs = (initargs,)
    return _initialize_worker, (
        blas_threads_per_worker(n_workers),
        initializer,
        tuple(initargs),
    )


@dataclass(frozen=True)
class BlasThreads:
    """
    The BLAS threads of each worker of a fit, as its ``Parallel:`` line reports them.

    Attributes
    ----------
    library
        The BLAS library, e.g. ``"OpenBLAS"``.
    per_worker
        The threads each worker uses.
    uncapped
        The threads this process uses, which each worker would too without its cap.
    set_by
        The variable the user set the threads with, or ``None``.
    """

    library: str
    per_worker: int
    uncapped: int
    set_by: Optional[str] = None

    @property
    def count_text(self) -> str:
        return f"{self.per_worker} BLAS thread{'' if self.per_worker == 1 else 's'}"

    @property
    def reason_text(self) -> str:
        if self.set_by is not None:
            return f"{self.library}, set by {self.set_by}"
        if self.per_worker < self.uncapped:
            return f"{self.library}, capped from {self.uncapped}"
        return self.library


def blas_threads(n_workers: int) -> Optional[BlasThreads]:
    """
    The BLAS threads each of ``n_workers`` processes will use, read in the parent without changing
    it. ``None`` when ``threadpoolctl`` finds no BLAS library it can control (e.g. Apple's
    Accelerate) or fails. Of several libraries, the one with the most threads is reported.
    """
    try:
        limit = blas_threads_per_worker(n_workers)
        user = user_threads()
        found = []
        for info in _controller().info():
            if info["user_api"] != "blas" or not info["num_threads"]:
                continue
            library = info["internal_api"]
            found.append(
                BlasThreads(
                    library=_LIBRARY_NAMES.get(library, library),
                    per_worker=min(
                        info["num_threads"], _allowed(library, limit, user)
                    ),
                    uncapped=info["num_threads"],
                    set_by=_set_by(library, user),
                )
            )
        return max(found, key=lambda threads: threads.per_worker, default=None)
    except Exception:
        logger.debug("Could not read the BLAS threads", exc_info=True)
        return None
