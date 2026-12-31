"""
The BLAS / OpenMP threads of worker processes (``autofit.non_linear.parallel.threads``).

A test which starts workers does so in a fresh interpreter (``call_in_fresh_interpreter``), as
this pytest process usually has JAX threads. There, the BLAS pools are first raised to 8 threads,
as on a large node, while the job is allocated 4 cores.
"""
import logging
import multiprocessing
import os
import pickle
import threading
import time
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

import autofit as af
from autofit.non_linear.analysis.multiprocessing import AnalysisPool
from autofit.non_linear.parallel import (
    AbstractJob,
    PoolFactory,
    Process,
    SneakyPool,
    resources,
    threads,
)
from autofit.non_linear.parallel.pool import ParallelResolution
from autofit.non_linear.paths.null import NullPaths
from autofit.non_linear.search import runtime
from autonerves import conf
from test_autofit.conftest import limit_blas_threads

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

VARIABLES = (*threads.THREAD_VARIABLES, "BLIS_NUM_THREADS")


@pytest.fixture(autouse=True)
def four_cores(monkeypatch):
    """
    A job allocated 4 cores, with no thread variable set.
    """
    for name in (*VARIABLES, threads.LIBRARY_SET_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.setattr(resources, "detected_cores", lambda: 4)
    monkeypatch.setattr(threads, "_worker_limit", None)


@pytest.fixture(name="warnings_on")
def make_warnings_on():
    parallel = conf.instance["general"]["parallel"]
    parallel["warn_environment_variables"] = True
    yield
    parallel["warn_environment_variables"] = False


def raise_threads(n=8):
    """
    Give this process's pools ``n`` threads each, and return how many it has.
    """
    import threadpoolctl

    threadpoolctl.threadpool_limits(n)
    return seen_threads()


def seen_threads(*_):
    """
    ``(pid, the largest pool)`` of this process, after it has used BLAS.
    """
    import threadpoolctl

    np.ones((200, 200)) @ np.ones((200, 200))
    info = threadpoolctl.threadpool_info()
    assert any(library["user_api"] == "blas" for library in info)
    return os.getpid(), max(library["num_threads"] for library in info)


def slow_seen_threads(*_):
    """
    ``seen_threads``, slow enough that no worker does the work of another.
    """
    time.sleep(0.1)
    return seen_threads()


def os_threads(*_):
    """
    ``(pid, the threads the operating system runs for this process)``, idle ones included.
    """
    return os.getpid(), len(os.listdir("/proc/self/task"))


def slow_os_threads(*_):
    time.sleep(0.1)
    return os_threads()


needs_proc = pytest.mark.skipif(
    not os.path.isdir("/proc/self/task"), reason="counts threads in /proc"
)


class _Job(AbstractJob):
    def __init__(self, probe):
        super().__init__()
        self.probe = probe

    def perform(self, *_):
        return self.probe()


class _Analysis(af.Analysis):
    def __init__(self, probe):
        super().__init__(use_jax=False)
        self.probe = probe

    def log_likelihood_function(self, instance):
        return self.probe()[1]


def _pool_factory(probe):
    pools = PoolFactory(af.Emcee(number_of_cores=4))
    try:
        return pools().map(probe, range(8))
    finally:
        pools.close()


def _sneaky(probe):
    with SneakyPool(4, probe, NullPaths()) as pool:
        return list(pool.map(probe, range(4)))


def _process(probe):
    return list(Process.run_jobs([_Job(probe) for _ in range(8)], number_of_cores=5))


def _analysis_pool(probe):
    pool = AnalysisPool([_Analysis(probe) for _ in range(4)], n_cores=4)
    try:
        # The sum of the four workers' threads.
        return [(None, pool(None) / 4)]
    finally:
        pool.terminate()


every_pool = pytest.mark.parametrize(
    "start_workers", [_pool_factory, _sneaky, _process, _analysis_pool]
)


def _in_large_node(start_workers, probe):
    before = raise_threads()
    seen = start_workers(probe)
    return before, seen, seen_threads()


@every_pool
def test_every_pool_caps_its_workers_and_not_the_parent(
    fresh_interpreter, start_workers
):
    before, seen, after = fresh_interpreter(
        partial(_in_large_node, start_workers, slow_seen_threads)
    )

    assert before[1] == after[1] == 8
    assert before[0] not in {pid for pid, _ in seen}
    assert {n for _, n in seen} == {1}


@needs_proc
@every_pool
def test_the_cap_starts_no_threads_in_a_worker(fresh_interpreter, start_workers):
    """
    Setting OpenBLAS's threads in a forked worker first starts one for every thread its parent
    had, for NumPy's copy and SciPy's. On a large node that exceeds a user's process limit.
    """
    _, seen, _ = fresh_interpreter(
        partial(_in_large_node, start_workers, slow_os_threads)
    )

    # Its own, and the one which feeds its results to a queue.
    assert max(n for _, n in seen) <= 2


def _blas_threads():
    import threadpoolctl

    info = threadpoolctl.threadpool_info()
    return {library["num_threads"] for library in info if library["user_api"] == "blas"}


def _failed_start():
    raise_threads()
    try:
        with threads.starting_workers(4):
            held = _blas_threads()
            raise OSError("cannot fork")
    except OSError:
        return held, _blas_threads()


def test_the_parent_gets_its_threads_back_if_the_workers_fail_to_start(
    fresh_interpreter,
):
    assert fresh_interpreter(_failed_start) == ({1}, {8})


class _ReplacedWorkers:
    """
    A pool each of whose workers does one job, so most start after the parent has its threads back.
    """

    def __call__(self, probe):
        initializer, initargs = threads.wrap_initializer(None, None, 4)
        with threads.starting_workers(4):
            pool = multiprocessing.get_context("fork").Pool(
                4, initializer=initializer, initargs=initargs, maxtasksperchild=1
            )
        with pool:
            return pool.map(probe, range(12), chunksize=1)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="needs fork"
)
def test_a_worker_which_replaces_another_is_capped(fresh_interpreter):
    before, seen, after = fresh_interpreter(
        partial(_in_large_node, _ReplacedWorkers(), slow_seen_threads)
    )
    assert len({pid for pid, _ in seen}) == 12
    assert {n for _, n in seen} == {1}
    assert before[1] == after[1] == 8


class _RecordingAnalysis(af.ex.Analysis):
    """
    Writes the threads of each process which evaluates its likelihood to a file named by its pid:
    those its libraries may use, and those the operating system runs for it (0 without /proc).
    """

    folder = None

    def log_likelihood_function(self, instance):
        path = self.folder / str(os.getpid())
        if not path.exists():
            running = os_threads()[1] if os.path.isdir("/proc/self/task") else 0
            path.write_text(f"{seen_threads()[1]} {running}")
        return super().log_likelihood_function(instance)


def _fit(search_cls, folder, kwargs):
    raise_threads()
    os.environ["PYAUTO_TEST_MODE"] = "1"
    analysis = _RecordingAnalysis(data=np.full(100, 5.0), noise_map=np.ones(100))
    analysis.folder = folder
    search_cls(name=f"threads_{search_cls.__name__}", number_of_cores="auto", **kwargs).fit(
        model=af.Model(af.ex.Gaussian), analysis=analysis
    )
    return os.getpid(), {
        int(path.name): [int(n) for n in path.read_text().split()]
        for path in folder.iterdir()
    }


@pytest.mark.parametrize(
    "search_cls, kwargs",
    [
        (af.Nautilus, {"n_live": 50}),
        (af.DynestyStatic, {"nlive": 50}),
        (af.Emcee, {"nwalkers": 10, "nsteps": 5}),
    ],
)
def test_a_parallel_search_evaluates_its_likelihood_with_one_thread(
    fresh_interpreter, tmp_path, search_cls, kwargs
):
    parent, seen = fresh_interpreter(partial(_fit, search_cls, tmp_path, kwargs))

    workers = {pid: n for pid, n in seen.items() if pid != parent}
    assert workers
    assert {allowed for allowed, _ in workers.values()} == {1}
    # At the first likelihood. A Nautilus worker runs more once it trains a neural network.
    assert max(running for _, running in workers.values()) <= 2


def _store(value):
    os.environ["STORED"] = value


def _stored_and_threads(_):
    return os.environ["STORED"], slow_seen_threads()[1]


def _pool_with_start_method(method):
    raise_threads()
    # A spawned worker does not inherit the 8 threads, but sizes its pools to the machine.
    initializer, initargs = threads.wrap_initializer(_store, ("stored",), 2)
    with multiprocessing.get_context(method).Pool(
        2, initializer=initializer, initargs=initargs
    ) as pool:
        return threads.blas_threads_per_worker(2), pool.map(_stored_and_threads, range(4))


@pytest.mark.parametrize("method", multiprocessing.get_all_start_methods())
def test_the_cap_and_the_own_initializer_run_for_every_start_method(
    fresh_interpreter, method
):
    limit, seen = fresh_interpreter(partial(_pool_with_start_method, method))

    assert limit == 2
    assert {stored for stored, _ in seen} == {"stored"}
    assert max(n for _, n in seen) <= 2


def test_wrap_initializer():
    initializer, initargs = threads.wrap_initializer(_store, ("a",), 2)
    assert pickle.loads(pickle.dumps((initializer, initargs))) == (initializer, initargs)
    assert initargs == (2, _store, ("a",))

    assert threads.wrap_initializer(None, None, 8)[1] == (1, None, ())
    # `Process` accepts one argument which is not in a tuple.
    assert threads.wrap_initializer(_store, 3, 1)[1] == (4, _store, (3,))


def test_blas_threads_per_worker(monkeypatch):
    assert [threads.blas_threads_per_worker(n) for n in (1, 2, 3, 4, 64)] == [4, 2, 1, 1, 1]

    # The workers of a search run by a worker share that worker's threads.
    monkeypatch.setattr(threads, "_worker_limit", 2)
    assert threads.blas_threads_per_worker(2) == 1


# ------------------------------------------------------- whose value a variable is


def test_user_threads(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4,2")
    monkeypatch.setenv("MKL_NUM_THREADS", "")
    monkeypatch.setenv("NUMEXPR_NUM_THREADS", "many")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    assert threads.user_threads() == {"OMP_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 4}

    monkeypatch.setenv(
        threads.LIBRARY_SET_VARIABLE, "OPENBLAS_NUM_THREADS=4,OMP_NUM_THREADS=8"
    )
    # OMP_NUM_THREADS is no longer what the library set, so the user changed it.
    assert threads.user_threads() == {"OMP_NUM_THREADS": 4}


def _capped_worker(environment):
    """
    The threads and variables of a worker with a limit of 1, given ``environment``.
    """
    raise_threads()
    os.environ.update(environment)
    threads.cap_worker_threads(1)
    return seen_threads()[1], {name: os.environ.get(name) for name in VARIABLES}


def test_a_value_the_user_set_is_respected(fresh_interpreter):
    # The user's OMP_NUM_THREADS is what OpenBLAS reads when it has no variable of its own.
    seen, variables = fresh_interpreter(partial(_capped_worker, {"OMP_NUM_THREADS": "3"}))
    assert seen == 3
    assert variables["OMP_NUM_THREADS"] == "3"
    assert variables["OPENBLAS_NUM_THREADS"] == "3"
    assert variables["VECLIB_MAXIMUM_THREADS"] == "1"


def test_a_value_the_library_set_is_capped(fresh_interpreter):
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    environment = {name: "4" for name in names}
    environment[threads.LIBRARY_SET_VARIABLE] = ",".join(f"{name}=4" for name in names)

    seen, variables = fresh_interpreter(partial(_capped_worker, environment))
    assert seen == 1
    assert {variables[name] for name in names} == {"1"}


def _cap_two_threads_to_four():
    raise_threads(2)
    threads.cap_worker_threads(4)
    return seen_threads()[1]


def test_a_pool_is_never_made_larger(fresh_interpreter):
    assert fresh_interpreter(_cap_two_threads_to_four) == 2


def _limited_test_worker(environment, n):
    """
    The threads of one of two workers of pytest-xdist, whose pools have ``n`` threads, and the
    variables which are set in it.
    """
    raise_threads(n)
    os.environ.update(environment)
    limit_blas_threads(n_workers=2)
    return seen_threads()[1], {name for name in VARIABLES if name in os.environ}


@pytest.mark.parametrize(
    "environment, n, expected",
    [
        # Two of the four cores.
        ({}, 8, 2),
        ({}, 1, 1),
        ({"OMP_NUM_THREADS": "1"}, 1, 1),
        ({"OMP_NUM_THREADS": "3"}, 3, 3),
    ],
)
def test_the_limit_of_a_test_worker(fresh_interpreter, environment, n, expected):
    """
    The limit of ``test_autofit/conftest.py`` respects the user's value, raises none and sets no
    variable.
    """
    seen, variables = fresh_interpreter(partial(_limited_test_worker, environment, n))
    assert seen == expected
    assert variables == set(environment)


# ----------------------------------------------- failures are logged and stop nothing


class _StubController:
    """
    One OpenBLAS library with 8 threads, which obeys its limit only if ``obeys``.
    """

    def __init__(self, obeys):
        self.obeys = obeys
        self.num_threads = 8
        self.limits = []

    def info(self):
        return [
            {
                "user_api": "blas",
                "internal_api": "openblas",
                "num_threads": self.num_threads,
                "filepath": "x",
            }
        ]

    def select(self, filepath):
        return self

    @contextmanager
    def _limiter(self, before):
        yield
        self.num_threads = before

    def limit(self, limits):
        self.limits.append(limits)
        before = self.num_threads
        if self.obeys:
            self.num_threads = limits
        return self._limiter(before)


@pytest.fixture(name="own_environment")
def make_own_environment(monkeypatch):
    """
    Undo the variables a cap applied in this process sets.
    """
    monkeypatch.setattr(threads.os, "environ", dict(os.environ))


def test_a_library_which_ignores_the_cap_is_warned_about(
    monkeypatch, own_environment, caplog
):
    monkeypatch.setattr(threads, "_controller", lambda: _StubController(obeys=True))
    threads.cap_worker_threads(1)
    assert not caplog.records

    monkeypatch.setattr(threads, "_controller", lambda: _StubController(obeys=False))
    threads.cap_worker_threads(1)

    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "openblas: 8" in record.getMessage()
    for name in threads.THREAD_VARIABLES:
        assert name in record.getMessage()


def test_a_failed_cap_is_warned_about_and_the_initializer_still_runs(
    monkeypatch, own_environment, caplog
):
    def fail():
        raise OSError("no such library")

    monkeypatch.setattr(threads, "_controller", fail)

    ran = []
    initializer, initargs = threads.wrap_initializer(ran.append, (1,), 4)
    initializer(*initargs)

    assert ran == [1]
    (record,) = caplog.records
    assert "no such library" in record.getMessage()
    assert "OPENBLAS_NUM_THREADS" in record.getMessage()

    # The banner's probe of the parent fails quietly.
    assert threads.blas_threads(4) is None


def test_starting_workers_holds_only_a_pool_above_the_cap(monkeypatch):
    controller = _StubController(obeys=True)
    monkeypatch.setattr(threads, "_controller", lambda: controller)

    with threads.starting_workers(4):
        assert controller.num_threads == 1
    assert controller.num_threads == 8
    assert controller.limits == [1]

    # At the cap already, e.g. because the user limited it: setting it would start its threads.
    controller.num_threads = 1
    with threads.starting_workers(4):
        pass
    assert controller.num_threads == 1
    assert controller.limits == [1]

    # Nothing is held below the value the user set.
    controller.num_threads = 8
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    with threads.starting_workers(4):
        assert controller.num_threads == 8


def test_threads_which_start_workers_together_leave_the_parent_as_it_was(monkeypatch):
    """
    If one hold began inside another and ended after it, it would restore the other's cap.
    """
    controller = _StubController(obeys=True)
    monkeypatch.setattr(threads, "_controller", lambda: controller)
    second_holds, first_is_done = threading.Event(), threading.Event()

    def second():
        with threads.starting_workers(4):
            second_holds.set()
            assert first_is_done.wait(timeout=30)

    thread = threading.Thread(target=second)
    with threads.starting_workers(2):
        thread.start()
        # It waits for this hold to end, so this times out.
        second_holds.wait(timeout=0.5)
    first_is_done.set()
    thread.join(timeout=30)

    assert not thread.is_alive()
    assert controller.num_threads == 8


def _start_a_pool(queue):
    queue.put(_pool_factory(seen_threads)[0][1])


def _worker_starts_a_pool(held_by_another_thread):
    """
    Fork a worker which starts a pool, while a thread of this process is starting workers.
    """
    raise_threads()
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    worker = context.Process(target=_start_a_pool, args=(queue,))
    holding, forked = threading.Event(), threading.Event()

    def hold():
        with threads.starting_workers(4):
            holding.set()
            forked.wait(timeout=60)

    if held_by_another_thread:
        thread = threading.Thread(target=hold)
        thread.start()
        holding.wait(timeout=60)
        worker.start()
        forked.set()
        thread.join()
    else:
        with threads.starting_workers(4):
            worker.start()

    try:
        return queue.get(timeout=30)
    finally:
        worker.terminate()
        worker.join()


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="needs fork"
)
@pytest.mark.parametrize("held_by_another_thread", [False, True])
def test_a_worker_forked_during_a_hold_can_start_a_pool(
    fresh_interpreter, held_by_another_thread
):
    seen = fresh_interpreter(partial(_worker_starts_a_pool, held_by_another_thread))
    assert seen == 1


def test_workers_start_even_if_the_parent_cannot_be_held(monkeypatch):
    def fail():
        raise OSError("no such library")

    monkeypatch.setattr(threads, "_controller", fail)
    with threads.starting_workers(4):
        started = True
    assert started


class _NumExpr:
    """
    numexpr's thread functions. ``nthreads`` is the number it started with and never changes.
    """

    def __init__(self, nthreads):
        self.nthreads = self.current = nthreads

    def set_num_threads(self, n):
        previous, self.current = self.current, n
        return previous


def test_numexpr_is_capped(monkeypatch, own_environment):
    numexpr = _NumExpr(8)
    monkeypatch.setitem(threads.sys.modules, "numexpr", numexpr)
    monkeypatch.setattr(threads, "_controller", lambda: _StubController(obeys=True))

    threads.cap_worker_threads(2)
    assert numexpr.current == 2

    # The user had lowered it.
    numexpr.set_num_threads(1)
    threads.cap_worker_threads(2)
    assert numexpr.current == 1


@pytest.mark.parametrize(
    "variables, expected",
    [
        ({}, "16"),
        ({"NUMEXPR_MAX_THREADS": "4"}, "4"),
        # numexpr reads this itself.
        ({"OMP_NUM_THREADS": "8"}, None),
    ],
)
def test_the_numexpr_variable_is_not_above_its_maximum(
    monkeypatch, own_environment, variables, expected
):
    monkeypatch.delenv("NUMEXPR_MAX_THREADS", raising=False)
    monkeypatch.setattr(threads.os, "environ", {**os.environ, **variables})
    monkeypatch.setattr(threads, "_controller", lambda: _StubController(obeys=True))

    threads.cap_worker_threads(32)
    assert threads.os.environ.get("NUMEXPR_NUM_THREADS") == expected


# ------------------------------------------------------- the banner and the warnings


def _banner(n_workers):
    return ParallelResolution(
        requested=n_workers,
        number_of_cores=n_workers,
        reason="requested",
        blas_threads=threads.blas_threads(n_workers),
    ).banner


def test_banner_reports_the_threads_of_each_worker(monkeypatch):
    monkeypatch.setattr(threads, "_controller", lambda: _StubController(obeys=True))

    assert _banner(4) == (
        "Parallel: 4 workers x 1 BLAS thread (requested 4; OpenBLAS, capped from 8)"
    )
    assert _banner(2) == (
        "Parallel: 2 workers x 2 BLAS threads (requested 2; OpenBLAS, capped from 8)"
    )

    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    assert _banner(4) == (
        "Parallel: 4 workers x 8 BLAS threads "
        "(requested 4; OpenBLAS, set by OMP_NUM_THREADS)"
    )


def _resolve(number_of_cores):
    search = SimpleNamespace(number_of_cores=number_of_cores)
    return runtime.resolve_fit_parallel(search=search, analysis=None)


def test_one_process_probes_and_caps_nothing(monkeypatch):
    def fail():
        raise AssertionError("must not look at the threads")

    monkeypatch.setattr(threads, "blas_threads", lambda n: fail())
    monkeypatch.setattr(threads, "cap_worker_threads", lambda n: fail())

    assert _resolve(1).banner == "Parallel: 1 worker (requested 1)"


def test_only_user_values_which_oversubscribe_are_warned_about(
    monkeypatch, warnings_on, caplog
):
    # Nothing set by the user: the workers cap themselves, so there is nothing to warn about.
    runtime.warn_if_threads_oversubscribed(4)

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    runtime.warn_if_threads_oversubscribed(2)
    runtime.warn_if_threads_oversubscribed(1)
    runtime.warn_if_threads_oversubscribed("auto")
    assert not caplog.records

    runtime.warn_if_threads_oversubscribed(4)
    (record,) = caplog.records
    assert "OPENBLAS_NUM_THREADS=2" in record.getMessage()
    assert "export OPENBLAS_NUM_THREADS=1" in record.getMessage()


def test_a_blas_library_which_cannot_be_capped_is_warned_about(
    monkeypatch, warnings_on, caplog
):
    monkeypatch.setattr(threads, "_controller", lambda: SimpleNamespace(info=list))

    _resolve(1)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    _resolve(4)
    (record,) = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "export VECLIB_MAXIMUM_THREADS=1" in record.getMessage()

    # The user has followed that advice.
    caplog.clear()
    for name in threads.THREAD_VARIABLES:
        monkeypatch.setenv(name, "1")
    _resolve(4)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
