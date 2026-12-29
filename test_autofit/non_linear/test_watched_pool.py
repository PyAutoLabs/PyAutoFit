"""
The pool of `PoolFactory` (used by Zeus and Dynesty) raises a `JobError` when a worker dies, and
can always be stopped, where `multiprocessing.Pool` blocks forever.

Each test forks its workers from a fresh interpreter (`fresh_interpreter`, PyAutoFit#1828), which
is killed if it does not return within `TIMEOUT` seconds, so a pool that blocks fails the test
rather than hanging the suite.
"""
import multiprocessing as mp
import os
import signal
import time
from types import SimpleNamespace

import pytest

import autofit as af
from autofit.non_linear.parallel import PoolFactory
from autofit.non_linear.parallel.process import JobError
from autofit.non_linear.parallel.watched import WatchedPool

pytestmark = pytest.mark.skipif(
    not hasattr(signal, "SIGKILL"), reason="needs POSIX signals"
)

TIMEOUT = 60

# Far above the few seconds a stop takes, so that a busy machine does not fail a test, and far
# below forever.
STOPPED = 30.0


def _stop_blocks():
    """
    For a pool whose ``terminate`` blocks for as long as it is given, before its workers are killed: give it
    less than the default. It is called in the test's own interpreter only.
    """
    from autofit.non_linear.parallel import watched

    watched.TERMINATE_TIMEOUT = 0.5


def _pool(**kwargs):
    return PoolFactory(af.Zeus(number_of_cores=2))(**kwargs)


def slow_square(value):
    time.sleep(0.02 * (value % 3))
    return value**2


def add(a, b):
    return a + b


def kill_if_one(value):
    if value == 1:
        os.kill(os.getpid(), signal.SIGKILL)
    return value


def raise_timeout(_):
    raise mp.TimeoutError("raised by the job")


class TwoArguments(Exception):
    """
    An exception that pickles but cannot be unpickled, as only its message is passed back to it.
    """

    def __init__(self, a, b):
        super().__init__(f"{a} {b}")


def raise_two_arguments(_):
    raise TwoArguments(1, 2)


def _healthy():
    pool = _pool()
    squares = pool.map(slow_square, range(20))
    sums = pool.starmap(add, [(1, 2), (3, 4)])
    empty = pool.map(slow_square, [])
    with pytest.raises(mp.TimeoutError, match="raised by the job"):
        pool.map(raise_timeout, [1])
    pool.close()
    pool.join()
    with pytest.raises(ValueError, match="not running"):
        pool.map(slow_square, [1])
    return squares, sums, empty, mp.active_children()


def test_results_are_those_of_a_plain_pool(fresh_interpreter):
    squares, sums, empty, workers = fresh_interpreter(_healthy, timeout=TIMEOUT)

    assert squares == [value**2 for value in range(20)]
    assert sums == [3, 7]
    assert empty == []
    assert workers == []


def _slower_than_the_check_interval():
    from autofit.non_linear.parallel import watched

    watched.WORKER_CHECK_INTERVAL = 0.01
    pool = _pool()
    results = pool.map(slow_square, range(6))
    pool.terminate()
    return results


def test_slow_jobs_are_waited_for(fresh_interpreter):
    results = fresh_interpreter(_slower_than_the_check_interval, timeout=TIMEOUT)

    assert results == [value**2 for value in range(6)]


def _killed_while_working():
    pool = _pool()
    start = time.monotonic()
    with pytest.raises(JobError, match="ForkPoolWorker.*exit code -9"):
        pool.map(kill_if_one, range(8))
    pool.join()
    with pytest.raises(ValueError):
        pool.map(kill_if_one, [0])
    return time.monotonic() - start, len(mp.active_children())


def _result_cannot_be_unpickled():
    pool = _pool()
    start = time.monotonic()
    with pytest.raises(JobError, match="could not be unpickled"):
        pool.map(raise_two_arguments, [1])
    pool.join()
    return time.monotonic() - start, len(mp.active_children())


@pytest.mark.parametrize(
    "function", [_killed_while_working, _result_cannot_be_unpickled]
)
def test_a_result_that_cannot_arrive_raises(fresh_interpreter, function):
    seconds, workers = fresh_interpreter(function, timeout=TIMEOUT)

    assert seconds < STOPPED
    assert workers == 0


def _kill_idle_workers(pool):
    """
    Kill every idle worker. One of them holds the lock of the job queue, which is never released.
    """
    _stop_blocks()
    pool.map(slow_square, range(4))
    time.sleep(0.5)
    for worker in list(pool._workers):
        os.kill(worker.pid, signal.SIGKILL)
    for worker in list(pool._workers):
        while worker.exitcode is None:
            time.sleep(0.01)


def _killed_while_idle():
    pool = _pool()
    _kill_idle_workers(pool)
    start = time.monotonic()
    with pytest.raises(JobError, match="2 of the pool's 2 worker processes died"):
        pool.map(slow_square, range(4))
    return time.monotonic() - start, len(mp.active_children())


def _killed_while_idle_and_not_yet_replaced():
    """
    The pool has no workers at all for a moment while it replaces them, and cannot take jobs then.
    """
    pool = _pool()
    _kill_idle_workers(pool)

    def map_async(*_):
        raise ZeroDivisionError("the pool has no workers")

    pool.pool.map_async = map_async
    start = time.monotonic()
    with pytest.raises(JobError, match="2 of the pool's 2 worker processes died"):
        pool.map(slow_square, range(4))
    return time.monotonic() - start, len(mp.active_children())


def _killed_before_a_successful_close():
    pool = _pool()
    _kill_idle_workers(pool)
    start = time.monotonic()
    pool.close()
    pool.join()
    return time.monotonic() - start, len(mp.active_children())


def _killed_and_not_replaced_before_a_successful_close():
    """
    The pool closes before it notices that its workers have died, so no worker is left to wait for.
    Python cleans the pool up when it is deleted, which needs the lock that a dead worker held.
    """
    import gc
    import multiprocessing.pool

    multiprocessing.pool.Pool._maintain_pool = staticmethod(lambda *_: None)

    pool = _pool()
    _kill_idle_workers(pool)
    start = time.monotonic()
    pool.close()
    pool.join()
    del pool
    gc.collect()
    return time.monotonic() - start, len(mp.active_children())


def _block_sigterm():
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})


def _worker_ignores_sigterm():
    _stop_blocks()
    pool = _pool(initializer=_block_sigterm)
    pool.map(slow_square, range(4))
    start = time.monotonic()
    pool.terminate()
    pool.join()
    return time.monotonic() - start, len(mp.active_children())


@pytest.mark.parametrize(
    "function",
    [
        _killed_while_idle,
        _killed_while_idle_and_not_yet_replaced,
        _killed_before_a_successful_close,
        _killed_and_not_replaced_before_a_successful_close,
        _worker_ignores_sigterm,
    ],
)
def test_the_pool_stops(fresh_interpreter, function):
    seconds, workers = fresh_interpreter(function, timeout=TIMEOUT)

    assert seconds < STOPPED
    assert workers == 0


def _workers_that_retire():
    pool = _pool(maxtasksperchild=1)
    results = [pool.map(slow_square, range(4)) for _ in range(3)]
    pool.terminate()
    return results


def test_workers_that_retire_are_not_dead(fresh_interpreter):
    results = fresh_interpreter(_workers_that_retire, timeout=TIMEOUT)

    assert results == [[0, 1, 4, 9]] * 3


@pytest.mark.parametrize("total_jobs", [0, 1, 8, 9, 100])
@pytest.mark.parametrize("method", ["map", "starmap"])
def test_chunks_are_those_of_the_pool_also_while_it_has_no_worker(method, total_jobs):
    class Pool:
        """Records the chunk size. Its two workers retire once it is watched."""

        def __init__(self):
            self._pool = [SimpleNamespace(exitcode=None) for _ in range(2)]

        def _check_running(self):
            pass

        def map_async(self, func, iterable, chunksize):
            self.chunksize = chunksize
            return SimpleNamespace(ready=lambda: True, get=lambda: list(iterable))

        starmap_async = map_async

    pool = Pool()
    watched = WatchedPool(pool)
    pool._pool.clear()

    jobs = iter(range(total_jobs))
    assert getattr(watched, method)(None, jobs) == list(range(total_jobs))
    # The rule of `multiprocessing.Pool` for two workers.
    chunksize, extra = divmod(total_jobs, 2 * 4)
    assert pool.chunksize == chunksize + bool(extra)
