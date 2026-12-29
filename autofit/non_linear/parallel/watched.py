import logging
import math
import threading

from .process import JobError, dead_worker_error

logger = logging.getLogger(__name__)

# How long, in seconds, `WatchedPool.map` waits for its results before it checks that every
# worker is alive. Results that arrive sooner are returned at once.
WORKER_CHECK_INTERVAL = 1.0

# How long, in seconds, a pool that is being stopped may take before its workers are killed.
TERMINATE_TIMEOUT = 2.0


def is_result_lost(pool, result) -> bool:
    """
    Whether the thread which receives the results of a `multiprocessing.Pool` has ended, so
    that `result` can never arrive. It ends if a result, or the exception a job raised, cannot
    be unpickled.
    """
    receiver = getattr(pool, "_result_handler", None)
    return receiver is not None and not receiver.is_alive() and not result.ready()


def lost_result_error() -> JobError:
    """
    The `JobError` for a pool whose results can no longer be received (`is_result_lost`).
    """
    return JobError(
        "A worker process of the pool returned a result, or raised an exception, that "
        "could not be unpickled, so the pool cannot continue. The error that unpickling "
        "raised is usually printed above. number_of_cores=1 uses no worker processes and shows "
        "the underlying error."
    )


class WatchedPool:
    def __init__(self, pool):
        """
        A `multiprocessing.Pool` which raises when one of its workers dies, instead of
        waiting forever.

        `multiprocessing.Pool` replaces a worker that dies (e.g. killed by the operating
        system when memory runs out), but never returns the job that worker was running, so
        `Pool.map` never ends. Stopping such a pool can block too, because a dead worker
        never releases a queue lock it held.

        `Pool.map` also never ends if a job's result cannot be unpickled here (e.g. it raised
        an exception whose constructor takes other arguments than its message), because that
        ends the thread which receives the results. This raises too.

        `map` and `starmap` give the jobs to the pool exactly as its own methods do, so the
        results and their order are the same. Every other attribute (e.g. `imap`, `apply`)
        is the pool's own and is not watched. Nor are the workers that replace the retired
        ones of a pool built with `maxtasksperchild`, which no search uses.

        Parameters
        ----------
        pool
            The `multiprocessing.Pool`, which this object takes over: it must only be
            stopped through this object.
        """
        self.pool = pool
        self._stopped = False

        # The pool drops a dead worker from its own list as it replaces it, so the workers it
        # started with are kept here to be checked.
        self._workers = list(getattr(pool, "_pool", ()))

    def __getattr__(self, name):
        # Only reached for a name this object does not have.
        if name == "pool":
            raise AttributeError(name)
        return getattr(self.pool, name)

    def map(self, func, iterable, chunksize=None):
        """
        `multiprocessing.Pool.map`, raising a `JobError` if a worker process has died.
        """
        return self._get(self.pool.map_async, func, *self._jobs(iterable, chunksize))

    def starmap(self, func, iterable, chunksize=None):
        """
        `multiprocessing.Pool.starmap`, raising a `JobError` if a worker process has died.
        """
        return self._get(self.pool.starmap_async, func, *self._jobs(iterable, chunksize))

    def _jobs(self, iterable, chunksize):
        """
        The jobs, and the number of them a worker is given at a time.

        This is the pool's own default (four chunks per worker), but of the number of workers
        it was made with: it has none for a moment if all of them retire together, and its own
        default is then a `ZeroDivisionError`.
        """
        if not hasattr(iterable, "__len__"):
            iterable = list(iterable)
        if chunksize is None:
            chunksize = math.ceil(len(iterable) / (len(self._workers) * 4))
        return iterable, chunksize

    def _get(self, submit, *args):
        """
        The value of the `AsyncResult` that `submit(*args)` returns, waiting for it as long as
        every worker is alive.
        """
        # The workers are checked before the pool is given the jobs: while it replaces dead
        # workers it can have none, and then raises a `ZeroDivisionError`.
        self.pool._check_running()
        self._check_workers_alive()

        result = submit(*args)
        while not result.ready():
            result.wait(WORKER_CHECK_INTERVAL)
            if not result.ready():
                self._check_workers_alive()
                self._check_results_received(result)
        return result.get()

    def _dead_workers(self):
        """
        The workers that have exited, other than those which finished their work: a pool built
        with `maxtasksperchild` retires its workers, which then exit with code 0.
        """
        retires = getattr(self.pool, "_maxtasksperchild", None) is not None
        return [
            worker
            for worker in self._workers
            if worker.exitcode is not None and not (retires and worker.exitcode == 0)
        ]

    def _check_workers_alive(self):
        """
        Stop the pool and raise a `JobError` if any worker has died.
        """
        dead = self._dead_workers()
        if dead:
            self.terminate()
            raise dead_worker_error(dead, total=len(self._workers))

    def _check_results_received(self, result):
        """
        Stop the pool and raise a `JobError` if `result` can never arrive.
        """
        if is_result_lost(self.pool, result):
            self.terminate()
            raise lost_result_error()

    def close(self):
        """
        Let the workers finish the jobs they have been given and then exit.
        """
        self.pool.close()

    def terminate(self):
        """
        Stop the workers without finishing the jobs they have been given, and wait for them to
        exit. Idempotent, and never blocks for long.

        `multiprocessing.Pool.terminate` blocks forever if a dead worker held a queue lock, or if
        a worker does not act on SIGTERM, and leaves the workers running if it raises. So it
        runs in a thread, and workers left after it, or after `TERMINATE_TIMEOUT`, are killed.
        """
        if self._stopped:
            return
        self._stopped = True

        def stop():
            self.pool.terminate()
            self.pool.join()

        thread = _Call(stop)
        thread.join(TERMINATE_TIMEOUT)

        if thread.is_alive() or thread.error is not None:
            workers = {*self._workers, *getattr(self.pool, "_pool", ())}
            for worker in workers:
                worker.kill()
            thread.join(TERMINATE_TIMEOUT)
            for worker in workers:
                worker.join(TERMINATE_TIMEOUT)

        if thread.error is not None:
            logger.debug("Stopping a pool raised", exc_info=thread.error)

    def join(self):
        """
        Wait for the workers to exit, after `close` or `terminate`.

        If a worker died the pool is terminated: every job has been returned by now, so nothing
        is lost. The dead worker can stop the others from being told to exit. Even if none is
        left, a queue lock it held would block Python forever once it cleans the pool up.
        """
        if self._stopped:
            return

        thread = _Call(self.pool.join)

        while True:
            thread.join(WORKER_CHECK_INTERVAL)
            if any(worker.exitcode for worker in self._workers):
                logger.warning(
                    "A worker process of the pool died after returning its results. The "
                    "results are complete; the remaining workers are being stopped."
                )
                self.terminate()
                return
            if not thread.is_alive():
                break

        if thread.error is not None:
            raise thread.error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.terminate()


class _Call(threading.Thread):
    def __init__(self, function):
        """
        Call a function in a daemon thread, which cannot stop the interpreter from exiting,
        keeping the exception it raises in `error`.
        """
        super().__init__(daemon=True)
        self.function = function
        self.error = None
        self.start()

    def run(self):
        try:
            self.function()
        except Exception as e:
            self.error = e
