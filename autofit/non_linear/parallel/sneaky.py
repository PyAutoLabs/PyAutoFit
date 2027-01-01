import cProfile
import logging
import warnings
import multiprocessing as mp
import os
from queue import Empty
from typing import Iterable, Optional, Callable

from autonerves import conf

from autofit.non_linear.paths.abstract import AbstractPaths
from autofit.non_linear.status.signals import exit_held
from .context import fork_context
from .process import (
    AbstractJob,
    Process,
    StopCommand,
    _PickledResult,
    dead_worker_error,
)
from .threads import starting_workers, wrap_initializer

logger = logging.getLogger(__name__)

# How long, in seconds, `SneakyPool.map` waits for a result before it checks that every
# worker is alive. A result that arrives sooner is returned at once.
WORKER_CHECK_INTERVAL = 1.0


def _is_likelihood_function(function) -> bool:
    """
    Is the function a callable used to evaluate likelihood?

    Naturally in Autofit this would be a child of the Fitness class.
    In Dynesty the likelihood function is wrapped in _function_wrapper
    and called 'loglikelihood'

    Parameters
    ----------
    function
        Some object

    Returns
    -------
    Is the object a log likelihood function?
    """
    from autofit.non_linear.fitness import Fitness
    from dynesty.dynesty import _function_wrapper
    from emcee.ensemble import _FunctionWrapper

    return any(
        [
            isinstance(function, Fitness),
            isinstance(function, _function_wrapper)
            and function.name == "loglikelihood",
            isinstance(function, _FunctionWrapper),
        ]
    )


class SneakyJob(AbstractJob):
    def __init__(self, function, *args):
        """
        A job performed on a process.

        If the function is the log likelihood function then it is set to None.

        If the log likelihood function is in the args, it is filtered from the args,
        but its index retained.

        This prevents large amounts of data comprised in an Analysis class from being
        copied over to processes multiple times.

        Parameters
        ----------
        function
            Some function to which a pool.map has been applied
        args
            The arguments to that function
        """

        super().__init__()
        if _is_likelihood_function(function):
            self.function = None
        else:
            self.function = function

        self.args = list()
        self.fitness_index = None

        for i, arg in enumerate(args):
            if _is_likelihood_function(arg):
                if self.fitness_index is not None:
                    raise AssertionError(
                        f"Two arguments of type NonLinear.Fitness passed to {function.__name__}"
                    )
                self.fitness_index = i
            else:
                self.args.append(arg)

    @property
    def is_not_fitness(self) -> bool:
        """
        If the map is not being applied to a fitness function and a fitness
        function is not one of the arguments then this map need not be sneaky
        """
        return self.function is not None and self.fitness_index is None

    def perform(self, likelihood_function):
        """
        Computes the log likelihood. The likelihood function
        is passed from a copy associated with the current process.

        Depending on whether the likelihood function itself is
        being mapped, or some function mapped onto the likelihood
        function as an argument, the likelihood function will be
        called or added to the arguments.

        Parameters
        ----------
        likelihood_function
            A likelihood function associated with the processes
            to avoid copying data for every single function call

        Returns
        -------
        The log likelihood
        """
        if self.function is None:
            return likelihood_function(self.args)
        if self.is_not_fitness:
            return self.function(self.args)
        args = (
            self.args[: self.fitness_index]
            + [likelihood_function]
            + self.args[self.fitness_index :]
        )
        return self.function(args)


class SneakyProcess(Process):
    def __init__(
        self,
        name: str,
        paths: AbstractPaths,
        initializer=None,
        initargs=None,
        job_args=tuple(),
    ):
        """
        Each SneakyProcess creates its own queue to avoid locking during
        highly parallel optimisations.
        """

        super().__init__(
            name,
            job_queue=fork_context().Queue(),
            initializer=initializer,
            initargs=initargs,
            job_args=job_args,
        )
        self.paths = paths

    def run(self):
        """
        Run this process, completing each job in the job_queue and
        passing the result to the queue.

        The process continues to execute until a StopCommand is passed.
        This occurs when the SneakyMap goes out of scope.

        If `profiling.parallel_profile` is on in the general config, the process is
        profiled and its profile is written to the `profile` folder of the search's
        output when it stops.
        """

        parallel_profile = conf.instance["general"]["profiling"]["parallel_profile"]

        if parallel_profile:
            pr = cProfile.Profile()
            pr.enable()

        self._init()
        self.logger.debug("starting")
        while True:
            job = self.job_queue.get()
            if job is StopCommand:
                self.logger.debug("StopCommand found")
                break
            try:
                result = job.perform(*self.job_args)
            except Exception as e:
                self.logger.exception(e)
                result = e
            self.queue.put(_PickledResult.from_result(result, job))
        self.logger.debug("terminating process {}".format(self.name))
        self.job_queue.close()

        if parallel_profile:
            try:
                os.makedirs(self.paths.profile_path)
            except FileExistsError:
                pass

            sneaky_path = self.paths.profile_path / f"sneaky_{self.pid}.prof"

            pr.dump_stats(sneaky_path)
            pr.disable()


class SneakyPool:
    def __init__(
        self,
        processes: int,
        fitness,
        paths: AbstractPaths,
        initializer=None,
        initargs=None,
    ):
        """
        Implements the same interface as multiprocessing's pool,
        but associates the fitness object with each process to
        prevent data being copies to each process for every function
        call.

        Parameters
        ----------
        processes
            The number of cores to be used simultaneously.
        fitness
            A class comprising data and a model which can be used
            to evaluate the likelihood of a live point
        initializer
        initargs
        """
        # Warm the likelihood up in the parent first, so lazily initialised native
        # libraries (numba's import and first LLVM compile) are not initialised by
        # every forked process at once (`Fitness.prepare_for_fork`). Every SneakyPool
        # -- `PoolFactory.sneaky` and the initializer's -- passes through here.
        prepare = getattr(fitness, "prepare_for_fork", None)

        if processes > 1 and prepare is not None:
            prepare()

        # Each process caps its BLAS threads before it runs its own initializer.
        initializer, initargs = wrap_initializer(initializer, initargs, processes)

        logger.info(f"Creating pool with {processes} processes")
        self._processes = [
            SneakyProcess(
                str(number),
                paths=paths,
                initializer=initializer,
                initargs=initargs,
                job_args=(fitness,),
            )
            for number in range(processes)
        ]
        self._closed = False
        try:
            with starting_workers(processes), exit_held():
                for process in self.processes:
                    process.start()
        except BaseException:
            # The caller does not get this pool, so nothing else stops its processes.
            self._processes = [p for p in self._processes if p.pid is not None]
            self.terminate()
            self.join()
            raise

    @property
    def processes(self):
        return self._processes

    def map(self, function, args_list, log_info : bool = True):
        """
        Execute the function with the given arguments across all of the
        processes. The likelihood  argument is removed from each args in
        the args_list.

        Results are yielded in the order of the args_list, like the builtin `map` and
        `multiprocessing.Pool.map`: callers pair each result with its arguments by position.

        A `JobError` is raised if a worker process dies, or if a result cannot be pickled
        back from one.

        One case can still block: a worker killed part way through sending back a result too
        large for its pipe (about 64 KB), because the read has then started.

        Parameters
        ----------
        function
            Some function
        args_list
            An iterable of iterables of arguments passed to the function

        Yields
        ------
        Results from the function evaluation
        """
        if self._closed:
            raise ValueError("Pool not running")

        jobs = [
            SneakyJob(
                function, *((args,) if not isinstance(args, Iterable) else tuple(args))
            )
            for args in args_list
        ]

        if log_info:
            logger.info(f"Running {len(jobs)} jobs across {self.processes} processes")

        for i, job in enumerate(jobs):
            process = self.processes[i % len(self.processes)]
            process.job_queue.put(job)

        # Job i went to process i % n and each process returns its results in the order it
        # was given its jobs, so reading the queues in the same rotation restores the order
        # of the args_list. Every result is read before any is yielded or raised, so none is
        # left in a queue to be mistaken for a result of the next map.
        pickled_results = [
            self._next_result(self.processes[i % len(self.processes)])
            for i in range(len(jobs))
        ]
        results = [result.load() for result in pickled_results]

        logger.debug("All jobs complete")

        for result in results:
            if isinstance(result, Exception):
                raise result

        yield from results

    def _next_result(self, process: SneakyProcess) -> _PickledResult:
        """
        The next result in a worker's queue, waiting for it as long as every worker is alive.

        A worker that is killed (e.g. by the operating system when memory runs out) never
        returns the job it was running nor those queued for it, so waiting on its queue
        alone would block forever.
        """
        while True:
            try:
                return process.queue.get(timeout=WORKER_CHECK_INTERVAL)
            except Empty:
                self._check_workers_alive()

    def _check_workers_alive(self):
        """
        Raise a `JobError`, stopping the workers which are left, if any worker has exited.

        Workers only exit once the pool is closed, so one found dead during a map was
        killed or crashed.
        """
        dead = [process for process in self.processes if process.exitcode is not None]

        if not dead:
            return

        self.terminate()

        raise dead_worker_error(dead, total=len(self.processes))

    def close(self):
        """
        Tell each process to finish the jobs it has been given and then exit. No more jobs
        can be mapped. Idempotent.
        """
        if self._closed:
            return
        self._closed = True

        logger.debug("Closing processes...")
        for process in self.processes:
            process.job_queue.put(StopCommand)

    def terminate(self):
        """
        Stop each process at once, without finishing the jobs it has been given.

        The processes are killed rather than sent SIGTERM: during a fit they inherit its
        Python SIGTERM handler (`autofit.non_linear.status.signals`), which does not run while
        a process is blocked reading its job queue, so `join` could wait for it forever. Each
        process has its own queues, which are not used again, so none is left corrupted.
        """
        self._closed = True

        logger.debug("Terminating processes...")
        for process in self.processes:
            # Jobs no process will read must not block interpreter exit while the queue's
            # feeder thread waits to flush them.
            process.job_queue.cancel_join_thread()
            process.kill()

    def join(self):
        """
        Wait for each process to exit, after `close` or `terminate`.
        """
        logger.debug("Joining processes...")
        for process in self.processes:
            process.join()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Shut the pool down: `close` on success, `terminate` if the block raised.
        """
        if exc_type is None:
            self.close()
        else:
            self.terminate()
        self.join()

    def __del__(self):
        """
        Called when the pool goes out of scope.

        A fallback for a pool its owner did not shut down: tell each process to exit and
        then join each process with a timeout of half a second.
        """
        if self._closed:
            return

        self.close()

        for process in self.processes:
            try:
                process.join(0.5)
            except Exception as e:
                logger.exception(e)
