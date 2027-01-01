import copy
import functools
import importlib.util
import json
import multiprocessing
import os
import time
from functools import partial

import numpy as np
import pytest

import autofit as af
from autofit.non_linear.parallel import threads
from autonerves.conf import with_config

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

# The regression test below runs a real `search.fit`, which imports the
# `nautilus` sampler; it ships via the `[optional]` extras. Envs installed
# without those extras must skip rather than fail with
# `No module named 'nautilus'` — the other tests here only read config.
requires_nautilus = pytest.mark.skipif(
    importlib.util.find_spec("nautilus") is None,
    reason="requires nautilus-sampler (installed via the [optional] extras)",
)


@pytest.mark.parametrize(
    "steps, limit, expected_budgets, expected_updates, reason",
    [
        ([(40, True)], None, [300], 0, None),
        ([(320, False), (360, True)], None, [300, 620], 1, None),
        ([(320, False), (640, False)], 600, [300, 600], 1, "n_like_max"),
        ([(300, False)], 300, [300], 0, "n_like_max"),
        ([(300, True)], 300, [300], 0, None),
        ([(0, False)], None, [300], 0, None),
    ],
)
def test__completion_and_likelihood_budgets(
    monkeypatch, steps, limit, expected_budgets, expected_updates, reason
):
    """Convergence ends immediately; incomplete chunks advance by real calls."""
    search = af.Nautilus(
        name="completion_budget", n_live=10,
        iterations_per_full_update=300, n_like_max=limit,
    )
    updates = []
    monkeypatch.setattr(search, "perform_update", lambda **kw: updates.append(kw))

    class Sampler:
        n_like = 0
        n_live = 10
        log_z = 0.0

        def __init__(self):
            self.budgets = []

        def run(self, **kwargs):
            assert "timeout" not in kwargs
            self.budgets.append(kwargs["n_like_max"])
            self.n_like, converged = steps[len(self.budgets) - 1]
            return converged

        def posterior(self):
            raise AssertionError("Posterior sample count is not a call budget")

    sampler = Sampler()
    assert search.call_search(sampler, None, None, None) is sampler
    assert search.samples_info_from(sampler).get("termination_reason") == reason
    assert sampler.budgets == expected_budgets
    assert len(updates) == expected_updates
    assert all(update["during_analysis"] for update in updates)


@pytest.mark.parametrize(
    "update_duration, expected_timeouts", [(2.0, [10.0, 5.0]), (7.0, [10.0])]
)
def test__timeout_uses_one_deadline_across_chunks(
    monkeypatch, update_duration, expected_timeouts
):
    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    elapsed = 0.0
    monkeypatch.setattr(nautilus_search, "monotonic", lambda: elapsed)
    search = af.Nautilus(
        name="timeout", n_live=10, iterations_per_full_update=300, timeout=10
    )
    timeouts = []

    class Sampler:
        n_like = 0
        n_live = 10
        log_z = 0.0

        def run(self, *, timeout, n_like_max, **kwargs):
            nonlocal elapsed
            timeouts.append(timeout)
            if len(timeouts) == 1:
                self.n_like = n_like_max
                elapsed += 3.0
            else:
                self.n_like += 20
                elapsed += timeout
            return False

    def update(sampler):
        nonlocal elapsed
        elapsed += update_duration

    sampler = search.call_search(Sampler(), None, None, None, update=update)
    assert timeouts == expected_timeouts
    assert search.samples_info_from(sampler)["termination_reason"] == "timeout"


@requires_nautilus
@with_config("general", "output", "samples_to_csv", value=True)
@pytest.mark.parametrize("batches, force_x1_cpu", [(0, False), (1, False), (1, True)])
def test__real_timeout_returns_or_reports_empty_posterior(
    tmp_path, monkeypatch, batches, force_x1_cpu
):
    import nautilus.sampler
    from autofit.conf import instance

    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
    monkeypatch.setattr(instance, "output_path", str(tmp_path))
    # The real sampler reads time() at entry and before each batch.
    clock = iter([0.0] * (1 + batches) + [100.0])
    monkeypatch.setattr(nautilus.sampler, "time", lambda: next(clock))

    search = af.Nautilus(
        name="timeout_fit",
        timeout=10,
        n_live=20,
        n_batch=10,
        seed=1,
        verbose=False,
        force_x1_cpu=force_x1_cpu,
    )
    fit_args = dict(model=_vector_model(2), analysis=_VectorGaussianAnalysis(2))
    if batches == 0:
        with pytest.raises(af.exc.SearchBudgetExceeded) as error:
            search.fit(**fit_args)
        assert error.value.termination_reason == "timeout"
        assert not search.paths.is_complete
        fit_args["model"].x0 = af.UniformPrior(lower_limit=0.0, upper_limit=2.0)
    else:
        result = search.fit(**fit_args)
        assert result.samples.samples_info["termination_reason"] == "timeout"
        assert result.samples.samples_info["total_samples"] == 10
        info_file = search.paths.open_result() / "files" / "samples_info.json"
        assert json.loads(info_file.read_text())["termination_reason"] == "timeout"


@pytest.mark.parametrize("limit", [None, float("inf"), 100])
def test__null_paths_likelihood_budget(limit):
    from types import SimpleNamespace
    from autofit.non_linear.paths.null import NullPaths

    search = af.Nautilus(n_like_max=limit)
    assert isinstance(search.paths, NullPaths)
    budget, calls = search.iterations_from(SimpleNamespace(n_like=40))
    assert calls == 40
    assert budget == (100 if limit == 100 else int(1e99))


def test__explicit_params():
    search = af.Nautilus(
        n_live=500,
        n_batch=200,
        f_live=0.05,
        n_eff=1000,
        iterations_per_full_update=501,
        number_of_cores=4,
    )

    assert search.iterations_per_full_update == 501

    assert search.n_live == 500
    assert search.n_batch == 200
    assert search.f_live == 0.05
    assert search.n_eff == 1000
    assert search.number_of_cores == 4

    search = af.Nautilus()

    assert search.n_live == 3000
    assert search.n_batch == 100
    assert search.enlarge_per_dim == 1.1
    assert search.split_threshold == 100
    assert search.n_networks == 4
    assert search.vectorized is False
    assert search.f_live == 0.01
    assert search.n_shell == 1
    assert search.n_eff == 500
    assert search.discard_exploration is False
    assert search.number_of_cores == "auto"


def test__identifier_fields():
    search = af.Nautilus()

    assert "n_live" in search.__identifier_fields__
    assert "n_eff" in search.__identifier_fields__
    assert "n_shell" in search.__identifier_fields__


def test__test_mode():
    search = af.Nautilus()
    search.apply_test_mode()

    assert search.n_like_max == 1


@requires_nautilus
def test__single_core_builds_no_pool(monkeypatch):
    """
    number_of_cores=1 must not construct a multiprocessing pool: nautilus
    treats pool=None as fully serial, whereas a Pool(1) object forces every
    likelihood call into a forked worker — which deadlocks in XLA compilation
    when the likelihood touches JAX (#1442).
    """
    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    def no_fork_context():
        raise AssertionError(
            "fork_context must not be used when number_of_cores == 1"
        )

    monkeypatch.setattr(nautilus_search, "fork_context", no_fork_context)
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

    model = af.Model(af.ex.Gaussian)
    analysis = af.ex.Analysis(
        data=np.full(100, 5.0),
        noise_map=np.full(100, 1.0),
    )

    search = af.Nautilus(
        name="nautilus_single_core",
        unique_tag="single_core_no_pool_test",
        n_live=10,
        number_of_cores=1,
    )

    search.fit(model=model, analysis=analysis)


@requires_nautilus
def test__multi_core_passes_watched_sampler_pool(monkeypatch):
    """
    number_of_cores > 1 must hand nautilus the tuple `(pool_l, pool_s)`, two
    wrappers of the one fork pool: `_LikelihoodWorkerPool` for the likelihoods,
    whose `map` dispatches nautilus's `likelihood_worker` so the `Fitness` is not
    pickled into every task chunk (#1547), and `_SamplerWorkerPool` for nautilus's
    own calculations, which would otherwise run in this process while the workers
    idle.

    Neither may be the plain pool: a worker that dies mid-fit is replaced by
    `multiprocessing.Pool` but its task is never re-issued, so `map` blocks
    forever and the fit hangs (#1547).

    One core has no workers, so `pool_l` is None, but the same `pool_s` jobs run
    in this process so that a seeded fit does not depend on the number of cores.
    """
    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    class StopFit(Exception):
        pass

    captured = {}

    class StubPool:
        _processes = 2
        # `_LikelihoodWorkerPool` reads the pool's worker list at construction
        # to capture the workers its watchdog checks; an empty list simply
        # gives it nothing to watch.
        _pool = []

        def close(self):
            captured["closed"] = True

        def terminate(self):
            captured["terminated"] = True

        def join(self):
            captured["joined"] = True

    class StubSampler:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            raise StopFit

    class StubContext:
        def Pool(self, number_of_cores, initializer=None, initargs=()):
            captured["number_of_cores"] = number_of_cores
            captured["initializer"] = initializer
            captured["initargs"] = initargs
            return StubPool()

    monkeypatch.setattr(nautilus_search, "fork_context", lambda: StubContext())
    monkeypatch.setattr(
        af.Nautilus, "sampler_cls", property(lambda self: StubSampler)
    )
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

    model = af.Model(af.ex.Gaussian)
    analysis = af.ex.Analysis(
        data=np.full(100, 5.0),
        noise_map=np.full(100, 1.0),
    )

    search = af.Nautilus(
        name="nautilus_multi_core",
        unique_tag="multi_core_sampler_pool_test",
        n_batch=2000,
        n_live=10,
        number_of_cores=2,
    )

    with pytest.raises(StopFit):
        search.fit(model=model, analysis=analysis)

    assert captured["number_of_cores"] == 2
    # The worker caps its threads, then runs the search's own initializer.
    assert captured["initializer"] is threads._initialize_worker
    _, initializer, initargs = captured["initargs"]
    assert initializer is nautilus_search._initialize_worker
    assert len(initargs) == 1

    pool = captured["pool"]

    assert isinstance(pool, tuple)
    assert type(pool[0]) is nautilus_search._LikelihoodWorkerPool
    assert pool[0].size == 2
    assert type(pool[1]) is nautilus_search._SamplerWorkerPool
    assert pool[1]._pool is pool[0]._pool
    assert pool[1].size == nautilus_search.SAMPLER_POOL_JOBS
    assert pool[1].n_points_max == 2000

    captured.clear()

    search = af.Nautilus(
        name="nautilus_single_core_pool_kwarg",
        unique_tag="single_core_sampler_pool_test",
        n_live=10,
        number_of_cores=1,
    )

    with pytest.raises(StopFit):
        search.fit(model=model, analysis=analysis)

    pool_l, pool_s = captured["pool"]

    assert pool_l is None
    assert type(pool_s) is nautilus_search._SamplerWorkerPool
    assert pool_s._pool is None
    assert pool_s.size == nautilus_search.SAMPLER_POOL_JOBS
    assert pool_s.n_points_max == nautilus_search.NAUTILUS_NEW_BOUND_DRAW


@requires_nautilus
def test__likelihood_pool_does_not_pickle_fitness(fresh_interpreter):
    """
    `_LikelihoodWorkerPool.map` must ignore the function nautilus maps with and
    dispatch `nautilus.pool.likelihood_worker`, which reads the likelihood from
    the worker-global set by `initialize_worker` at fork time.

    If the mapped function were dispatched instead, `multiprocessing` would
    pickle the bound `Fitness.call_wrap` — and with it the analysis, dataset,
    PSF convolver and sparse operator — into every task chunk, for every
    likelihood call (#1547).
    """
    import multiprocessing

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("requires the fork start method")

    # The workers must fork, to inherit a likelihood that cannot be pickled, so the fork
    # happens in a fresh interpreter rather than this JAX-threaded one (#1828).
    size, result = fresh_interpreter(_map_with_an_unpicklable_likelihood)

    assert size == 2
    assert result == [3, 7]


def _map_with_an_unpicklable_likelihood():
    import multiprocessing

    from nautilus.pool import initialize_worker

    from autofit.non_linear.search.nest.nautilus.search import _LikelihoodWorkerPool

    context = multiprocessing.get_context("fork")
    pool = context.Pool(
        2,
        initializer=initialize_worker,
        initargs=(_UnpicklableLikelihood(),),
    )

    try:
        with _LikelihoodWorkerPool(pool) as wrapper:
            result = wrapper.map(
                _must_not_be_dispatched,
                [(1, 2), (3, 4)],
            )

            return wrapper.size, list(result)
    finally:
        pool.terminate()
        pool.join()


class _UnpicklableLikelihood:
    """
    A stand-in for the `Fitness`: it is inherited by the forked workers, but
    raises if anything tries to pickle it into a task.
    """

    def __getstate__(self):
        raise AssertionError("Fitness must not be pickled")

    def __call__(self, args):
        return sum(args)


def _must_not_be_dispatched(*args):
    raise AssertionError("the mapped function must be ignored")


def _sleepy_likelihood(args):
    """
    A module-level (and therefore picklable) stand-in for the `Fitness`, slow
    enough that a worker can be killed while the map is still in flight.
    """
    import time

    time.sleep(0.2)
    return args


def _brief_likelihood(args):
    """
    As `_sleepy_likelihood`, but only slow enough that a map of 40 outlasts several polls.
    """
    time.sleep(0.02)
    return args


def _ignored(*args):
    raise AssertionError("the mapped function must be ignored")


@requires_nautilus
def test__likelihood_pool_raises_when_worker_dies(monkeypatch):
    """
    A worker that dies mid-`map` must fail the fit, not hang it.

    `multiprocessing.Pool` replaces a dead worker (`_maintain_pool` ->
    `_repopulate_pool`) but never re-issues the task it was running, so a plain
    `Pool.map` blocks to the wall clock — RAL job 342351_0 hung 27 hours this
    way (#1608). `_LikelihoodWorkerPool.map` polls the exit code of every
    worker captured at construction, so the replacement is detectable (the
    count is restored, the original worker stays dead) and raises within
    seconds.
    """
    import multiprocessing
    import os
    import signal
    import threading
    import time

    from nautilus.pool import initialize_worker

    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("requires the fork start method")

    monkeypatch.setattr(nautilus_search, "LIKELIHOOD_POOL_POLL_INTERVAL", 0.1)

    # ``forkserver``, not ``fork``: the likelihood pickles, and forking this (by now
    # JAX-threaded) pytest process can deadlock a worker (PyAutoLabs/PyAutoFit#1828).
    context = multiprocessing.get_context("forkserver")
    pool = context.Pool(
        2,
        initializer=initialize_worker,
        initargs=(_sleepy_likelihood,),
    )

    try:
        wrapper = nautilus_search._LikelihoodWorkerPool(pool)

        victim_pid = pool._pool[0].pid

        killer = threading.Timer(0.3, os.kill, args=(victim_pid, signal.SIGKILL))
        killer.start()

        start = time.time()

        try:
            with pytest.raises(af.exc.SearchException) as error:
                wrapper.map(_ignored, list(range(40)))
        finally:
            killer.cancel()

        elapsed = time.time() - start

        assert elapsed < 5.0

        message = str(error.value)

        assert str(victim_pid) in message
        assert "-9" in message
        assert "multiprocessing.Pool" in message
    finally:
        pool.terminate()
        pool.join()


class _TwoArguments(Exception):
    """
    An exception that pickles but cannot be unpickled, as only its message is passed back to it.
    """

    def __init__(self, a, b):
        super().__init__(f"{a} {b}")


class _RaisesInWorkers(af.ex.Analysis):
    def __init__(self, exception, arguments):
        super().__init__(data=np.ones(20), noise_map=np.full(20, 0.1), use_jax=False)
        self.exception = exception
        self.arguments = arguments
        self.main_pid = os.getpid()

    def log_likelihood_function(self, instance, xp=np):
        if os.getpid() != self.main_pid:
            raise self.exception(*self.arguments)
        return super().log_likelihood_function(instance)


def _error_of_a_fit(exception, arguments):
    """The type and text of the error of a two-core fit, and the workers it leaves."""
    start = time.monotonic()
    try:
        af.Nautilus(name="raises_in_workers", n_live=50, number_of_cores=2).fit(
            model=af.Model(af.ex.Gaussian),
            analysis=_RaisesInWorkers(exception, arguments),
        )
    except Exception as error:
        return (
            type(error).__name__,
            str(error),
            len(multiprocessing.active_children()),
            time.monotonic() - start,
        )


@requires_nautilus
@pytest.mark.parametrize(
    "exception, arguments, name, message",
    [
        (_TwoArguments, (1, 2), "JobError", "could not be unpickled"),
        # `AsyncResult.get` raises the same type if a result is not ready yet.
        (multiprocessing.TimeoutError, ("by a job",), "TimeoutError", "by a job"),
    ],
)
def test__fit_raises_the_error_of_a_worker(
    fresh_interpreter, exception, arguments, name, message
):
    error_name, text, workers, seconds = fresh_interpreter(
        partial(_error_of_a_fit, exception, arguments), timeout=60
    )

    assert error_name == name
    assert message in text
    assert workers == 0
    assert seconds < 30


@requires_nautilus
def test__likelihood_pool_healthy_map_completes(monkeypatch):
    """
    The `map_async` + polling loop must be transparent when nothing dies: the
    results come back complete and in order, across more tasks than workers.
    """
    import multiprocessing

    from nautilus.pool import initialize_worker

    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("requires the fork start method")

    monkeypatch.setattr(nautilus_search, "LIKELIHOOD_POOL_POLL_INTERVAL", 0.05)

    # ``forkserver``, not ``fork``: the likelihood pickles, and forking this (by now
    # JAX-threaded) pytest process can deadlock a worker (PyAutoLabs/PyAutoFit#1828).
    context = multiprocessing.get_context("forkserver")
    pool = context.Pool(
        2,
        initializer=initialize_worker,
        initargs=(_brief_likelihood,),
    )

    try:
        wrapper = nautilus_search._LikelihoodWorkerPool(pool)

        assert list(wrapper.map(_ignored, list(range(40)))) == list(range(40))
    finally:
        pool.terminate()
        pool.join()


@requires_nautilus
def test__multi_core_prepares_the_fitness_before_forking(monkeypatch):
    """
    `fit_multiprocessing` runs the likelihood once in the parent (`Fitness.prepare_for_fork`)
    before it creates the fork pool, so numba's lazy import / first compile is not done by every
    worker at once (PyAutoArray#654: >= 16 workers segfaulted in llvmlite).
    """
    from autofit.non_linear.fitness import Fitness
    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    class StopFit(Exception):
        pass

    events = []

    class StubPool:
        _processes = 2
        _pool = []

        def close(self):
            pass

        def terminate(self):
            pass

        def join(self):
            pass

    class StubSampler:
        def __init__(self, **kwargs):
            raise StopFit

    class StubContext:
        def Pool(self, number_of_cores, initializer=None, initargs=()):
            events.append("pool")
            return StubPool()

    original = Fitness.prepare_for_fork

    def recording_prepare_for_fork(self):
        events.append("prepare")
        original(self)

    monkeypatch.setattr(Fitness, "prepare_for_fork", recording_prepare_for_fork)
    monkeypatch.setattr(nautilus_search, "fork_context", lambda: StubContext())
    monkeypatch.setattr(
        af.Nautilus, "sampler_cls", property(lambda self: StubSampler)
    )
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

    search = af.Nautilus(
        name="nautilus_prepare_for_fork",
        unique_tag="nautilus_prepare_for_fork_test",
        n_live=10,
        number_of_cores=2,
    )

    with pytest.raises(StopFit):
        search.fit(
            model=af.Model(af.ex.Gaussian),
            analysis=af.ex.Analysis(
                data=np.full(100, 5.0), noise_map=np.full(100, 1.0)
            ),
        )

    assert events[:2] == ["prepare", "pool"]


class _FakeWorker:
    def __init__(self, pid, exitcode):
        self.pid = pid
        self.exitcode = exitcode


class _FakePool:
    """A pool double exposing only what the dead-worker watchdog reads."""

    def __init__(self, workers):
        self._pool = workers
        self._processes = len(workers)
        self.terminated = False

    def terminate(self):
        self.terminated = True


def _watchdog_message(exitcode):
    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    pool = _FakePool([_FakeWorker(101, None), _FakeWorker(102, None)])
    wrapper = nautilus_search._LikelihoodWorkerPool(pool)

    pool._pool[1].exitcode = exitcode

    with pytest.raises(af.exc.SearchException) as error:
        wrapper._check_workers_alive()

    assert pool.terminated

    return str(error.value)


def test__likelihood_pool__sigsegv_names_native_library_initialisation():
    message = _watchdog_message(exitcode=-11)

    assert "pid 102" in message
    assert "segmentation fault" in message
    assert "numba" in message
    assert "prepare_for_fork" in message
    assert "number_of_cores=1" in message
    assert "report it" in message


def test__likelihood_pool__other_deaths_keep_the_generic_message():
    for exitcode in (-9, 1):
        message = _watchdog_message(exitcode=exitcode)

        assert "pid 102" in message
        assert "multiprocessing.Pool" in message
        assert "segmentation fault" not in message


# --- nautilus's own calculations on the worker pool: training and drawing ---


def _corner_likelihood(x):
    return -0.5 * float(np.sum(((np.asarray(x) - 0.5) / 0.05) ** 2))


def _identity(x):
    return x


def _nautilus_bound():
    """
    A real nautilus bound around the peak of `_corner_likelihood`.

    It is computed once. Drawing changes a bound, so each caller has a copy, whose random
    numbers start where those of a newly computed one do.
    """
    return copy.deepcopy(_computed_nautilus_bound())


@functools.lru_cache(maxsize=None)
def _computed_nautilus_bound():
    from nautilus.bounds.neural import NautilusBound

    points = np.random.default_rng(0).random((400, 3))
    log_l = np.array([_corner_likelihood(point) for point in points])

    return NautilusBound.compute(
        points,
        log_l,
        np.sort(log_l)[-100],
        np.log(0.25),
        n_networks=1,
        neural_network_kwargs={"max_iter": 5},
        rng=np.random.default_rng(1),
    )


class _RecordingPool:
    """
    A `pool_s` which records what nautilus maps over it and runs it in turn.
    """

    size = 24

    def __init__(self):
        self.calls = []

    def map(self, func, iterable):
        items = list(iterable)
        self.calls.append((func, items))
        return [copy.deepcopy(func)(item) for item in items]


@requires_nautilus
def test__nautilus_pooled_draw_has_the_expected_form():
    """
    Pins the private nautilus call that `_SamplerWorkerPool` trims. If this fails
    for a new nautilus version, re-read `NautilusBound.sample` and every call of it
    in `nautilus/sampler.py` before adding the version to
    `NAUTILUS_TRIMMED_DRAW_VERSIONS`: a draw trimmed below what nautilus needs
    corrupts the shell volumes, and so the evidence.
    """
    import inspect
    from functools import partial

    import nautilus
    from nautilus import sampler as nautilus_sampler
    from nautilus.bounds.neural import NautilusBound
    from nautilus.pool import NautilusPool

    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    assert nautilus.__version__ in nautilus_search.NAUTILUS_TRIMMED_DRAW_VERSIONS

    jobs = nautilus_search.SAMPLER_POOL_JOBS
    recorder = _RecordingPool()
    bound = _nautilus_bound()

    bound.sample(1000, return_points=False, pool=NautilusPool(recorder))
    bound.sample(len(bound.points) + 24000, return_points=False, pool=NautilusPool(recorder))

    for (func, items), n_points in zip(recorder.calls, (10000 // jobs + 1, 1001)):
        assert isinstance(func, partial)
        assert func.func.__func__ is NautilusBound._reset_and_sample
        assert func.func.__self__ is bound
        assert func.args == (n_points,)
        assert not func.keywords
        assert len(items) == jobs
        assert all(isinstance(item, np.random.Generator) for item in items)
        assert nautilus_search._is_nautilus_pooled_draw(func)

    # The two calls which draw through `pool_s`, and the points each needs.
    source = inspect.getsource(nautilus_sampler)
    assert source.count("pool=self.pool_s") == 3
    assert "bound.sample(1000, return_points=False, pool=self.pool_s)" in source
    assert "self.n_batch - n_sample, pool=self.pool_s)" in source


@requires_nautilus
@pytest.mark.parametrize("n_batch", [100, 3000, 25000])
def test__sampler_pool__trimmed_draw_returns_every_point_nautilus_needs(n_batch):
    from nautilus.pool import NautilusPool

    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    bound = _nautilus_bound()
    pool = nautilus_search._SamplerWorkerPool(None, n_batch=n_batch)

    for n_points in (1000, n_batch):
        assert len(bound.sample(n_points, pool=NautilusPool(pool))) == n_points

    # Every candidate is accounted for, which is what the bound's volume rests on.
    assert bound.n_sample % 1000 == 0
    accepted = bound.n_sample - bound.n_reject
    assert accepted == len(bound.points) + 1000 + n_batch

    assert not pool._warned


@requires_nautilus
def test__sampler_pool__trims_the_draw():
    from functools import partial

    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    bound = _nautilus_bound()
    pool = nautilus_search._SamplerWorkerPool(None, n_batch=100)

    def trimmed_to(n_points):
        func = pool._trimmed(partial(bound._reset_and_sample, n_points))
        assert func.func is nautilus_search._draw_points
        return func.args[1]

    assert trimmed_to(417) == 42
    # More than nautilus's minimum means that it needs more, so it is not trimmed.
    assert trimmed_to(1001) == 1001


@requires_nautilus
@pytest.mark.parametrize("change", ["version", "signature", "arguments", "name"])
def test__sampler_pool__unrecognised_draw_runs_unchanged_with_a_warning(
    monkeypatch, caplog, change
):
    from functools import partial

    import nautilus
    from nautilus.bounds.neural import NautilusBound
    from nautilus.pool import NautilusPool

    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    bound = _nautilus_bound()
    func = partial(bound._reset_and_sample, 417)

    if change == "version":
        monkeypatch.setattr(nautilus, "__version__", "99.0")
    elif change == "signature":

        def _reset_and_sample(self, n_points=100, rng=None, shuffle=False):
            self.reset(rng=rng)
            self.sample(n_points=n_points, return_points=False)
            return self

        monkeypatch.setattr(NautilusBound, "_reset_and_sample", _reset_and_sample)
        func = partial(bound._reset_and_sample, 417)
    elif change == "arguments":
        func = partial(bound._reset_and_sample, n_points=417)
    else:
        func = partial(bound.sample, 417)

    pool = nautilus_search._SamplerWorkerPool(None, n_batch=100)

    with caplog.at_level("WARNING"):
        assert pool._trimmed(func) is func
        assert pool._trimmed(func) is func

    messages = [r.message for r in caplog.records if "does not recognise" in r.message]
    assert len(messages) == 1

    if change in ("version", "signature"):
        points = bound.sample(1000, pool=NautilusPool(pool))
        assert len(points) == 1000
        assert bound.n_sample - bound.n_reject >= 10000


def _sampler_pool_after_a_worker_dies(phase):
    """
    Run nautilus on two workers which kill themselves on their first training or
    drawing job; returns the exception and the seconds it took.

    The pool is a `WatchedPool`, as in a fit. `multiprocessing.Pool.terminate` can block
    forever here: it joins the thread which sends the jobs, and that thread can be stuck
    sending a large one (a bound with its networks) which no worker is left to read.
    """
    import os
    import signal
    import time

    from nautilus import Sampler, neural
    from nautilus.bounds.neural import NautilusBound
    from nautilus.pool import initialize_worker

    from autofit.non_linear.parallel import fork_context
    from autofit.non_linear.parallel.watched import WatchedPool
    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    nautilus_search.LIKELIHOOD_POOL_POLL_INTERVAL = 0.1
    parent = os.getpid()

    def dies_in_worker(method):
        def wrapped(*args, **kwargs):
            if os.getpid() != parent:
                os.kill(os.getpid(), signal.SIGKILL)
            return method(*args, **kwargs)

        return wrapped

    if phase == "train":
        neural.MLPRegressor.fit = dies_in_worker(neural.MLPRegressor.fit)
    else:
        NautilusBound.reset = dies_in_worker(NautilusBound.reset)

    pool = WatchedPool(
        fork_context().Pool(
            2, initializer=initialize_worker, initargs=(_corner_likelihood,)
        )
    )
    start = time.time()

    try:
        with nautilus_search._LikelihoodWorkerPool(pool) as pool_l:
            Sampler(
                _identity,
                _corner_likelihood,
                n_dim=3,
                n_live=100,
                n_networks=1,
                seed=1,
                pool=(pool_l, nautilus_search._SamplerWorkerPool(pool, 100)),
            ).run(n_like_max=1000)
    except af.exc.SearchException as error:
        return str(error), time.time() - start

    return None, time.time() - start


def _worker_dies_while_training():
    return _sampler_pool_after_a_worker_dies("train")


def _worker_dies_while_drawing():
    return _sampler_pool_after_a_worker_dies("draw")


@requires_nautilus
@pytest.mark.parametrize(
    "run", [_worker_dies_while_training, _worker_dies_while_drawing]
)
def test__sampler_pool_raises_when_worker_dies(run, fresh_interpreter):
    """
    The #1547 hang, in each phase nautilus runs on `pool_s`. The interpreter's
    timeout fails the test if the fit hangs instead of raising.
    """
    message, seconds = fresh_interpreter(run, timeout=60)

    assert message is not None
    assert "A Nautilus sampler worker died mid-fit" in message
    assert "-9" in message
    assert seconds < 30.0


def _worker_state_under_a_sigterm_handler():
    import signal

    from nautilus.pool import likelihood_worker

    from autofit.non_linear.parallel import fork_context
    from autofit.non_linear.search.nest.nautilus.search import _initialize_worker

    signal.signal(signal.SIGTERM, lambda signum, frame: None)

    with fork_context().Pool(
        1, initializer=_initialize_worker, initargs=(_corner_likelihood,)
    ) as pool:
        return (
            pool.apply(signal.getsignal, (signal.SIGTERM,)) == signal.SIG_DFL,
            pool.apply(likelihood_worker, ([0.5, 0.5, 0.5],)),
        )


@requires_nautilus
def test__workers_have_the_default_sigterm_action(fresh_interpreter):
    """
    `Pool.terminate` must stop a worker of a fit whose parent handles SIGTERM in
    Python (`autofit.non_linear.status.signals`), or raising hangs instead.
    """
    default_action, log_likelihood = fresh_interpreter(
        _worker_state_under_a_sigterm_handler
    )

    assert default_action
    assert log_likelihood == 0.0


class _CornerAnalysis(af.Analysis):
    def log_likelihood_function(self, instance):
        return _corner_likelihood(
            [instance.centre, instance.normalization, instance.sigma]
        )


def _seeded_fit(number_of_cores):
    model = af.Model(af.ex.Gaussian)
    for name in ("centre", "normalization", "sigma"):
        setattr(model, name, af.UniformPrior(lower_limit=0.0, upper_limit=1.0))

    result = af.Nautilus(
        n_live=60,
        n_networks=1,
        n_eff=100,
        seed=3,
        verbose=False,
        number_of_cores=number_of_cores,
    ).fit(model=model, analysis=_CornerAnalysis())

    samples = result.samples

    return samples.log_likelihood_list, samples.weight_list, samples.log_evidence


def _seeded_fits():
    return [_seeded_fit(number_of_cores) for number_of_cores in (1, 2, 3)]


@requires_nautilus
def test__seeded_fit_does_not_depend_on_number_of_cores(fresh_interpreter):
    one, two, three = fresh_interpreter(_seeded_fits)

    assert len(one[0]) > 100
    assert one == two == three

    # An isotropic Gaussian of sigma 0.05 well inside the unit cube.
    assert one[2] == pytest.approx(3 * np.log(0.05 * np.sqrt(2 * np.pi)), abs=0.5)


# --- D >= 91: the live-point guard and the HDF5 checkpoint format (#1697) ---


class _VectorGaussianAnalysis(af.Analysis):
    """
    An isotropic Gaussian over every free parameter, counting likelihood calls.
    """

    def __init__(self, n_dim):
        super().__init__()
        self.names = [f"x{index}" for index in range(n_dim)]
        self.calls = 0

    def log_likelihood_function(self, instance):
        self.calls += 1
        vector = np.array([getattr(instance, name) for name in self.names])
        return -0.5 * float(np.sum(((vector - 0.5) / 0.1) ** 2))


def _vector_model(n_dim):
    return af.Collection(
        **{f"x{index}": af.UniformPrior(lower_limit=0.0, upper_limit=1.0) for index in range(n_dim)}
    )


def _ellipsoid_d100():
    from nautilus.bounds.basic import Ellipsoid

    rng = np.random.default_rng(1)
    return Ellipsoid.compute(rng.random((300, 100)))


@requires_nautilus
def test__d100_ellipsoid_round_trips_through_the_proxied_file(tmp_path):
    """
    A D = 100 ellipsoid's ``n_dim x n_dim`` attributes write and read back when the
    file is opened through the proxy's ``File`` (HDF5 1.8 format).
    """
    import h5py
    from nautilus.bounds.basic import Ellipsoid

    from autofit.non_linear.search.nest.nautilus.search import _LargeAttributeH5py

    bound = _ellipsoid_d100()
    filepath = tmp_path / "checkpoint.hdf5"

    with _LargeAttributeH5py(h5py).File(filepath, "x") as fstream:
        bound.write(fstream.create_group("bound"))

    with h5py.File(filepath, "r+") as fstream:
        read = Ellipsoid.read(fstream["bound"])

    assert np.array_equal(read.B, bound.B)
    assert np.array_equal(read.B_inv, bound.B_inv)


@requires_nautilus
@pytest.mark.xfail(
    strict=True,
    raises=OSError,
    reason="nautilus 1.0.5 writes D x D attributes in HDF5's earliest format; "
    "XPASSes (and fails this strict xfail) once nautilus fixes it upstream, "
    "the cue to remove _large_attribute_hdf5",
)
def test__d100_ellipsoid_write_fails_in_nautilus_default_format(tmp_path):
    """
    The control: nautilus's own ``h5py.File(filepath, 'x')`` cannot hold the bound.
    """
    import h5py

    bound = _ellipsoid_d100()

    with h5py.File(tmp_path / "checkpoint.hdf5", "x") as fstream:
        bound.write(fstream.create_group("bound"))


def test__large_attribute_hdf5_restores_nautilus_h5py():
    pytest.importorskip("nautilus")
    import nautilus.sampler as nautilus_sampler

    from autofit.non_linear.search.nest.nautilus import search as nautilus_search

    original = nautilus_sampler.h5py

    with pytest.raises(RuntimeError):
        with nautilus_search._large_attribute_hdf5():
            assert isinstance(nautilus_sampler.h5py, nautilus_search._LargeAttributeH5py)
            raise RuntimeError

    assert nautilus_sampler.h5py is original


class _StopAtFirstUpdate(Exception):
    pass


def _fast_ellipsoid_bound_cls():
    """
    A stand-in for nautilus's ``NautilusBound`` that keeps its D x D ellipsoid
    matrices but none of its cost.

    With ~100 live points at D = 100, nautilus's real bound rejection-samples an
    enlarged ellipsoid against the unit cube (``Union.sample`` /
    ``NeuralBound.sample``) with a near-zero acceptance rate, which takes minutes, so
    the test cannot afford it. This bound is a real ``Ellipsoid`` fitted to the live
    set (written through ``Ellipsoid.write``: the ``A``, ``B``, ``B_inv`` attributes
    that overflow nautilus's default HDF5 format), sampled from the unit cube and
    declared smaller than it so the sampler accepts it and writes the checkpoint.
    """
    from nautilus.bounds.basic import Ellipsoid

    class FastEllipsoidBound(Ellipsoid):
        @classmethod
        def compute(cls, points, log_l, log_l_min, log_v_target, enlarge_per_dim=1.1, rng=None, **kwargs):
            bound = super().compute(
                points[log_l >= log_l_min], enlarge_per_dim=enlarge_per_dim, rng=rng
            )
            return bound

        @property
        def log_v(self):
            return -1.0

        def sample(self, n_points=100, return_points=True, pool=None):
            points = self.rng.random((n_points, self.n_dim))
            return points if return_points else None

        def update(self, group):
            pass

    return FastEllipsoidBound


@requires_nautilus
def test__d100_fit_writes_a_checkpoint_that_nautilus_resumes(tmp_path, monkeypatch):
    """
    A D = 100 fit reaches its first checkpoint write after an ellipsoid bound
    (nautilus-sampler 1.0.5 raised ``object header message is too large`` there),
    and a fresh nautilus ``Sampler`` on the same file resumes it.

    The fit is stopped at its first full update, as an interrupted run would be:
    a completed fit deletes its resume state. nautilus's bound class is replaced by
    ``_fast_ellipsoid_bound_cls`` (same ellipsoid serialisation, no rejection
    sampling) to keep the test to seconds; everything else is the search's real
    ``fit`` -> ``run(ctx)`` -> ``fit_x1_cpu`` path and nautilus's real write and
    resume.
    """
    from nautilus import Sampler

    from autofit.conf import instance

    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
    monkeypatch.setattr(instance, "output_path", str(tmp_path))

    n_dim = 100
    model = _vector_model(n_dim)
    analysis = _VectorGaussianAnalysis(n_dim)

    search = af.Nautilus(
        name="nautilus_d100_checkpoint",
        n_live=101,
        n_networks=1,
        n_batch=101,
        n_like_max=404,
        seed=1,
        verbose=False,
    )

    import nautilus.sampler as nautilus_sampler

    monkeypatch.setattr(nautilus_sampler, "NautilusBound", _fast_ellipsoid_bound_cls())

    stopped = {}

    def stop(search_internal=None, **kwargs):
        stopped["n_like"] = search_internal.n_like
        stopped["bounds"] = len(search_internal.bounds)
        raise _StopAtFirstUpdate

    monkeypatch.setattr(search, "perform_update", stop)

    with pytest.raises(_StopAtFirstUpdate):
        search.fit(model=model, analysis=analysis)

    checkpoint_file = search.checkpoint_file

    assert str(checkpoint_file).startswith(str(tmp_path))
    assert checkpoint_file.exists()
    assert stopped["bounds"] >= 2

    resumed = Sampler(
        prior=lambda x: x,
        likelihood=lambda x: 0.0,
        n_dim=n_dim,
        n_live=101,
        filepath=checkpoint_file,
        resume=True,
    )

    assert resumed.n_like == stopped["n_like"]
    assert len(resumed.bounds) >= 2


def test__checkpoint_false_passes_no_filepath():
    search = af.Nautilus(name="nautilus_no_checkpoint", checkpoint=False)

    assert search.checkpoint is False
    assert search.checkpoint_file is None
    assert "checkpoint" not in search.__identifier_fields__

    checkpointed = af.Nautilus(name="nautilus_no_checkpoint")

    assert checkpointed.checkpoint_file is not None


def _guard_fit(search, n_dim, monkeypatch):
    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
    analysis = _VectorGaussianAnalysis(n_dim)

    def backend_must_not_run(*args, **kwargs):
        raise AssertionError("the backend ran before the live-point guard")

    monkeypatch.setattr(search, "_fit", backend_must_not_run)

    with pytest.raises(af.exc.SearchException) as error:
        search.fit(model=_vector_model(n_dim), analysis=analysis)

    assert analysis.calls == 0
    return str(error.value)


def test__n_live_at_prior_count_raises_before_any_likelihood_call(monkeypatch):
    message = _guard_fit(af.Nautilus(n_live=100), 100, monkeypatch)

    assert message.startswith(
        "Nautilus cannot fit this 100-parameter model with n_live=100"
    )
    assert "at least 101" in message


def test__n_points_min_below_floor_raises(monkeypatch):
    message = _guard_fit(af.Nautilus(n_live=200, n_points_min=50), 100, monkeypatch)

    assert "n_points_min=50" in message
    assert "at least 101" in message


def test__live_point_floor_passes_the_gate():
    model = _vector_model(100)

    af.Nautilus(n_live=101).check_model(model)
    af.Nautilus(n_live=101, n_points_min=101).check_model(model)

    with pytest.raises(af.exc.SearchException):
        af.Nautilus(n_live=101, n_points_min=100).check_model(model)


def test__run_ctx_repeats_the_guard():
    from types import SimpleNamespace

    with pytest.raises(af.exc.SearchException, match="n_live=10"):
        af.Nautilus(n_live=10).run(SimpleNamespace(model=_vector_model(20)))
