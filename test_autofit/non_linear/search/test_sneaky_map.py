import multiprocessing as mp
import os
import pytest
import signal
import time
import warnings

# noinspection PyProtectedMember
from dynesty.dynesty import _function_wrapper
from emcee.ensemble import _FunctionWrapper

import autofit as af
from autonerves.conf import output_path_for_test
from autofit.non_linear import fitness as f
from autofit.non_linear.mock.mock_analysis import MockAnalysis
from autofit.non_linear.parallel import SneakyPool, SneakyJob
from autofit.non_linear.parallel.process import JobError

# noinspection PyProtectedMember
from autofit.non_linear.parallel.sneaky import _is_likelihood_function


@pytest.fixture(name="search")
def make_search():
    return af.DynestyStatic(name="", number_of_cores=2, maxcall=2)


@pytest.fixture(name="model")
def make_model():
    return af.Model(af.ex.Gaussian)


@pytest.fixture(name="analysis")
def make_analysis():
    return Analysis()


@pytest.fixture(name="paths")
def make_paths(model, search):
    paths = search.paths
    paths.model = model
    return model


@pytest.fixture(name="fitness")
def make_fitness(
    paths,
    model,
    analysis,
):
    return Fitness(
        model=model,
        analysis=analysis,
    )


class Analysis(af.Analysis):
    def log_likelihood_function(self, instance: af.ex.Gaussian):
        return -((10 - instance.centre) ** 2)


class Fitness(f.Fitness):
    def __call__(self, parameter_list):
        return -1


@pytest.fixture(name="sneaky_job")
def make_sneaky_job(fitness):
    return SneakyJob(identity, 1, fitness)


# `SneakyPool` forks by design: its workers inherit the fitness instead of receiving it pickled.
# This pytest process has usually started JAX by the time these tests run, and a fork of a
# JAX-threaded process can deadlock the child (PyAutoFit#1828), so every test that starts a pool
# builds it, and forks, in a fresh interpreter (`fresh_interpreter`).


def _fitness():
    return Fitness(model=af.Model(af.ex.Gaussian), analysis=Analysis())


def _pool(fitness, processes=1):
    return SneakyPool(processes=processes, paths=af.DirectoryPaths(name="test"), fitness=fitness)


def _perform_fitness():
    fitness = _fitness()
    return list(_pool(fitness).map(fitness, range(2)))


def test_perform_fitness(fresh_interpreter):
    results = fresh_interpreter(_perform_fitness)
    assert results == [-1, -1]


def test_sneaky_removal(sneaky_job):
    assert sneaky_job.args == [1]
    assert sneaky_job.fitness_index == 1


def test_sneaky_call(sneaky_job, fitness):
    assert sneaky_job.perform(fitness) == ([1, fitness],)


def identity(*args):
    return args


def _sneaky_pool():
    fitness = _fitness()
    return list(_pool(fitness).map(identity, [(0, fitness), (1, fitness)]))


def test_sneaky_pool(fresh_interpreter):
    results = fresh_interpreter(_sneaky_pool)

    assert len(results) == 2

    for i, t in enumerate(results):
        assert t[0][0] == i
        assert isinstance(t[0][1], Fitness)


def _arbitrary_map():
    args_list = [(1,), (1, 2), (1, 2, 3)]
    return list(_pool(_fitness()).map(identity, args_list))


def test_arbitrary_map(fresh_interpreter):
    results = fresh_interpreter(_arbitrary_map)

    assert results == [([1],), ([1, 2],), ([1, 2, 3],)]


def get_pid(*_):
    return mp.current_process().pid


def _process_ids():
    pool = _pool(_fitness())
    return set(pool.map(get_pid, range(10))), set(pool.map(get_pid, range(10)))


def test_process_ids(fresh_interpreter):
    results, repeated = fresh_interpreter(_process_ids)
    assert results == repeated


class MyException(Exception):
    pass


def raise_exception(*_):
    raise MyException()


def _raising_error():
    pool = _pool(_fitness())
    with pytest.raises(MyException):
        list(pool.map(raise_exception, range(10)))


def test_raising_error(fresh_interpreter):
    fresh_interpreter(_raising_error)


def slow_if_even(args):
    if args[0] % 2 == 0:
        time.sleep(0.05)
    if args[0] == 3:
        raise MyException()
    return args[0]


def _ordered_results():
    pool = _pool(_fitness(), processes=2)
    results = list(pool.map(slow_if_even, [0, 1, 2]))
    with pytest.raises(MyException):
        list(pool.map(slow_if_even, [2, 3, 4, 5]))
    # No result of the map that raised is left over for the next one.
    return results, list(pool.map(slow_if_even, [6, 7, 8, 9, 10]))


def test_results_in_order_of_arguments(fresh_interpreter):
    first, second = fresh_interpreter(_ordered_results)

    assert first == [0, 1, 2]
    assert second == [6, 7, 8, 9, 10]


class SlowIfCentreHigh(Analysis):
    def log_likelihood_function(self, instance: af.ex.Gaussian):
        if instance.centre > 50.0:
            time.sleep(0.02)
        return super().log_likelihood_function(instance)


def _initial_points():
    fitness = f.Fitness(
        model=af.Model(af.ex.Gaussian),
        analysis=SlowIfCentreHigh(),
        fom_is_log_likelihood=True,
    )
    _, parameter_lists, figures_of_merit = af.InitializerPrior().samples_from_model(
        total_points=20,
        model=fitness.model,
        fitness=fitness,
        paths=af.DirectoryPaths(name="test"),
        n_cores=2,
    )
    direct = [fitness(parameters) for parameters in parameter_lists]
    return figures_of_merit, direct, len(mp.active_children())


def test_initializer_pairs_points_with_figures_of_merit(fresh_interpreter):
    figures_of_merit, direct, workers = fresh_interpreter(_initial_points)

    assert figures_of_merit == direct
    assert workers == 0


def kill_worker_if_one(args):
    if args[0] == 1:
        os.kill(os.getpid(), signal.SIGKILL)
    return args[0]


def _worker_killed():
    pool = _pool(_fitness(), processes=2)
    assert list(pool.map(kill_worker_if_one, [0, 2, 4])) == [0, 2, 4]

    start = time.monotonic()
    with pytest.raises(JobError, match="exit code -9"):
        list(pool.map(kill_worker_if_one, [0, 1, 2, 3]))
    seconds = time.monotonic() - start

    pool.join()
    return seconds, len(mp.active_children())


def test_a_killed_worker_raises(fresh_interpreter):
    seconds, workers = fresh_interpreter(_worker_killed, timeout=40)

    assert seconds < 10.0
    assert workers == 0


def unpicklable_if_one(args):
    return (lambda: None) if args[0] == 1 else args[0]


def _unpicklable_result():
    pool = _pool(_fitness(), processes=2)
    with pytest.raises(JobError, match="cannot be pickled"):
        list(pool.map(unpicklable_if_one, [0, 1, 2, 3]))
    return list(pool.map(unpicklable_if_one, [4, 5, 6]))


def test_a_result_that_cannot_be_pickled_raises(fresh_interpreter):
    assert fresh_interpreter(_unpicklable_result, timeout=40) == [4, 5, 6]


def _shut_down(method):
    pool = _pool(_fitness(), processes=2)
    assert list(pool.map(identity, [1, 2])) == [([1],), ([2],)]
    assert len(mp.active_children()) == 2

    getattr(pool, method)()
    pool.join()

    assert mp.active_children() == []
    with pytest.raises(ValueError):
        list(pool.map(identity, [1]))


def _close():
    _shut_down("close")


def _terminate():
    _shut_down("terminate")


@pytest.mark.parametrize("function", [_close, _terminate])
def test_shut_down(fresh_interpreter, function):
    fresh_interpreter(function)


@output_path_for_test()
def _sneaky_map():
    search = af.DynestyStatic(name="", number_of_cores=2, maxcall=2)

    return search.fit(af.Model(af.ex.Gaussian), Analysis()).instance


def test_sneaky_map(fresh_interpreter):
    instance = fresh_interpreter(_sneaky_map)

    assert isinstance(instance, af.ex.Gaussian)


@pytest.mark.parametrize(
    "function",
    [
        _FunctionWrapper(lambda: 1, None, None),
        Fitness(af.Model(af.ex.Gaussian), MockAnalysis()),
        _function_wrapper(lambda: 1, [], {}, "loglikelihood"),
    ],
)
def test_is_likelihood_function(function):
    assert _is_likelihood_function(function)
