import multiprocessing
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from queue import Empty
from unittest.mock import MagicMock

import pytest
from matplotlib import pyplot

from autonerves import conf
from autofit import database as db
from autofit import fixtures
from autofit.database.model import sa
from autofit.non_linear.parallel import threads
from autofit.non_linear.search import abstract_search

if sys.platform == "darwin":
    multiprocessing.set_start_method("fork")

directory = Path(__file__).parent

# Where ``call_in_fresh_interpreter`` starts its interpreters. The fork server is itself a freshly
# started interpreter, which imports this module (and so ``autofit``) and ``dynesty`` once for all the
# tests that use it, and does nothing else: it never starts JAX, whatever this pytest process has done.
if "forkserver" in multiprocessing.get_all_start_methods():
    FRESH_INTERPRETER = multiprocessing.get_context("forkserver")
    FRESH_INTERPRETER.set_forkserver_preload(["test_autofit.conftest", "dynesty.dynesty"])
else:
    FRESH_INTERPRETER = multiprocessing.get_context("spawn")


def _output_directory() -> Path:
    """
    The output folder fits write to during the tests.

    Every run, and every worker of pytest-xdist in it, has its own folder in
    ``test_autofit/output`` (which is git-ignored). The autouse ``do_remove_output`` empties the
    folder after every test and, if it were shared, would delete another worker's fit mid-write
    (PyAutoFit#1833), or that of another run in the same checkout.
    """
    # In the environment, so that the workers and the fresh interpreters of a run have the same.
    run = os.environ.setdefault("PYAUTOFIT_TEST_RUN", str(os.getpid()))
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    return directory / "output" / f"{run}_{worker}"


output_directory_path = _output_directory()


def limit_blas_threads(n_workers):
    """
    Limit the BLAS / OpenMP threads of this process to its share of the cores, by the rule
    ``autofit.non_linear.parallel.threads`` applies to the workers of a fit: a value the user set is
    respected, and a pool is only ever made smaller. Unlike there no variable is set, because the
    tests of the library would take it for the user's.
    """
    limit, user = threads.blas_threads_per_worker(n_workers), threads.user_threads()
    controller = threads._controller()
    for library in threads._above_cap(controller, limit, user):
        threads._limited(controller, library, limit, user)


@pytest.fixture(autouse=True, scope="module")
def share_the_cores():
    """
    Give each worker of pytest-xdist its share of the threads.

    Otherwise each has a thread for every core, and ``n`` workers run ``n`` threads on each core.
    Then the many small matrices of these tests take longer. The limit is applied again for each
    module, because a library has no threads to limit until a test imports it. The fresh
    interpreters are not limited.
    """
    n_workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", 1))
    if n_workers > 1:
        limit_blas_threads(n_workers)


@pytest.fixture(autouse=True)
def turn_off_gc(monkeypatch):
    monkeypatch.setattr(abstract_search, "gc", MagicMock())


@pytest.fixture(autouse=True)
def one_detected_core(monkeypatch):
    """
    Make the machine report one core, so a search left on ``number_of_cores="auto"`` fits
    serially instead of forking a worker pool.

    By the time most search tests run, this pytest process has started JAX, and JAX's
    threads make ``os.fork`` unsafe: a forked worker can inherit a lock held by a thread that
    no longer exists and block forever, and the parent then waits on the pool forever. One such
    fork hung a PyAutoFit CI run in ``test_artefact_integrity.py`` (PyAutoLabs/PyAutoFit#1827).
    Most tests never ask for parallelism; "auto" only made them fork because a GitHub runner
    has several cores. Tests that request ``number_of_cores > 1`` still fork, and the
    ``"auto"`` resolution tests patch ``detected_cores`` above this probe with their own
    fake machine.
    """
    import autonerves.environment

    monkeypatch.setattr(autonerves.environment, "detect_cores", lambda: 1)


def _report_call(queue, function, environment):
    import traceback

    # The fork server keeps the environment it was started with.
    os.environ.clear()
    os.environ.update(environment)

    if hasattr(os, "setsid"):
        # Lead a process group of its own, so a hung child can be stopped together with any
        # pool workers it forked (see ``_stop``).
        os.setsid()

    try:
        conf.instance.push(
            new_path=str(directory / "config"),
            output_path=str(output_directory_path),
        )
        queue.put((False, function()))
    except BaseException:
        queue.put((True, traceback.format_exc()))
    finally:
        # A pool the test left running (e.g. one held by a caught exception's traceback)
        # would otherwise keep this interpreter waiting on its workers at exit.
        for child in multiprocessing.active_children():
            child.terminate()


def _stop(process):
    """
    Kill a hung fresh interpreter and any pool workers it forked, which share its process group.
    """
    if hasattr(os, "killpg"):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            # The child hung before ``os.setsid`` (e.g. importing the test module), so it
            # leads no group yet; the kill below still stops it.
            pass
    process.kill()
    process.join(timeout=10)


def call_in_fresh_interpreter(function, timeout=120):
    """
    Return ``function()`` run in a fresh interpreter, re-raising its failure here.

    For tests whose subject must fork (the library's ``SneakyPool`` and ``Process`` job pool
    are fork-based by design), the fork has to happen somewhere JAX has not started: by the
    time such a test runs, this pytest process usually has JAX threads, and a forked child can
    inherit a lock one of them holds and block forever (PyAutoLabs/PyAutoFit#1828). The
    child has imported ``autofit`` without starting JAX, and uses the test config like
    ``set_config_path``. ``function`` must be module-level, and its return value picklable.
    """
    queue = FRESH_INTERPRETER.Queue()
    process = FRESH_INTERPRETER.Process(
        target=_report_call, args=(queue, function, dict(os.environ))
    )
    process.start()

    deadline = time.monotonic() + timeout
    hung = False
    try:
        while True:
            try:
                failed, value = queue.get(timeout=0.5)
                break
            except Empty:
                pass

            if not process.is_alive():
                # The result can still be in the pipe when a child exits normally.
                try:
                    failed, value = queue.get(timeout=1)
                    break
                except Empty:
                    raise AssertionError(
                        "the fresh interpreter exited with code "
                        f"{process.exitcode} before returning a result"
                    )

            if time.monotonic() > deadline:
                hung = True
                raise AssertionError(
                    f"the fresh interpreter returned no result within {timeout} s"
                )
    finally:
        process.join(timeout=0 if hung else 10)
        if process.is_alive():
            _stop(process)

    if failed:
        raise AssertionError(f"in the fresh interpreter:\n{value}")

    return value


@pytest.fixture(name="fresh_interpreter")
def make_fresh_interpreter():
    return call_in_fresh_interpreter


@pytest.fixture(name="remove_ids")
def make_remove_ids():
    def remove_ids(d):
        if isinstance(d, dict):
            return {k: remove_ids(v) for k, v in d.items() if k != "id"}
        elif isinstance(d, list):
            return [remove_ids(v) for v in d]
        return d

    return remove_ids


@pytest.fixture(name="test_directory", scope="session")
def make_test_directory():
    return directory


@pytest.fixture(name="output_directory", scope="session")
def make_output_directory():
    output_directory_path.mkdir(parents=True, exist_ok=True)
    for path in output_directory_path.parent.iterdir():
        # Left by a run which was killed. The folder of a run changes with every test.
        try:
            if path.is_dir() and time.time() - path.stat().st_mtime > 24 * 60 * 60:
                shutil.rmtree(path, ignore_errors=True)
        except FileNotFoundError:
            pass
    yield output_directory_path
    shutil.rmtree(output_directory_path, ignore_errors=True)


@pytest.fixture(name="remove_output", scope="session")
def make_remove_output(output_directory):
    def remove_output():
        try:
            for item in os.listdir(output_directory):
                if item != "non_linear":
                    item_path = output_directory / item
                    if item_path.is_dir():
                        shutil.rmtree(
                            item_path,
                            ignore_errors=True,
                        )
                    else:
                        os.remove(item_path)
        except (FileExistsError, FileNotFoundError):
            pass

    return remove_output


@pytest.fixture(autouse=True)
def do_remove_output(output_directory, remove_output):
    yield
    remove_output()


class PlotPatch:
    def __init__(self):
        self.paths = []

    def __call__(self, path, *args, **kwargs):
        self.paths.append(str(path))


@pytest.fixture(name="plot_patch")
def make_plot_patch(monkeypatch):
    plot_patch = PlotPatch()
    monkeypatch.setattr(pyplot, "savefig", plot_patch)
    return plot_patch


@pytest.fixture(name="session")
def make_session():
    engine = sa.create_engine("sqlite://")
    session = sa.orm.sessionmaker(bind=engine)()
    db.Base.metadata.create_all(engine)
    yield session
    session.close()
    engine.dispose()


def remove_log_files():
    """
    Remove the log files which the tests left outside the output folders.

    Those in ``test_autofit/output`` are left alone. A pytest-xdist worker does this when it has
    no more tests, while the others still run, and would delete the ``search.log`` of their fits.
    """
    for d, folders, files in os.walk(directory):
        if Path(d) == directory and "output" in folders:
            folders.remove("output")
        for file in files:
            if file.endswith(".log"):
                os.remove(Path(d) / file)


@pytest.fixture(autouse=True, scope="session")
def remove_logs():
    yield
    remove_log_files()


@pytest.fixture(autouse=True)
def set_config_path():
    conf.instance.push(
        new_path=str(directory / "config"),
        output_path=str(output_directory_path),
    )


@pytest.fixture(name="model_gaussian_x1")
def make_model_gaussian_x1():
    return fixtures.make_model_gaussian_x1()


@pytest.fixture(name="samples_x5")
def make_samples_x5():
    return fixtures.make_samples_x5()
