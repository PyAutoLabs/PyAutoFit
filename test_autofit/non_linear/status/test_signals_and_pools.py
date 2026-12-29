"""
SIGTERM and the worker processes of a fit: none is left behind if the signal comes while a pool
is made, and none keeps the handlers of the fit, with which it could miss the signal.

Every fit runs in an interpreter and process group of its own, because it forks and is stopped.
"""

import os
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import pytest

import autofit as af
from autofit.non_linear.parallel import fork_context
from autofit.non_linear.status import signals

CONFIG = Path(__file__).parents[2] / "config"

pytestmark = pytest.mark.skipif(
    not hasattr(signal, "SIGUSR1") or not hasattr(os, "register_at_fork"),
    reason="needs POSIX signals and fork",
)

FIT = """
import atexit, os, signal, sys, threading, time

# Runs after the exit handler of multiprocessing, as those of other libraries do.
atexit.register(time.sleep, 0.5)

import multiprocessing.pool
import numpy as np
import autofit as af
from autofit.non_linear.parallel.sneaky import SneakyProcess
from autonerves import conf

conf.instance.push(new_path={config!r}, output_path={output!r})


def stop_after(cls, name, is_time):
    function = getattr(cls, name)

    def wrapper(self, *args, **kwargs):
        function(self, *args, **kwargs)
        if is_time(self):
            {send}

    setattr(cls, name, wrapper)


if {is_sneaky}:
    # One of two workers is started.
    stop_after(SneakyProcess, "start", lambda self: self.name == "0")
else:
    # The pool has all of its workers, and the thread which replaces those that end.
    replace_workers = multiprocessing.pool.Pool._handle_workers
    stop_after(
        threading.Thread,
        "start",
        lambda self: getattr(self, "_target", None) == replace_workers,
    )

search = af.{search}
search.fit(
    model=af.Model(af.ex.Gaussian),
    analysis=af.ex.Analysis(data=np.ones(20), noise_map=np.ones(20) * 0.1, use_jax=False),
)
"""


def _group_ends(pid, timeout):
    """Whether every process of a group ends."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize(
    "search, is_sneaky",
    [
        ("DynestyStatic(name='pool', nlive=20, maxcall=500, number_of_cores=2)", False),
        ("Nautilus(name='pool', n_live=50, number_of_cores=2)", False),
        ("Emcee(name='pool', nwalkers=10, nsteps=50, number_of_cores=2)", True),
    ],
)
@pytest.mark.parametrize(
    "send",
    [
        "os.kill(os.getpid(), signal.SIGTERM)",
        # The workers get it too, as from a cluster. One can hold a lock of the pool.
        "os.killpg(os.getpgrp(), signal.SIGTERM)",
    ],
    ids=["fit", "group"],
)
def test_no_worker_is_left_if_the_pool_is_being_made(tmp_path, search, is_sneaky, send):
    script = tmp_path / "fit_script.py"
    script.write_text(
        FIT.format(
            config=str(CONFIG),
            output=str(tmp_path / "output"),
            search=search,
            is_sneaky=is_sneaky,
            send=send,
        )
    )
    # The subprocess imports the autofit under test, not whichever is installed.
    path = [str(Path(af.__file__).parents[1]), os.environ.get("PYTHONPATH")]
    process = subprocess.Popen(
        [sys.executable, str(script)],
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, path))),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        assert process.wait(timeout=90) == 143
        assert _group_ends(process.pid, timeout=3)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


class Status:
    def timeout_pending(self, name):
        pass


def _users_handler(signum, frame):
    pass


def _handlers_of_workers(handler):
    # This interpreter was started by multiprocessing, so it is not a top-level process.
    signals.can_install = lambda: True
    signal.signal(signal.SIGTERM, handler)
    restore_outer = signals.install(Status())
    restore_inner = signals.install(Status())
    during = _handler_of_a_worker()
    restore_inner()
    restore_outer()
    return during, _handler_of_a_worker(), signal.getsignal(signal.SIGTERM)


def _handler_of_a_worker():
    pool = fork_context().Pool(1)
    handler = pool.apply(signal.getsignal, (signal.SIGTERM,))
    # Not `terminate`, which can wait forever for a worker whose handler ignores SIGTERM.
    pool.close()
    pool.join()
    return handler


@pytest.mark.parametrize("handler", [signal.SIG_DFL, _users_handler])
def test_workers_have_the_handlers_from_before_the_fit(fresh_interpreter, handler):
    assert fresh_interpreter(partial(_handlers_of_workers, handler)) == (handler,) * 3
