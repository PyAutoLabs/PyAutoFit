"""
SIGUSR1 / SIGTERM handling for a fit's status record.

A batch scheduler warns a job before its time limit with a signal (Slurm
``--signal=B:USR1@<seconds>``) and stops it with SIGTERM. On either the handler flushes
the search's checkpoint (``FitStatus.flush_checkpoint``) and writes
``timeout_pending``; on SIGTERM it then exits with status 143 (128 + SIGTERM), raised as
``SystemExit`` so the fit's ``finally`` blocks (pool shutdown, handler restore) run.

A handler runs wherever the main thread is, and compiled code which called Python there can
drop the exception (seen in the first import of ``scipy.special``). The fit would run on, so
the exit is raised again every ``EXIT_REPEAT_S`` seconds until the fit has ended, but not
while a ``SystemExit`` is being handled, which is when the ``finally`` blocks run.

Handlers are installed only in the main thread of the top-level process (never in a
pool worker or a thread), and the previous handlers are restored when the fit ends. A
forked worker inherits the handlers; there they hand the signal to the previous
handler (or the default action) unchanged, so workers behave exactly as they did
without a status record.
"""
import _thread
import logging
import multiprocessing
import os
import signal
import sys
import threading
from typing import Callable

logger = logging.getLogger(__name__)

EXIT_SIGTERM = 128 + 15

EXIT_REPEAT_S = 1.0
"""Seconds after which an exit that was lost is raised again."""


def _signals():
    names = ("SIGUSR1", "SIGTERM")
    return [getattr(signal, name) for name in names if hasattr(signal, name)]


def can_install() -> bool:
    """
    Whether this is the main thread of a top-level process on a platform with the
    signals (``SIGUSR1`` does not exist on Windows).
    """
    return (
        hasattr(signal, "SIGUSR1")
        and threading.current_thread() is threading.main_thread()
        and multiprocessing.parent_process() is None
    )


def _pass_on(signum, frame, previous):
    """
    Hand ``signum`` to ``previous``: call it if it is a handler, else restore it and
    re-raise the signal so its default action (or ignore) applies.
    """
    if callable(previous):
        previous(signum, frame)
        return
    signal.signal(signum, previous if previous is not None else signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _is_exiting() -> bool:
    """
    Whether the interrupted code handles a ``SystemExit``, e.g. in a ``finally`` block, or
    another exception which was raised there.
    """
    exception, seen = sys.exc_info()[1], set()
    while exception is not None and id(exception) not in seen:
        if isinstance(exception, SystemExit):
            return True
        seen.add(id(exception))
        exception = exception.__context__
    return False


def install(status) -> Callable[[], None]:
    """
    Install the SIGUSR1 / SIGTERM handlers of ``status`` (a ``FitStatus``) and return
    the function that restores the previous ones; a no-op when ``can_install`` is
    false.
    """
    if not can_install():
        return lambda: None

    owner = os.getpid()
    previous = {}
    is_over = threading.Event()
    is_repeat = threading.Event()
    is_exit_started = threading.Event()

    def repeat_exit():
        while not is_over.wait(EXIT_REPEAT_S):
            is_repeat.set()
            # Runs the handler in the main thread. Unlike a signal it does nothing if the
            # handler was removed since.
            _thread.interrupt_main(signal.SIGTERM)

    def start_repeating_the_exit():
        try:
            threading.Thread(
                target=repeat_exit, name="autofit-exit", daemon=True
            ).start()
        except RuntimeError as exception:
            logger.warning(f"The exit is only raised once ({exception}).")

    def handler(signum, frame):
        if os.getpid() != owner:
            _pass_on(signum, frame, previous.get(signum))
            return

        if signum == signal.SIGTERM and is_repeat.is_set():
            is_repeat.clear()
            if _is_exiting():
                return
            logger.info("The exit on SIGTERM was lost: raising it again.")
            sys.exit(EXIT_SIGTERM)

        name = signal.Signals(signum).name
        logger.info(f"{name} received: flushing the checkpoint (timeout_pending).")
        status.timeout_pending(name)

        if signum == signal.SIGTERM:
            if not is_exit_started.is_set():
                is_exit_started.set()
                start_repeating_the_exit()
            sys.exit(EXIT_SIGTERM)

        if callable(previous.get(signum)):
            previous[signum](signum, frame)

    for signum in _signals():
        try:
            previous[signum] = signal.signal(signum, handler)
        except (ValueError, OSError):
            pass

    def restore():
        is_over.set()
        if threading.current_thread() is not threading.main_thread():
            return
        for signum, handler_before in previous.items():
            try:
                signal.signal(
                    signum,
                    handler_before if handler_before is not None else signal.SIG_DFL,
                )
            except (ValueError, OSError):
                pass

    return restore
