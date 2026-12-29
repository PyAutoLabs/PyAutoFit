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

An exit in the middle of making a pool would leave worker processes behind: nothing knows of
the pool yet, so nothing stops it, and its thread replaces the workers which Python stops when
it ends. So pools are made in ``exit_held``, which holds the exit until the fit can stop them.

Handlers are installed only in the main thread of the top-level process (never in a
pool worker or a thread), and the previous handlers are restored when the fit ends. They are
also restored in every process which is forked during the fit. A Python handler does not run
while a process waits for a lock, so a worker which kept it could miss the SIGTERM of
``Pool.terminate``, which then waits for the worker forever.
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


# The handlers which the running fits replaced, outermost fit first.
_replaced = []


def _restore_in_child():
    """
    Give a forked process the handlers from before the first fit, which are the default
    actions unless the user's script set others.
    """
    _exit_held.reset()
    if not _replaced:
        return
    for signum, handler in _replaced[0].items():
        signal.signal(signum, handler if handler is not None else signal.SIG_DFL)
    _replaced.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_restore_in_child)


class _ExitHeld:
    def __init__(self):
        """
        Hold the exit on SIGTERM while the block runs, and raise it at the end. Can be nested.

        It does nothing in another thread than the main one, where the exit is raised.
        """
        self.reset()

    def reset(self):
        self.depth = 0
        self.is_pending = False

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            self.depth += 1

    def __exit__(self, exc_type, exc_val, exc_tb):
        if threading.current_thread() is not threading.main_thread():
            return
        self.depth -= 1
        if self.depth == 0 and self.is_pending:
            self.is_pending = False
            sys.exit(EXIT_SIGTERM)


_exit_held = _ExitHeld()


def exit_held() -> _ExitHeld:
    """
    A context which holds the exit on SIGTERM until its end, for code which must not stop half
    way. It should be short, and must hand over what it made before it ends.
    """
    return _exit_held


def _exit():
    if _exit_held.depth:
        _exit_held.is_pending = True
        return
    sys.exit(EXIT_SIGTERM)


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

    if not _replaced:
        # Ctrl-C can have interrupted a block of an earlier fit before it was over.
        _exit_held.reset()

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
            if _is_exiting() or _exit_held.is_pending:
                return
            logger.info("The exit on SIGTERM was lost: raising it again.")
            _exit()
            return

        name = signal.Signals(signum).name
        logger.info(f"{name} received: flushing the checkpoint (timeout_pending).")
        status.timeout_pending(name)

        if signum == signal.SIGTERM:
            if not is_exit_started.is_set():
                is_exit_started.set()
                start_repeating_the_exit()
            _exit()
            return

        if callable(previous.get(signum)):
            previous[signum](signum, frame)

    for signum in _signals():
        try:
            previous[signum] = signal.signal(signum, handler)
        except (ValueError, OSError):
            pass
    _replaced.append(previous)

    def restore():
        is_over.set()
        if threading.current_thread() is not threading.main_thread():
            return
        _replaced[:] = [replaced for replaced in _replaced if replaced is not previous]
        for signum, handler_before in previous.items():
            try:
                signal.signal(
                    signum,
                    handler_before if handler_before is not None else signal.SIG_DFL,
                )
            except (ValueError, OSError):
                pass

    return restore
