"""Stop a function after a timeout by running it in a forked child and killing the child.

Replaces `func_timeout`, which raises an exception inside the running thread: a thread interrupted while it holds a lock
(the logging lock, taken on every fork and every formula conversion) leaves it locked, and the evaluator hangs.
"""

import multiprocessing
import os
import signal
import traceback


class FunctionTimedOut(Exception):
    pass


def _run(connection, func, args):
    os.setsid()
    try:
        connection.send(("ok", func(*args)))
    except BaseException:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


def func_timeout(timeout, func, args=()):
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_run, args=(sender, func, args))
    process.start()
    sender.close()
    try:
        if not receiver.poll(timeout):
            raise FunctionTimedOut()
        status, payload = receiver.recv()
    finally:
        if process.is_alive():
            try:
                os.killpg(process.pid, signal.SIGKILL)  # the child's own children too
            except (ProcessLookupError, PermissionError):
                process.kill()
        process.join()
        receiver.close()
    if status == "error":
        raise RuntimeError(payload)
    return payload
