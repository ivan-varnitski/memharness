"""A bounded thread pool that stops on the first exception or interrupt."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

# On Windows, Ctrl-C does not end a wait, so the wait has to end now and then by itself.
_POLL_S = 0.1 if sys.platform == "win32" else None


def run_pool[T, R](items: Sequence[T], concurrency: int, work: Callable[[T], R]) -> list[R]:
    """Run `work` on every item, started in order, and return the results in the same order.

    After an exception or an interrupt, here or in `work`, no further item starts and the
    running ones are waited for before it is raised.
    """
    stop = threading.Event()

    def unless_stopped(item: T) -> list[R]:
        if stop.is_set():
            return []
        try:
            return [work(item)]
        except BaseException:
            stop.set()  # before this worker can take the next item
            raise

    pool = ThreadPoolExecutor(max_workers=concurrency)
    futures: list[Future[list[R]]] = []
    try:
        for item in items:
            futures.append(pool.submit(unless_stopped, item))
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=_POLL_S, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
    finally:
        stop.set()
        _wait_for(futures)
        pool.shutdown()
    return [result for future in futures for result in future.result()]


def _wait_for[R](futures: list[Future[R]]) -> None:
    """Wait until all are done, also through further interrupts: the work uses the store."""
    interrupted: KeyboardInterrupt | None = None
    while True:
        try:
            wait(futures)
            break
        except KeyboardInterrupt as error:
            interrupted = error
    if interrupted is not None:
        raise interrupted
