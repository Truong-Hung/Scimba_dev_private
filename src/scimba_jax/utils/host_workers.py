"""Host set-up work in worker processes, overlapped with the main thread.

A few set-up steps are pure numpy / scipy / LAPACK on host arrays (the
nested dissection of :func:`~...basis.continuity.extraction_from_constraints`,
seconds per multigrid level). Threads would share the GIL with the main
thread's Python; worker processes run them beside it. A worker is a fresh
interpreter (``python -m scimba_jax.utils.host_workers``) that reads jobs
``(fn, args, kwargs)`` from a pipe and writes back their results: never a
fork of a process running JAX's threads, and never an import of the
caller's ``__main__`` (what ``multiprocessing``'s ``spawn`` does, which
reruns an unguarded script). Its JAX is on the CPU (no GPU memory taken)
and has the caller's ``jax_enable_x64``.

``SCIMBA_HOST_WORKERS`` sets the number of workers (default
``min(3, cores available - 1)``: none on one core, nor on Windows); 0 runs
every job inline, in the caller. A worker that cannot start or that dies
leaves its jobs to the caller, inline: the same result, bit for bit.
``SCIMBA_SETUP_THREADS=0`` keeps the threaded set-up steps in order. The
functions sent must be importable (module level) and their arguments and
results picklable. See utils NOTES, "Host workers".
"""

from __future__ import annotations

import atexit
import os
import pickle
import struct
import subprocess
import sys
import threading
from concurrent.futures import Future
from typing import Any, Callable


def _default_workers() -> int:
    """``min(3, available cores - 1)``: the cores of this process (affinity, a job)."""
    if os.name == "nt":  # no pass_fds
        return 0
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        available = os.cpu_count() or 1
    return max(0, min(3, available - 1))


#: Worker processes; 0: every job inline.
HOST_WORKERS = int(os.environ.get("SCIMBA_HOST_WORKERS", _default_workers()))
#: Whether set-up steps may run in threads of this process (the finest level
#: beside the transfers, the multigrid levels); 0: in order, as before.
SETUP_THREADS = os.environ.get("SCIMBA_SETUP_THREADS", "1") != "0"

#: What a worker's environment sets: its JAX on the CPU, no device visible to
#: CUDA or ROCm, no preallocation, no workers of its own.
WORKER_ENV = {
    "JAX_PLATFORMS": "cpu",
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    "SCIMBA_HOST_WORKERS": "0",
    "SCIMBA_SETUP_THREADS": "0",
}

_HEADER = struct.Struct("<Q")
_lock = threading.Lock()
_workers: list = []
_failed = False  # a worker could not start: no more attempts


class WorkerLostError(RuntimeError):
    """The worker of a job exited (or could not take it); the job runs inline."""


def _send(stream: Any, payload: Any) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(_HEADER.pack(len(data)))
    stream.write(data)
    stream.flush()


def _receive(stream: Any) -> Any:
    header = stream.read(_HEADER.size)
    if len(header) < _HEADER.size:
        raise EOFError
    (size,) = _HEADER.unpack(header)
    data = stream.read(size)
    if len(data) < size:
        raise EOFError
    return pickle.loads(data)


class _Worker:
    """One worker process, its pending jobs and the thread that reads its results."""

    def __init__(self, preload: tuple):
        import scimba

        jobs_r, jobs_w = os.pipe()
        results_r, results_w = os.pipe()
        # the caller's precision: what a Python float becomes
        x64 = "1" if scimba.xp.asarray(1.0).dtype.itemsize == 8 else "0"
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-m", __name__, str(jobs_r), str(results_w), x64]
                + list(preload),
                pass_fds=(jobs_r, results_w),
                env=dict(os.environ, **WORKER_ENV),
                stdin=subprocess.DEVNULL,
            )
        finally:
            os.close(jobs_r)
            os.close(results_w)
        self._jobs = os.fdopen(jobs_w, "wb")
        self._results = os.fdopen(results_r, "rb")
        self.pending: dict = {}
        self.alive = True
        self._next = 0
        threading.Thread(target=self._read, daemon=True).start()

    def submit(self, fn: Callable, args: tuple, kwargs: dict) -> Future:
        future: Future = Future()
        with _lock:
            job = self._next
            self._next += 1
            self.pending[job] = future
        try:
            _send(self._jobs, (job, fn, args, kwargs))
        except (OSError, ValueError) as err:  # a dead pipe: the caller runs it
            with _lock:
                self.pending.pop(job, None)
            if not future.done():
                future.set_exception(WorkerLostError(f"host worker gone: {err}"))
        return future

    def _read(self) -> None:
        while True:
            try:
                job, ok, value = _receive(self._results)
            except Exception:  # the worker exited: its jobs go back to the caller
                with _lock:
                    self.alive = False
                    pending, self.pending = self.pending, {}
                for future in pending.values():
                    future.set_exception(WorkerLostError("host worker exited"))
                return
            with _lock:
                future = self.pending.pop(job)
            if ok:
                future.set_result(value)
            else:
                future.set_exception(value)

    def close(self) -> None:
        """End the worker: its job pipe closed, it exits on end of file."""
        try:
            self._jobs.close()
            self.process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        try:
            self._results.close()
        except (OSError, ValueError):
            pass


class _Job:
    """A job's future; ``result()`` runs it inline if its worker was lost."""

    def __init__(self, future: Future, fn: Callable, args: tuple, kwargs: dict):
        self._future, self._call = future, (fn, args, kwargs)

    def done(self) -> bool:
        """Whether the job has finished (or its worker was lost)."""
        return self._future.done()

    def result(self) -> Any:
        """The job's result (its exception raised); inline if its worker was lost."""
        try:
            return self._future.result()
        except WorkerLostError:
            fn, args, kwargs = self._call
            return fn(*args, **kwargs)


def start(preload: tuple = ()) -> None:
    """Start the workers now (they import ``preload`` while the caller goes on).

    A worker that cannot be started disables the workers: jobs then run
    inline.

    Args:
        preload: Module names each worker imports first.
    """
    global _failed
    with _lock:
        if _failed:
            return
        try:
            while len(_workers) < HOST_WORKERS:
                _workers.append(_Worker(tuple(preload)))
        except OSError:
            _failed = True


def submit(fn: Callable, *args: Any, **kwargs: Any) -> Any:
    """``fn(*args, **kwargs)`` in the least busy worker, or inline without workers.

    Args:
        fn: A module-level function.
        *args: Its arguments.
        **kwargs: Its keyword arguments.

    Returns:
        An object with ``result()`` and ``done()``: the result (inline:
        already computed, an exception of ``fn`` raised at ``result()``).
    """
    start()
    with _lock:
        alive = [w for w in _workers if w.alive] if HOST_WORKERS > 0 else []
        worker = min(alive, key=lambda w: len(w.pending)) if alive else None
    if worker is None:
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as err:  # noqa: BLE001 - delivered through the future
            future.set_exception(err)
        return future
    return _Job(worker.submit(fn, args, kwargs), fn, args, kwargs)


def worker_pids() -> list:
    """The process ids of the live workers (to measure their memory).

    Returns:
        The pids.
    """
    return [w.process.pid for w in _workers if w.alive]


@atexit.register
def _shutdown() -> None:
    for worker in _workers:
        worker.close()


def _serve(jobs_fd: int, results_fd: int, x64: str, preload: list) -> None:
    """The worker's loop: run each job, write its result (or its exception)."""
    import importlib

    import jax

    jax.config.update("jax_enable_x64", x64 == "1")
    for name in preload:
        importlib.import_module(name)
    jobs = os.fdopen(jobs_fd, "rb")
    results = os.fdopen(results_fd, "wb")
    while True:
        try:
            job, fn, args, kwargs = _receive(jobs)
        except EOFError:
            return
        try:
            payload = (job, True, fn(*args, **kwargs))
        except Exception as err:  # noqa: BLE001 - sent back to the caller
            payload = (job, False, err)
        try:
            _send(results, payload)
        except BrokenPipeError:  # the caller is gone
            return


if __name__ == "__main__":
    _serve(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:])
