"""Run a GUI calculation in an owned process so Stop also interrupts native calls."""

import multiprocessing
from pathlib import Path
import pickle
import tempfile
import time

from .progress import Cancelled, StepMessage


def _check(event):
    if event.is_set():
        raise Cancelled()


class _Notifications:
    def __init__(self, progress, candidate):
        self.progress = progress
        self.candidate = candidate or self._ignore

    @staticmethod
    def _ignore(_event):
        pass

    def __call__(self, fraction, message):
        if self.progress is not None:
            self.progress(fraction, message)


class _Transfer:
    """Check Stop during bulk NumPy reads/writes as well as between pickle records."""

    block = 1024 * 1024

    def __init__(self, stream, event):
        self.stream = stream
        self.event = event

    def write(self, data):
        view = memoryview(data).cast("B")
        for i in range(0, len(view), self.block):
            _check(self.event)
            self.stream.write(view[i : i + self.block])
        return len(view)

    def readinto(self, data):
        view = memoryview(data).cast("B")
        used = 0
        while used < len(view):
            _check(self.event)
            n = self.stream.readinto(view[used : used + self.block])
            if not n:
                break
            used += n
        return used

    def read(self, count):
        _check(self.event)
        if count <= self.block:
            return self.stream.read(count)
        data = bytearray(count)
        used = self.readinto(data)
        return data if used == count else data[:used]

    def readline(self):
        _check(self.event)
        return self.stream.readline()


def _calculate(function, directory, sender, send_candidates):
    with sender:
        last = float("-inf")
        last_step = None
        sequence = 0

        def progress(fraction, message):
            nonlocal last, last_step
            now = time.monotonic()
            step = fraction if isinstance(message, StepMessage) else None
            if now - last >= 0.04 or fraction == 1 or step != last_step:
                sender.send(("progress", (fraction, message)))
                last = now
                last_step = step

        def candidate(event):
            nonlocal sequence
            data = pickle.dumps(("candidate", event), protocol=pickle.HIGHEST_PROTOCOL)
            if len(data) <= 256 * 1024:
                sender.send_bytes(data)
                return
            # Tuner auditions can include complete PCM arrays. Keep large,
            # cancellable handoffs off the progress pipe in both directions.
            sequence += 1
            (directory / f"event-{sequence}").write_bytes(data)
            sender.send(("event-file", sequence))

        try:
            with (directory / "args").open("rb") as src:
                args = pickle.load(src)
            value = function(
                *args, progress=_Notifications(progress, candidate if send_candidates else None)
            )
            # Large PCM arrays and complete cartridge objects can exceed a
            # platform pipe's message size and should never block status delivery.
            with (directory / "result").open("wb") as dest:
                pickle.dump(value, dest, protocol=pickle.HIGHEST_PROTOCOL)
            sender.send(("ready", None))
        except Exception as exc:
            try:
                sender.send(("error", exc))
            except (TypeError, AttributeError, pickle.PicklingError):
                sender.send(("error", RuntimeError(f"{type(exc).__name__}: {exc}")))


def run_isolated(function, args, progress, *, on_candidate=None):
    """Call an importable function(*args, progress=...) with optional candidate events.

    GUI Relay callbacks supply a stop Event. Callers without a token run inline.
    No progress callback, Tk widget or process-local native handle crosses into
    the worker. Only complete results are handed back to the caller.
    """
    stop = getattr(progress, "cancelled", None)
    if stop is None:
        return function(*args, progress=_Notifications(progress, on_candidate))
    _check(stop)
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="modmagic-worker-") as name:
        directory = Path(name)
        with (directory / "args").open("wb") as dest:
            pickle.dump(args, _Transfer(dest, stop), protocol=pickle.HIGHEST_PROTOCOL)
        _check(stop)
        reader, sender = context.Pipe(duplex=False)
        process = context.Process(
            target=_calculate,
            args=(function, directory, sender, on_candidate is not None),
            name="MOD Magic calculation",
            daemon=True,
        )
        complete = False
        try:
            process.start()
            sender.close()
            while True:
                _check(stop)
                if not reader.poll(0.04):
                    if not process.is_alive() and not reader.poll():
                        raise RuntimeError(f"Calculation process exited with code {process.exitcode}.")
                    continue
                try:
                    kind, value = reader.recv()
                except EOFError as exc:
                    _check(stop)
                    process.join(0.1)
                    raise RuntimeError(f"Calculation process exited with code {process.exitcode}.") from exc
                _check(stop)
                if kind == "event-file":
                    path = directory / f"event-{value}"
                    with path.open("rb") as src:
                        kind, value = pickle.load(_Transfer(src, stop))
                    path.unlink()
                    _check(stop)
                if kind == "error":
                    raise value
                if kind == "progress":
                    progress(*value)
                elif kind == "candidate":
                    on_candidate(value)
                elif kind == "ready":
                    with (directory / "result").open("rb") as src:
                        result = pickle.load(_Transfer(src, stop))
                    _check(stop)
                    complete = True
                    return result
        finally:
            if process.pid is not None:
                if not complete and process.is_alive():
                    process.terminate()
                process.join(0.5)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()
            sender.close()
            reader.close()
