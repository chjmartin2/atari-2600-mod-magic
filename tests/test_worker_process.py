import multiprocessing
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from modmagic.progress import Cancelled, Relay
from modmagic.worker_process import run_isolated


def _return_array(values, *, progress):
    progress(None, "Working")
    progress.candidate(("measured", values[0, 0]))
    return values + 1


def _notify_array(values, *, progress):
    progress.candidate(("audition", values))
    progress.candidate(("audition", values + 1))
    return "done"


def _blocked(marker, *, progress):
    progress.candidate(os.getpid())
    # Represents an opaque native call which cannot invoke progress or poll a token.
    time.sleep(1.5)
    Path(marker).touch()


def _fail(*, progress):
    raise ValueError("bad cartridge")


def _crash(*, progress):
    os._exit(17)


class StoppableWorkerTests(unittest.TestCase):
    def test_large_result_and_callbacks(self):
        data = np.arange(4096 * 4096, dtype=np.int16).reshape((4096, 4096), order="F")
        messages, points = [], []
        progress = Relay(lambda f, m: messages.append(m), threading.Event())
        result = run_isolated(_return_array, (data,), progress, on_candidate=points.append)
        self.assertEqual(messages, ["Working"])
        self.assertEqual(points, [("measured", 0)])
        np.testing.assert_array_equal(result, data + 1)

    def test_stop_terminates_process_blocked_between_checkpoints(self):
        stop = threading.Event()
        pids = []

        def started(pid):
            pids.append(pid)
            stop.set()

        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "finished"
            with self.assertRaises(Cancelled):
                run_isolated(_blocked, (marker,), Relay(lambda *_: None, stop), on_candidate=started)
            self.assertEqual(len(pids), 1)
            self.assertNotIn(pids[0], [child.pid for child in multiprocessing.active_children()])
            self.assertFalse(marker.exists())

    def test_large_intermediate_auditions_remain_ordered(self):
        values = np.arange(450000, dtype=np.int16)
        events = []
        result = run_isolated(
            _notify_array, (values,), Relay(lambda *_: None, threading.Event()), on_candidate=events.append
        )
        self.assertEqual(result, "done")
        self.assertEqual([event[0] for event in events], ["audition", "audition"])
        np.testing.assert_array_equal(events[0][1], values)
        np.testing.assert_array_equal(events[1][1], values + 1)

    def test_error_exit_and_subsequent_run(self):
        progress = Relay(lambda *_: None, threading.Event())
        with self.assertRaisesRegex(ValueError, "bad cartridge"):
            run_isolated(_fail, (), progress)
        with self.assertRaisesRegex(RuntimeError, "exited with code 17"):
            run_isolated(_crash, (), progress)
        data = np.array([[3]])
        np.testing.assert_array_equal(run_isolated(_return_array, (data,), progress), [[4]])

    def test_inline_caller_receives_events_and_precancelled_call_does_no_work(self):
        data = np.array([[4]])
        states, progress = [], []
        np.testing.assert_array_equal(
            run_isolated(
                _return_array, (data,), lambda *args: progress.append(args), on_candidate=states.append
            ),
            [[5]],
        )
        self.assertEqual(states, [("measured", 4)])
        self.assertEqual(progress, [(None, "Working")])
        stop = threading.Event()
        stop.set()
        with self.assertRaises(Cancelled):
            run_isolated(_fail, (), Relay(lambda *_: None, stop))
