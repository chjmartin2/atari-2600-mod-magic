"""Share one cancellable sample preparation across waveform, Apply and Audition."""
from concurrent.futures import Future, TimeoutError
from dataclasses import replace
import threading

from .playback_analysis import prepare_for_song
from .progress import Cancelled, Relay
from .worker_process import run_isolated


def packet_key(mod, timeline, settings, options, index, option):
    return (id(mod), id(timeline), tuple(vars(settings).values()), index,
            tuple(tuple(vars(option if i == index else o).values()) for i, o in enumerate(options)))


def _prepare(args, future, cancelled, finished):
    # Keep the Tk controller on the main thread, including during teardown.
    progress = Relay(lambda *_: None, cancelled)
    try:
        value = run_isolated(prepare_for_song, args, progress)
    except Exception as exc:
        future.set_exception(exc)
    else:
        future.set_result(value)
    finally:
        finished.set()


class PacketRequest:
    def __init__(self, app, key, mod, timeline, settings, options, index, option):
        self.app, self.key = app, key
        self.args = (mod, timeline, settings, [replace(o) for o in options], index, option)
        self.future = Future()
        self.cancelled = threading.Event()
        self.started = False
        self.timer = app.after(180, self.start)

    def _clear_timer(self):
        if self.timer is not None:
            self.app.after_cancel(self.timer)
            self.timer = None

    def stop(self):
        self.cancelled.set()
        self._clear_timer()

    def start(self):
        if self.started or self.cancelled.is_set():
            return
        self._clear_timer()
        self.started = True
        finished = threading.Event()
        self.app.packet_workers = [e for e in getattr(self.app, 'packet_workers', ()) if not e.is_set()]
        self.app.packet_workers.append(finished)
        threading.Thread(target=_prepare, args=(self.args, self.future, self.cancelled, finished),
                         name='workbench-sample-preview').start()
        self.timer = self.app.after(60, self._poll)

    def _poll(self):
        self.timer = None
        if self.cancelled.is_set():
            return
        if self.future.done():
            self.app.refresh_sample()
        else:
            self.timer = self.app.after(60, self._poll)

    def wait(self, progress):
        while True:
            if self.cancelled.is_set():
                raise Cancelled()
            progress(None, 'Preparing the selected instrument')
            try:
                return self.future.result(timeout=.08)
            except TimeoutError:
                if self.future.done():
                    return self.future.result()
