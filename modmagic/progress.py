"""Optional progress callbacks; workers never access Tk widgets."""
import time
from collections import deque


class Cancelled(Exception):
    """A superseded background calculation can stop at its next checkpoint."""


def report(callback, fraction, message):
    if callback is not None:
        callback(fraction, message)


class StepMessage(str):
    """The accompanying fraction counts completed build steps, independent of duration."""


class WorkUnits(str):
    """A count of comparable units within this task, separate from overall build progress."""

    def __new__(cls, text, completed, total, task):
        value = super().__new__(cls, text)
        value.completed = completed
        value.total = total
        value.task = task
        return value

    def __getnewargs__(self):
        return str(self), self.completed, self.total, self.task


class StageEstimate:
    """Estimate the current batch only after observing several timed advances."""

    def __init__(self):
        self.task = None
        self.total = 0
        self.observations = deque(maxlen=32)

    def observe(self, message, now):
        if not isinstance(message, WorkUnits):
            self.task = None
            self.observations.clear()
            return
        done, total = message.completed, message.total
        if (self.task != message.task or total != self.total or
                (self.observations and done < self.observations[-1][1])):
            self.observations.clear()
        self.task, self.total = message.task, total
        if not self.observations or done != self.observations[-1][1]:
            self.observations.append((now, done))

    def remaining(self, now):
        if len(self.observations) < 3:
            return None
        first_time, first_done = self.observations[0]
        last_time, last_done = self.observations[-1]
        elapsed = last_time - first_time
        quiet = now - last_time
        if elapsed < 1 or last_done >= self.total or quiet > max(3, 3 * elapsed / (len(self.observations)-1)):
            return None
        predicted = (self.total - last_done) * elapsed / (last_done - first_done) - quiet
        return max(1, round(predicted)) if predicted > 0 else None


class _CountedStep(WorkUnits, StepMessage):
    """An outer build step with an independently timed inner batch."""


class BuildStep:
    def __init__(self, callback, number, total, name):
        self.callback = callback
        self.candidate = getattr(callback, 'candidate', None)
        self.fraction = (number - 1) / total
        self.span = 1 / total
        self.label = f'Step {number} of {total} · {name}'
        if isinstance(callback, BuildStep):
            self.callback = callback.callback
            self.fraction = callback.fraction + self.fraction * callback.span
            self.span *= callback.span
            self.label = f'{callback.label} · {name}'
        self(None, '')

    def __call__(self, _local_fraction, message):
        # A sample, candidate or timing trial can finish repeatedly within a step.
        # Only the caller that advances to the next build step advances the gauge.
        text = f'{self.label} — {message}' if message else self.label
        status = (_CountedStep(text,message.completed,message.total,(self.label,message.task))
                  if isinstance(message,WorkUnits) else StepMessage(text))
        report(self.callback, self.fraction, status)


class Relay:
    """Throttle UI notifications while checking cancellation at every call."""
    def __init__(self, output, cancelled, interval=.08):
        self.output=output; self.cancelled=cancelled; self.interval=interval
        self.last=-float('inf'); self.last_step=None

    def __call__(self, fraction, message):
        if self.cancelled.is_set(): raise Cancelled()
        now=time.monotonic()
        step=fraction if isinstance(message,StepMessage) else None
        if now-self.last>=self.interval or fraction==1 or step!=self.last_step:
            self.last_step=step
            self.last=now; self.output(fraction,message)


def optimization_progress(fraction, remaining=None):
    # These fractions include unlike operations (packet search, allocation and
    # song rendering). They describe milestones, never a wall-clock forecast.
    percent=100 if fraction>=1 else int(100*fraction)
    text=f'{percent}% of work plan'
    if remaining is not None:
        text+=f' | ~{remaining//60}:{remaining%60:02d} left in this batch'
    return text
