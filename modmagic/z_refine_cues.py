"""Fast mixed-cue auditions for candidate screening. Final checks use the full ROM renderer."""
from bisect import bisect_right
from dataclasses import dataclass, replace

import numpy as np

from . import led_filter
from .dac import volume_dac


def changed_ticks(timeline):
    """Discard repeated tracker states before scheduling alternative sample rates."""
    if not hasattr(timeline, 'ticks'):
        return timeline
    # Voice equality includes the trigger serial, volume, pitch and offset.
    # Filtering equal adjacent snapshots therefore preserves every emitted
    # change, even when several tracker ticks share a playback frame.
    changed = []
    previous = None
    for moment, voices in timeline.ticks:
        if voices != previous:
            changed.append((moment, voices))
            previous = voices
    return replace(timeline, ticks=changed)


def cue_spans(segments, count, rate, *, limit=3):
    """Sample an instrument's note onsets and the interior of its longest held note."""
    if not segments:
        return ()
    width = min(count, max(1, round(rate)))
    longest = max(segments, key=lambda s: s[1] - s[0])
    anchors = [segments[i][0] for i in np.linspace(0, len(segments)-1, limit, dtype=int)]
    if longest[1] - longest[0] > 1.5:
        anchors.append((longest[0] + longest[1]) / 2)
    starts = sorted({min(count - width, max(0, round((t - .16) * rate))) for t in anchors})
    result = []
    for start in starts:
        if not result or start-result[-1][0]>=max(1,width//4):
            result.append((start,start+width))
    return tuple(result)


def _wrap(position, end, loop):
    return np.where(position < end, position, (position-loop) % (end-loop) + loop)


@dataclass
class _Voice:
    start: int
    sid: int
    gain: int
    phase: int
    step: int


def _voice_runs(events, prepared, per_frame, stop):
    # Jump once per tracker change. Phase is the accumulator immediately
    # before the next DAC read (including a pending wrap after the last read).
    runs = [[_Voice(0,0,0,0,0)] for _ in range(4)]
    for frame,changes in events:
        start = frame * per_frame
        if start >= stop:
            break
        for ch,(sid,gain,trig,step,offset) in changes.items():
            old = runs[ch][-1]
            phase = old.phase
            n = start - old.start
            if trig:
                phase = offset
            elif n:
                sm = prepared[old.sid]
                end,loop = len(sm.pcm)<<16, sm.loop_start<<16
                if loop == end:
                    phase = min(end,phase + n * old.step)
                else:
                    last = phase + (n-1) * old.step
                    if last >= end:
                        last = (last-loop) % (end-loop) + loop
                    phase = last + old.step
            state = _Voice(start,sid,gain,phase,step)
            if n:
                runs[ch].append(state)
            else:
                runs[ch][-1] = state
    return runs


class CueMix:
    """A fixed sample geometry exposes read indices/gains for all replacements at that geometry."""
    def __init__(self, sid, prepared, events, spans, result, settings, *, runs=None):
        self.dac = volume_dac(settings.dual_volume)
        self.dither = settings.output_dither
        self.spans = spans
        self.slots = []
        per_frame = result.report['samples_per_frame']
        if runs is None:
            runs = _voice_runs(events, prepared, per_frame, spans[-1][1])
        starts = [[v.start for v in voice] for voice in runs]
        switches = sorted(dict(result.report.get('filter_events', ())).items())
        self.filter = None
        if result.report.get('led_filter'):
            # Linear Q12 impulse for screening, with warm-up. The full
            # renderer checks every finalist with the integer filter and DAC.
            b,a1,a2 = (v/4096. for v in led_filter.coefficients(settings.mixer_rate))
            kernel = np.zeros(64)
            for i in range(len(kernel)):
                kernel[i] = (b*(1,2,1)[i] if i<3 else 0) - (a1*kernel[i-1] if i else 0) - (a2*kernel[i-2] if i>=2 else 0)
            self.filter = kernel
        for first,end in spans:
            warm = max(0, first - 64)
            other = np.zeros(end-warm, np.int32)
            reads = []
            for ch,voice in enumerate(runs):
                idx = bisect_right(starts[ch],warm)-1
                while idx<len(voice) and voice[idx].start<end:
                    v=voice[idx]
                    next_at = voice[idx+1].start if idx+1<len(voice) else end
                    a,b=max(warm,v.start),min(end,next_at)
                    if v.gain and b>a:
                        sm=prepared[v.sid]
                        sample_end,loop=len(sm.pcm)<<16,sm.loop_start<<16
                        pos=v.phase+np.arange(a-v.start,b-v.start,dtype=np.int64)*v.step
                        if loop<sample_end:
                            pos=_wrap(pos,sample_end,loop)
                        else:
                            # pos is monotone until the next event, so the
                            # one-shot contributes only its audible prefix.
                            valid=pos.searchsorted(sample_end)
                            pos=pos[:valid]
                        if len(pos):
                            indices=(pos>>16).astype(np.int32)
                            target=slice(a-warm,a-warm+len(pos))
                            if v.sid==sid:
                                reads.append((target,indices,v.gain))
                            else:
                                other[target]+=sm.pcm[indices].astype(np.int32)*v.gain
                    idx+=1
            mask=None
            if self.filter is not None:
                mask=np.zeros(len(other),bool)
                for i,(frame,on) in enumerate(switches):
                    if on:
                        until=switches[i+1][0]*per_frame if i+1<len(switches) else end
                        a,b=max(warm,frame*per_frame),min(end,until)
                        if a<b:mask[a-warm:b-warm]=True
            self.slots.append((other,reads,first-warm,mask))

    def pcm8(self, sample, *, indices=None):
        clips=[]
        slots=self.slots if indices is None else (self.slots[i] for i in indices)
        for other,reads,offset,mask in slots:
            raw=other.copy()
            for target,indices,gain in reads:
                raw[target]+=sample.pcm[indices].astype(np.int32)*gain
            if mask is not None and mask.any():
                raw[mask]=np.rint(np.convolve(raw,self.filter,'full')[:len(raw)][mask]).astype(np.int32)
            # The carry at this cue start may differ from the continuous song.
            # Keep the same local initialization across candidates. Acceptance
            # always renders continuous DAC history from the beginning.
            levels,_,_=self.dac.quantize(raw,self.dither,self.dac.initial_carry)
            clips.append((levels[offset:]*self.dac.pcm8_step).astype(np.int8))
        return clips

    def correction(self, sample, original):
        """Propose changes to source points from the error where the tracker reads them.

        The approximate linear fit is only a candidate generator. Give each cue
        equal duration and damp points that occur just once at low tracker gain.
        """
        size=len(sample.pcm)
        residual_sum=np.zeros(size,np.float64)
        weight_sum=np.zeros(size,np.float64)
        for (first,end),(other,reads,offset,_) in zip(self.spans,self.slots):
            mixed=other.copy()
            for target,indices,gain in reads:
                mixed[target]+=sample.pcm[indices].astype(np.int32)*gain
            # Ignore pre-roll and the reference's zero-width 8-bit interval.
            target_mix=original[first:end].astype(np.float64)*64+31.5
            residual=np.pad(np.clip(target_mix-mixed[offset:],-2048.,2048.),(offset,0))
            for target,indices,gain in reads:
                skip=max(0,offset-target.start)
                valid=indices[skip:]
                if len(valid):
                    residual_sum+=np.bincount(valid,weights=residual[target][skip:]*gain,minlength=size)
                    weight_sum+=np.bincount(valid,minlength=size)*(gain**2)
        return residual_sum/(weight_sum+32**2)
