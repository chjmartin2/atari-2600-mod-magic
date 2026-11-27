"""Score decoded sample packets in a four-voice passage from the OpenMPT master."""
from dataclasses import asdict, replace
from functools import cached_property
from hashlib import sha256
from itertools import chain,takewhile

import numpy as np

from . import led_filter
from .audio import FPS,samples_per_frame
from .convert import Result, schedule_voice_events
from .musical_detail import DetailCue
from .openmpt_output import at_playback_rate, record_physical_bank
from .openmpt_trace import RecordingReference
from .song_snr import AUDIBLE_BAND, FULL_BAND, band_energy, snr_db
from .target_recording import Analysis48Scorer, pad_to_frames, recorded_frame


def plan_bank(timeline, settings, packets, events, frames):
    switches = led_filter.schedule(timeline, settings, frames)
    info = dict(settings=asdict(settings), samples_per_frame=samples_per_frame(settings),
                filter_events=list(switches.items()), led_filter=any(switches.values()))
    return Result(b'', packets, events, frames, info, [])


class RecordingSNR:
    def __init__(self, source):
        self.source = source
        self.errors = RecordingReference(source)

    @cached_property
    def band_power(self):
        return band_energy(self.source, 48000)

    def band_snr(self, audio):
        return snr_db(self.band_power, band_energy(self.source-audio, 48000))

    def full_snr(self, errors):
        if errors['snr_db'] is None and self.errors.power>0:
            return float('inf')
        return errors['snr_db']


def aligned_z(source, audio):
    """Use the same fixed-alignment Z objective as the native tuner, at 48 kHz."""
    import ctypes
    from .perceptual import _library
    value = ctypes.c_float()
    status = _library().zimtohrli_aligned_distance(source, len(source), audio, len(audio), ctypes.byref(value))
    if status or not 0 <= value.value <= 1:
        raise RuntimeError(f'Aligned OpenMPT comparison failed (status {status}).')
    return value.value


def cost(score, objective):
    # The byte allocator accumulates costs. Use a bounded monotone transform of
    # SNR so an exact match does not turn an entire allocation into -infinity.
    if objective in (FULL_BAND, AUDIBLE_BAND):
        snr = score[objective]
        return 1. if snr is None else 1./(1.+10**(min(300., snr)/20.))
    return score['aligned_z'] if objective == 'zimtohrli' else score['z']


def _cues(bank):
    """Choose the half-second with the most exposed audible reads of each sample."""
    count = bank.report['samples_per_frame']
    bits = bank.report.get('phase_bits', 16)
    width = min(30, bank.frames)
    shares = {}
    states = [(0, 0, 0)]*4
    phases = [0]*4
    boundaries = [*bank.events, (bank.frames, {})]
    for (frame, changes), (end, _) in zip(boundaries, boundaries[1:]):
        for ch, (sid, gain, trig, step, offset) in changes.items():
            states[ch] = sid, gain, step
            if trig:
                phases[ch] = (offset << bits) >> 16
        for ch, (sid, gain, step) in enumerate(states):
            packet = bank.prepared[sid]
            remaining = (len(packet.pcm) << bits) - phases[ch]
            loops = packet.loop_start < len(packet.pcm)
            length = (end-frame)*count
            reads = length
            if not loops:
                if remaining <= 0:
                    reads = 0
                elif step:
                    reads = min(length,(remaining+step-1)//step)
            if sid and gain and reads:
                profile = shares.get(sid)
                if profile is None:
                    profile = shares[sid] = np.zeros(bank.frames)
                whole, partial = divmod(reads, count)
                profile[frame:frame+whole] += gain
                if partial:
                    profile[frame+whole] += gain*partial/count
            phases[ch] += step*length
    if not shares:
        return {}
    total = np.maximum(1., sum(shares.values()))
    result = {}
    for sid, profile in shares.items():
        weights = np.r_[0., np.cumsum(profile/total)]
        first = int(np.argmax(weights[width:]-weights[:-width]))
        result[sid] = first, first+width
    return result


def instrument_snr(bank, source, audio):
    """A full-mix cue SNR in each instrument's exposed passage, on the master clock."""
    result = {}
    for sid, (first, past) in _cues(bank).items():
        a,b = recorded_frame(first*262),recorded_frame(past*262)
        target=RecordingSNR(source[a:b])
        result[sid] = target.full_snr(target.errors.errors(audio[a:b]))
    return result


def _slice_bank(bank, first, past):
    """Seek the four phase accumulators from reset, including loops and offsets."""
    count = bank.report['samples_per_frame']
    bits = bank.report.get('phase_bits', 16)
    states = [(0,0,0)]*4
    phases = [0]*4
    previous = 0
    events = dict(bank.events)
    prior=takewhile(lambda event:event[0]<first,bank.events)
    for frame, changes in chain(prior,[(first,{})]):
        for ch, (sid, gain, step) in enumerate(states):
            packet = bank.prepared[sid]
            limit, loop = len(packet.pcm)<<bits, packet.loop_start<<bits
            pos = phases[ch] + (frame-previous)*count*step
            if pos >= limit:
                pos = limit if loop == limit else loop + (pos-loop)%(limit-loop)
            phases[ch] = pos
        for ch, (sid,gain,trig,step,offset) in changes.items():
            states[ch] = sid,gain,step
            if trig:
                phases[ch] = (offset << bits) >> 16
        previous = frame
    initial = {}
    for ch, (sid,gain,step) in enumerate(states):
        offset = (phases[ch] << 16) >> bits
        if ch in events.get(first, {}):
            sid,gain,trig,step,new_offset = events[first][ch]
            if trig:
                offset = new_offset
        initial[ch] = sid,gain,1,step,offset
    clipped = [(0,initial), *((f-first,c) for f,c in bank.events if first<f<past)]
    switches = dict(bank.report.get('filter_events', ()))
    state = next((v for f,v in sorted(switches.items(), reverse=True) if f<=first), False)
    filters = [(0,state), *((f-first,v) for f,v in switches.items() if first<f<past)]
    return replace(bank, events=clipped, frames=past-first, report=dict(bank.report,filter_events=filters))


class SamplePassages:
    """One fixed reference and background per sample; share pitch schedules and scores."""
    def __init__(self, comparison, timeline, settings, base, objective):
        self.comparison, self.timeline, self.settings = comparison, timeline, settings
        self.objective = objective
        self.original = plan_bank(timeline,settings,base[0],base[2],base[3])
        self.bank = at_playback_rate(self.original, comparison.count, physical_encore=comparison.physical_encore)
        self.cues = _cues(self.bank)
        self.sources = {}
        self.geometry = {}
        self.cache = {}
        self.audio_scores = {}

    def close(self):
        for _,_,scorer in self.sources.values():
            scorer.close()

    def measure(self, sid, packet):
        if sid not in self.cues:
            return dict(openmpt_cue_48k=None, score=0.)
        first,past = self.cues[sid]
        keep = max(0,first-12)  # 200 ms warm-up for the output filters and quantizer.
        a,b = (recorded_frame(f*262) for f in (first,past))
        if sid not in self.sources:
            source = self.comparison.source[a:b]
            source = pad_to_frames(source,b-a)
            self.sources[sid] = RecordingSNR(source),DetailCue(source,48000,normalized=True),Analysis48Scorer(source)
        key = (sid,len(packet.pcm),packet.loop_start,packet.divide)
        signature = (*key, sha256(packet.pcm).digest())
        if signature in self.cache:
            return self.cache[signature]
        if key not in self.geometry:
            packets = list(self.original.prepared)
            old = packets[sid]
            packets[sid] = packet
            events = self.original.events
            if (len(old.pcm),old.loop_start,old.divide) != key[1:]:
                # Keep an extra frame so the scheduler's end-of-excerpt clamp
                # cannot fold a later tick onto the final scored frame.
                end=min(self.settings.end or self.timeline.duration,self.settings.start+(past+1)/FPS)
                events,_ = schedule_voice_events(self.timeline,packets,replace(self.settings,end=end))
            bank = replace(self.bank,prepared=packets,events=events)
            self.geometry[key] = _slice_bank(bank,keep,past)
        short = self.geometry[key]
        packets = list(short.prepared)
        packets[sid] = packet
        audio = record_physical_bank(replace(short,prepared=packets),self.comparison.renderer,
                                     physical_encore=self.comparison.physical_encore)
        start = a-recorded_frame(keep*262)
        audio = pad_to_frames(audio[start:start+b-a],b-a)
        audio_key = sid,sha256(audio).digest()
        if audio_key in self.audio_scores:
            self.cache[signature]=self.audio_scores[audio_key]
            return self.cache[signature]
        reference, detail, scorer = self.sources[sid]
        errors = reference.errors.errors(audio)
        loss = detail.losses(audio)
        z = scorer.score(audio)
        score = dict(z=z,full=reference.full_snr(errors))
        if self.objective == AUDIBLE_BAND:
            score[AUDIBLE_BAND] = reference.band_snr(audio)
        if self.objective == 'zimtohrli':
            score['aligned_z'] = aligned_z(reference.source,audio)
        values = [errors['rms'],errors['mae'],loss['tone'] or 0.,loss['attack'] or 0.,z]
        result = dict(openmpt_values=values,openmpt_cue_48k=(a,b),openmpt_cue_snr_db=score[FULL_BAND],
                      missing_axes=[n for n,k in ((2,'tone'),(3,'attack')) if loss[k] is None],
                      score=cost(score,self.objective))
        self.cache[signature] = self.audio_scores[audio_key] = result
        return result
