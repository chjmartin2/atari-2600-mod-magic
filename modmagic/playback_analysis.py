"""Instrument access and fidelity measured on the exporter's actual schedule.

No points are deleted from inside an instrument. Read weights are recomputed
for each rate/length/excerpt; filtering still sees the complete source waveform.
"""
from collections import Counter
from dataclasses import replace
import math
import numpy as np
from .convert import Prepared, prepare, schedule_voice_events
from .audio import sample_rate, samples_per_frame
from .progress import report
from .song_snr import snr_db


def playback_option(option,settings):
    # Excerpts restart phases, so a full-song tail proof no longer applies.
    return replace(option,tail_limit=0) if settings.start or settings.end else option


def metadata(sample, option):
    if option.mute or not len(sample.pcm):
        return Prepared(np.zeros(1,dtype=np.int16),b'',1,8,option.divide)
    end=min(len(sample.pcm),option.trim) if option.trim else len(sample.pcm)
    looping=option.preserve_loop and sample.loop_start<sample.loop_end
    if looping:
        if end<sample.loop_end:raise ValueError('Trim would cut the preserved loop.')
        end=sample.loop_end
    n=max(1,(end+option.divide-1)//option.divide)
    if option.tail_limit and not looping:n=min(n,max(1,(option.tail_limit+option.divide-1)//option.divide))
    loop=min(n-1,round(sample.loop_start/option.divide)) if looping else n
    return Prepared(np.zeros(n,dtype=np.int16),b'',loop,8,option.divide)


def advance(phase,step,count,sm):
    if not count:return phase
    end=len(sm.pcm)<<16;loop=sm.loop_start<<16
    if loop==end:return min(end,phase+count*step)
    last=phase+(count-1)*step
    if last>=end:last=(last-loop)%(end-loop)+loop
    return last+step


def indices(phase,step,count,sm):
    positions=phase+np.arange(count,dtype=np.int64)*step
    n=len(sm.pcm);loop=sm.loop_start
    if loop<n:
        positions=np.where(positions>=n<<16,(positions-(loop<<16))%((n-loop)<<16)+(loop<<16),positions)
    ids=positions>>16
    return np.minimum(ids,n-1),ids<n


def rewritten_sample_snr(mod, timeline, settings, requested, result, progress=None):
    """Channel energy by original instrument, comparing the actual rewritten program before the global mix."""
    used = {v.sample for _, voices in timeline.ticks for v in voices if v.sample}
    blank = Prepared(np.zeros(1, dtype=np.int16), b'\0', 1, 8, 1)
    reference = [blank]
    for sid, (sample, option) in enumerate(zip(mod.samples, requested, strict=True), 1):
        source = replace(playback_option(option, settings), codec='pcm', bits=8, divide=1, vq_usage=False)
        reference.append(prepare(sample, source, settings.filter, reference=True) if sid in used else blank)
    source_events, frames = schedule_voice_events(timeline, reference, settings, progress)
    if result.frames != frames:
        raise ValueError('The rewritten program must cover the original instrument comparison interval.')
    schedules = (dict(source_events), dict(result.events))
    boundaries = sorted(set(schedules[0]) | set(schedules[1]) | {frames})
    packets = (reference, result.prepared)
    states = [[(0, 0, 0)] * 4 for _ in schedules]
    phases = [[0] * 4 for _ in schedules]
    powers = {sid: [0, 0] for sid in used}
    spf = samples_per_frame(settings)
    for index, (frame, end) in enumerate(zip(boundaries, boundaries[1:])):
        if index % 128 == 0:
            report(progress, None, f'Measuring original instruments in rewritten playback · frame {frame:,}/{frames:,}')
        for side, schedule in enumerate(schedules):
            for channel, (sid, gain, trigger, step, offset) in schedule.get(frame, {}).items():
                states[side][channel] = sid, gain, step
                if trigger:
                    phases[side][channel] = offset
        for channel in range(4):
            owner = states[0][channel][0]
            count = (end - frame) * spf
            # A channel can borrow a different packet half-way through a note.
            # The original tracker ID still owns both the reference and the error.
            voices = []
            for bank, state in zip(packets, states):
                sid, gain, step = state[channel]
                voices.append((bank[sid], gain, step))
            if not owner or not any(gain for _, gain, _ in voices):
                for side, (packet, _, step) in enumerate(voices):
                    phases[side][channel] = advance(phases[side][channel], step, count, packet)
                continue
            while count:
                n = min(count, 16384)
                played = []
                for side, (packet, gain, step) in enumerate(voices):
                    phase = phases[side][channel]
                    ids, active = indices(phase, step, n, packet)
                    played.append(packet.pcm[ids].astype(np.int64) * gain * active)
                    phases[side][channel] = advance(phase, step, n, packet)
                a, b = played
                error = a - b
                powers[owner][0] += int(a @ a)
                powers[owner][1] += int(error @ error)
                count -= n
    return {sid: snr_db(power, error) for sid, (power, error) in powers.items()}


class PlaybackAnalysis:
    def __init__(self,mod,timeline,settings,options,index):
        self.mod=mod;self.timeline=timeline;self.settings=settings;self.index=index;self.sid=index+1
        self.options=[replace(playback_option(o,settings)) for o in options]
        self.source=mod.samples[index]
        self.reference_option=replace(self.options[index],codec='pcm',bits=8,divide=1,vq_usage=False)
        self.reference=prepare(self.source,self.reference_option,settings.filter,reference=True)
        self.base=[Prepared(np.zeros(1,dtype=np.int16),b'',1,8,1)]
        self.base.extend(metadata(s,o) for s,o in zip(mod.samples,self.options))
        self.reference_base=list(self.base);self.reference_base[self.sid]=self.reference
        self.reference_events,self.frames=schedule_voice_events(timeline,self.reference_base,settings)
        self.cache={}

    def trace(self,option,progress=None,*,prepared=None):
        option=playback_option(option,self.settings)
        # A fitted or resumed cartridge can have different geometry from the
        # requested sample settings. Its actual packet determines every read.
        sm=prepared if prepared is not None else metadata(self.source,option)
        key=(len(sm.pcm),sm.loop_start,sm.divide)
        if key in self.cache:return self.cache[key]
        base=list(self.base);base[self.sid]=sm
        events,frames=schedule_voice_events(self.timeline,base,self.settings,progress)
        schedules=[dict(self.reference_events),dict(events)]
        boundaries=sorted(set(schedules[0])|set(schedules[1])|{frames})
        states=[[(0,0,0)]*4 for _ in range(2)];phases=[[0]*4 for _ in range(2)]
        ages=[0]*4;chunks=Counter();spf=samples_per_frame(self.settings)
        attack=round(.04*sample_rate(self.settings))
        bases=[self.reference_base,base]
        for j,frame in enumerate(boundaries[:-1]):
            if j%256==0:report(progress,None,f'Tracing instrument {self.sid}: {j:,}/{len(boundaries):,} event boundaries')
            for side in range(2):
                for ch,(sid,gain,trig,step,offset) in schedules[side].get(frame,{}).items():
                    states[side][ch]=(sid,gain,step)
                    if trig:
                        phases[side][ch]=offset
                        if side==0:ages[ch]=0
            count=(boundaries[j+1]-frame)*spf
            for ch in range(4):
                a,b=states[0][ch],states[1][ch]
                if a[0]==self.sid and (a[1] or b[1]):
                    left=count;age=ages[ch]
                    while left:
                        # Split attack and contiguous FFT windows, without
                        # subsampling the song or dropping rare note events.
                        n=min(left,2048,attack-age if age<attack else left)
                        chunks[(phases[0][ch],a[2],a[1],phases[1][ch],b[2],b[1],n,age<attack)]+=1
                        for side in range(2):
                            state=states[side][ch]
                            phases[side][ch]=advance(phases[side][ch],state[2],n,bases[side][state[0]])
                        left-=n;age+=n
                else:
                    for side in range(2):
                        state=states[side][ch]
                        phases[side][ch]=advance(phases[side][ch],state[2],count,bases[side][state[0]])
                ages[ch]+=count
        weights=np.zeros(len(sm.pcm),dtype=float)
        for j,(chunk,repeats) in enumerate(chunks.items()):
            if j%256==0:report(progress,None,f'Mapping instrument {self.sid} sample reads')
            _,_,_,phase,step,gain,count,_=chunk
            if gain:
                ids,valid=indices(phase,step,count,sm)
                np.add.at(weights,ids[valid],gain*gain*repeats)
        result=(sm,chunks,weights)
        self.cache[key]=result
        return result

    def prepared(self,option,progress=None):
        option=playback_option(option,self.settings)
        if option.codec=='traceflex':
            from .flex_search import prepare_flexible
            return prepare_flexible(self.mod,self.timeline,self.settings,self.options,self.index,option,progress)
        if option.codec=='trace24':
            from .mixed_trace import prepare_trace
            return prepare_trace(self.mod,self.timeline,self.settings,self.index,option,progress)
        weights=self.trace(option,progress)[2] if option.codec=='vq16' and option.vq_usage else None
        return prepare(self.source,option,self.settings.filter,weights)

    def fidelity(self,option,candidate=None,progress=None):
        candidate=self.prepared(option,progress) if candidate is None else candidate
        sm,chunks,weights=self.trace(option,progress,prepared=candidate)
        ref=self.reference
        energy=new_energy=error=attack_energy=attack_error=spectral_energy=spectral_error=dac_error=signal_power=0.
        count_total=0;lowest=1.;audible=0
        for j,(chunk,repeats) in enumerate(chunks.items()):
            if j%256==0:report(progress,None,f'Comparing instrument {self.sid} actual playback')
            pa,sa,ga,pb,sb,gb,n,is_attack=chunk
            ia,va=indices(pa,sa,n,ref);ib,vb=indices(pb,sb,n,sm)
            a=ref.pcm[ia].astype(float)*ga*va;b=candidate.pcm[ib].astype(float)*gb*vb
            ac=a-a.mean();bc=b-b.mean();ea=float(ac@ac);eb=float(bc@bc)
            delta=a-b;err=float(delta@delta)
            signal_power+=float(a@a)*repeats
            energy+=ea*repeats;new_energy+=eb*repeats;error+=err*repeats
            count_total+=n*repeats;audible+=int(np.count_nonzero(va))*repeats if ga else 0
            if is_attack:attack_energy+=ea*repeats;attack_error+=err*repeats
            if n>=64 and ea/n>=1:
                lowest=min(lowest,math.sqrt(eb/ea))
            window=np.hanning(n) if n>2 else np.ones(n)
            fa=np.abs(np.fft.rfft(ac*window));fb=np.abs(np.fft.rfft(bc*window))
            spectral_energy+=float(fa@fa)*repeats
            spectral_error+=float((fa-fb)@(fa-fb))*repeats
            for bias in (0,256,512,768):
                qa=np.clip(np.floor((a+bias)/1024)+8,0,15)
                qb=np.clip(np.floor((b+bias)/1024)+8,0,15)
                dac_error+=float((qa-qb)@(qa-qb))*repeats/4
        played=math.sqrt(error/max(energy,count_total,1))
        attack_loss=math.sqrt(attack_error/max(attack_energy,1))
        spectrum=math.sqrt(spectral_error/max(spectral_energy,1))
        level=min(lowest,math.sqrt(new_energy/energy)) if energy>=1 else (0. if error else 1.)
        dac=math.sqrt(dac_error/max(count_total,1))
        used=int(np.count_nonzero(weights))
        return dict(score=3*played+attack_loss+2*spectrum+dac+4*max(0,1-level),
            level_ratio=level,level_db=20*math.log10(max(level,1e-6)),
            rms_ratio=math.sqrt(new_energy/energy) if energy>=1 else (0. if error else 1.),
            reference_rms=math.sqrt(energy/max(count_total,1)),candidate_rms=math.sqrt(new_energy/max(count_total,1)),
            signal_error=played,played_error=played,attack_error=attack_loss,spectral_error=spectrum,dac_error=dac,
            used_points=used,stored_points=len(sm.pcm),unread_points=len(sm.pcm)-used,
            audible_output_samples=audible,snr_db=snr_db(signal_power,error),
            analysis='all scheduled instrument reads')


def prepare_for_song(mod,timeline,settings,options,index,option=None,progress=None):
    option=playback_option(option or options[index],settings)
    if option.codec=='traceflex':
        from .flex_search import prepare_flexible
        return prepare_flexible(mod,timeline,settings,options,index,option,progress)
    if option.codec=='trace24':
        from .mixed_trace import prepare_trace
        return prepare_trace(mod,timeline,settings,index,option,progress)
    if option.codec!='vq16' or not option.vq_usage:
        return prepare(mod.samples[index],option,settings.filter)
    opts=list(options);opts[index]=option
    return PlaybackAnalysis(mod,timeline,settings,opts,index).prepared(option,progress)
