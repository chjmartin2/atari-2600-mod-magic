"""Conservative sample optimization against the compiled song's actual usage.

Tail limits are source-point cutoffs applied *after* filtering by prepare().
The source MOD is never changed. Fidelity scores are heuristics, not perceptual
guarantees; the GUI keeps A/B audition and undo available.
"""
from dataclasses import dataclass, replace
from contextlib import ExitStack
import math
import numpy as np

from .audio import sample_rate, samples_per_frame
from .module import CLOCK
from .convert import Prepared, SampleSettings, Settings, prepare, compile_events


@dataclass
class OptimizeProposal:
    option: SampleSettings
    before_bytes: int
    after_bytes: int
    before_seconds: float
    after_seconds: float
    before_points: int
    after_points: int
    quality: dict
    reasons: list
    original: SampleSettings

    @property
    def changed(self):
        return self.option != self.original


def quality_metrics(reference, candidate):
    """Compare prepared waveforms on a common source-time grid.

    Include waveform error, attack error, spectral magnitude error and level.
    Comparing only RMS would accept a completely different equal-energy tone.
    Known-unheard removed tails are excluded from the comparison interval.
    """
    extent=min(len(reference.pcm)*reference.divide,
               len(candidate.pcm)*candidate.divide)
    stride=max(1,math.ceil(extent/32768))
    positions=np.arange(0,max(1,extent),stride,dtype=np.int64)
    a=reference.pcm[np.minimum(positions//reference.divide,len(reference.pcm)-1)].astype(float)
    b=candidate.pcm[np.minimum(positions//candidate.divide,len(candidate.pcm)-1)].astype(float)
    rms=float(np.sqrt(np.mean(a*a))); new_rms=float(np.sqrt(np.mean(b*b)))
    error=float(np.sqrt(np.mean((a-b)**2)))/max(rms,1.)
    attack=max(1,min(len(a),math.ceil((CLOCK/428)*.04/stride)))
    attack_rms=float(np.sqrt(np.mean(a[:attack]**2)))
    attack_error=float(np.sqrt(np.mean((a[:attack]-b[:attack])**2)))/max(attack_rms,rms*.25,1.)
    window=np.hanning(len(a)) if len(a)>2 else np.ones(len(a))
    fa=np.abs(np.fft.rfft(a*window)); fb=np.abs(np.fft.rfft(b*window))
    spectral=float(np.linalg.norm(fa-fb)/max(np.linalg.norm(fa),1.))
    return dict(signal_error=error,attack_error=attack_error,
                spectral_error=spectral,rms_ratio=new_rms/max(rms,1.),
                reference_rms=rms,candidate_rms=new_rms)


def _acceptable(metrics):
    if metrics['reference_rms']==0:
        return metrics['candidate_rms']==0 and metrics['signal_error']==0
    return (.8<=metrics.get('level_ratio',metrics['rms_ratio']) and metrics['rms_ratio']<=1.25 and
            metrics['signal_error']<=.28 and
            metrics['attack_error']<=.32 and
            metrics['spectral_error']<=.22)


def _metadata(sample,divide,preserve_loop=True):
    """Lengths needed by compile_events, without filtering/quantizing audio."""
    looping=preserve_loop and sample.loop_start<sample.loop_end
    length=sample.loop_end if looping else len(sample.pcm)
    length=max(1,math.ceil(length/divide))
    loop=min(length-1,round(sample.loop_start/divide)) if looping else length
    return Prepared(np.zeros(length,dtype=np.int16),b'',loop,4,divide)


def _last_audible_point(events,frames,prepared,target,frame_samples):
    """Highest sampled index + 1, including all pitch/volume/retrigger changes."""
    phase=[0]*4; states=[(0,0,0)]*4; needed=0
    for index,(frame,changes) in enumerate(events):
        for channel,(sid,gain,trigger,step,offset) in changes.items():
            states[channel]=(sid,gain,step)
            if trigger: phase[channel]=offset
        following=events[index+1][0] if index+1<len(events) else frames
        count=max(0,(following-frame)*frame_samples)
        if not count: continue
        for channel,(sid,gain,step) in enumerate(states):
            sample=prepared[sid]; end=len(sample.pcm)<<16
            start=phase[channel]
            if sample.loop_start<len(sample.pcm):
                if sid==target and gain: needed=len(sample.pcm)
                last=start+(count-1)*step
                if last>=end:
                    loop=sample.loop_start<<16
                    last=(last-loop)%(end-loop)+loop
                phase[channel]=last+step
            else:
                if sid==target and gain and start<end:
                    steps=min(count-1,(end-1-start)//step) if step else 0
                    needed=max(needed,((start+steps*step)>>16)+1)
                # Zero volume continues advancing, just like the actual player.
                phase[channel]=min(end,start+count*step)
    return needed


def find_tail_limit(mod,timeline,sample_index,options):
    """Full-song cutoff safe across both mixer rates and all integer divisors.

    Positive tracker volume is counted using maximum master gain. Existing
    manual trim/mute/tail choices are ignored, preventing cumulative shortening.
    Preserved loops are retained in full. Excerpts require their own analysis and
    must not reuse a full-song cutoff because they restart instrument phases.
    """
    source=mod.samples[sample_index]; option=options[sample_index]
    if option.preserve_loop and source.loop_start<source.loop_end:
        return len(source.pcm)
    if not len(source.pcm): return 0
    base=[Prepared(np.zeros(1,dtype=np.int16),b'',1,4,1)]
    for sample,opt in zip(mod.samples,options):
        # Use a representable baseline for long samples; other voices do not
        # alter this instrument's phase, but their event boundaries still count.
        divide=max(1,math.ceil(len(sample.pcm)/65535))
        base.append(_metadata(sample,divide,opt.preserve_loop))
    needed=1
    # Reuse length-only metadata across rates; PCM preparation is unnecessary.
    # A cross-call cache would risk stale results after a timeline or loop edit.
    candidates={divide:_metadata(source,divide,False) for divide in range(1,17)}
    for mixer_rate in (7867,15734):
        settings=Settings(gain=4,start=0,end=0,auto_fit=False,mixer_rate=mixer_rate)
        frame_samples=samples_per_frame(settings)
        for divide,candidate in candidates.items():
            if len(candidate.pcm)>65535: continue
            prepared=list(base); prepared[sample_index+1]=candidate
            try:
                _,events,frames=compile_events(timeline,prepared,settings)
            except ValueError as exc:
                if 'loop is too short' in str(exc):
                    # A failed analysis must not turn into a destructive guess.
                    return len(source.pcm)
                raise
            points=_last_audible_point(events,frames,prepared,sample_index+1,frame_samples)
            needed=max(needed,points*divide)
            if needed>=len(source.pcm): return len(source.pcm)
    return min(len(source.pcm),needed)


def optimize_sample(mod,timeline,settings,options,sample_index,*,playback_spf=None,reference_cues=(),
                    progress=None,on_candidate=None):
    """Return an independently editable proposal; caller settings stay intact."""
    if not 0<=sample_index<len(mod.samples): raise ValueError('Select a sample to optimize.')
    with ExitStack() as resources:
        passages=None
        if settings.reference_mode=='openmpt48':
            from .convert import plan_rom
            from .openmpt_fit import SamplePassages
            from .openmpt_output import OpenMPTComparison
            base=plan_rom(mod,timeline,replace(settings,auto_fit=False),options,True,progress)
            comparison=resources.enter_context(OpenMPTComparison(mod,timeline,settings,progress,
                reference_cues=reference_cues,samples_per_frame=playback_spf,physical_encore=settings.cartridge_target=='tracker'))
            passages=SamplePassages(comparison,timeline,settings,base,'zimtohrli-presence')
            resources.callback(passages.close)
        return _optimize_sample(mod,timeline,settings,options,sample_index,passages,progress,on_candidate)


def _optimize_sample(mod,timeline,settings,options,sample_index,passages,progress,on_candidate):
    source=mod.samples[sample_index]; original=replace(options[sample_index])
    from .playback_analysis import prepare_for_song
    def prepared(option):return prepare_for_song(mod,timeline,settings,options,sample_index,option)
    current=prepared(original)
    baseline=replace(original); reasons=[]
    if original.locked:
        reasons.append('Instrument is locked.')
    elif original.mute or not len(source.pcm):
        reasons.append('Muted or empty sample; no automatic changes.')
    elif settings.start or settings.end:
        reasons.append('Excerpt selected: full-song tail trimming is skipped.')
    elif original.preserve_loop and source.loop_start<source.loop_end:
        reasons.append('Existing sustain loop retained in full.')
    else:
        cutoff=find_tail_limit(mod,timeline,sample_index,options)
        old_limit=original.tail_limit or len(source.pcm)
        if cutoff<old_limit:
            baseline.tail_limit=cutoff
            reasons.append(f'Unheard tail: keep the first {cutoff:,} source points; filtering happens before this cut.')
    # Always compare to the same minimally downsampled source. Comparing to the
    # previously optimized version would permit cumulative damage on each click.
    from .playback_analysis import PlaybackAnalysis
    draft=list(options);draft[sample_index]=baseline
    analysis=PlaybackAnalysis(mod,timeline,settings,draft,sample_index)
    prepared=analysis.prepared
    from .pareto_space import update_frontier
    from .progress import report
    scope=f'fit:{sample_index+1}'
    frontier={}
    sequence=0
    def measure(option,pcm):
        nonlocal sequence
        sequence+=1
        metrics=analysis.fidelity(option,pcm,progress)
        key=f'sample-{sample_index+1}-{sequence}'
        fields={}
        if passages is not None:
            metrics.update(passages.measure(sample_index+1,pcm))
            values=metrics.get('openmpt_values')
            if values is not None:
                fields=dict(metric_set='openmpt48',missing_axes=metrics['missing_axes'],cue_48k=metrics['openmpt_cue_48k'])
        else:
            values=[abs(metrics['level_db']),metrics['attack_error'],metrics['played_error'],
                    metrics['spectral_error'],metrics['dac_error']]
        if on_candidate and values is not None:
            update_frontier(frontier,key,(*values,len(pcm.packed)))
            on_candidate(dict(scope=scope,id=key,stage=f'Instrument {sample_index+1} · /{option.divide}',
                              values=values,bytes=len(pcm.packed),frontier=list(frontier),**fields))
        return key,metrics
    best=prepared(baseline);best_option=baseline
    best_key,best_quality=measure(baseline,best)
    start_values=best_quality.get('openmpt_values')
    if passages is not None and baseline!=original:
        original_key,original_quality=measure(original,current)
        original_values=original_quality.get('openmpt_values')
        if original_values is not None:
            if start_values[4]>original_values[4] or any(start_values[j]>original_values[j]+.25 for j in (2,3)):
                baseline=best_option=original
                best,best_quality,best_key=current,original_quality,original_key
                reasons=['Retained the original tail after checking the OpenMPT cue.']
            start_values=original_values
    def promote():
        if on_candidate and (passages is None or start_values is not None):
            on_candidate(dict(scope=scope,incumbent=best_key))
    promote()
    max_frequency=max((v.frequency for _,voices in timeline.ticks for v in voices
                       if v.sample==sample_index+1),default=0.)
    if original.codec=='native':
        reasons.append('Native compression retains divisor /1; only proven-unheard tails may be removed automatically.')
    if not original.locked and not original.mute and len(source.pcm) and original.codec!='native':
        for divide in range(original.divide+1,17):
            report(progress,None,f'Checking instrument {sample_index+1} at divisor /{divide}')
            candidate_option=replace(baseline,divide=divide)
            from .playback_analysis import metadata
            candidate=metadata(source,candidate_option)
            if candidate.loop_start<len(candidate.pcm):
                step=round(max_frequency/divide/sample_rate(settings)*65536)
                if step>=(len(candidate.pcm)-candidate.loop_start)*65536:
                    continue
            candidate=prepared(candidate_option)
            key,metrics=measure(candidate_option,candidate)
            if start_values is not None:
                values=metrics['openmpt_values']
                if values[4]>start_values[4] or any(values[j]>start_values[j]+.25 for j in (2,3)):
                    continue
            if _acceptable(metrics) and len(candidate.packed)<len(best.packed):
                best=candidate; best_option=candidate_option; best_quality=metrics; best_key=key
                promote()
    if best_option.divide!=original.divide:
        reasons.append(f'Divisor /{original.divide} to /{best_option.divide}; conservative waveform, attack, spectrum and level checks passed.'+
                       ' Every scheduled instrument occurrence was compared.')
    if best_option==original:
        reasons.append('No further reduction met the conservative quality limits.')
    else:
        reasons.append('Audition the result: quality measurements are heuristics, not a guarantee of inaudibility.')
    if start_values is not None:
        reasons.append('The selected divisor preserves OpenMPT cue Z and stays within the 0.25 dB tone and attack guards.')
    frequency=CLOCK/428*2**(source.finetune/96)
    return OptimizeProposal(best_option,len(current.packed),len(best.packed),
        len(current.pcm)*current.divide/frequency,len(best.pcm)*best.divide/frequency,
        len(current.pcm),len(best.pcm),best_quality,reasons,original)
