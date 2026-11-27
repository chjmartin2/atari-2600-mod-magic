"""Isolated sample audition with the selected cartridge output quantizer."""
import numpy as np
from .module import CLOCK
from .convert import prepare
from .audio import FPS, playback_phase_bits, sample_rate, samples_per_frame
from .dac import volume_dac
from .native_codec import name as codec_name
from .trace_codec import FORMAT, HEADER, TRACE_FORMATS, TRANSFORM_HEADER

PITCHES = {'C-2 (856)':856, 'C-3 (428)':428, 'C-4 (214)':214}


def sample_info(sample, prepared, options, period=428):
    frequency=CLOCK/period*2**(sample.finetune/96)
    kept=min(len(sample.pcm),options.trim) if options.trim else len(sample.pcm)
    if options.preserve_loop and sample.loop_start<sample.loop_end:
        kept=min(kept,sample.loop_end)
    looping=options.preserve_loop and sample.loop_start<sample.loop_end
    optimized=min(kept,options.tail_limit) if options.tail_limit and not looping else kept
    trace=prepared.bits in TRACE_FORMATS
    book_bytes=(HEADER if prepared.bits==FORMAT else TRANSFORM_HEADER) if trace else 0
    codec='Flexible Trace' if prepared.trace_book is not None else ('Trace24' if trace else codec_name(prepared.bits))
    return dict(source_points=len(sample.pcm),stored_points=len(prepared.pcm),
                codec=codec,
                stored_bytes=len(prepared.packed)-book_bytes,source_seconds=len(sample.pcm)/frequency,
                stored_seconds=len(prepared.pcm)*prepared.divide/frequency,
                explicitly_trimmed=max(0,len(sample.pcm)-(min(len(sample.pcm),options.trim) if options.trim else len(sample.pcm))),
                loop_tail_removed=max(0,(min(len(sample.pcm),options.trim) if options.trim else len(sample.pcm))-kept),
                optimized_tail_removed=max(0,kept-optimized),
                loop=prepared.loop_start<len(prepared.pcm),muted=options.mute,
                prepared_silent=not np.any(prepared.pcm),source_silent=not np.any(sample.pcm))


def _positions(length, loop_start, step, rate, loop_seconds, phase_bits=16):
    if loop_start<length:
        count=max(1,round(loop_seconds*rate))
    else:
        count=max(1,((length<<phase_bits)+step-1)//step)
    positions=np.arange(count,dtype=np.int64)*step
    if loop_start<length:
        start=loop_start<<phase_bits; size=(length-loop_start)<<phase_bits
        positions=np.where(positions>=length<<phase_bits,(positions-start)%size+start,positions)
    return np.minimum(positions>>phase_bits,max(0,length-1))


def audition(sample, options, *, atari=False, filtered=True, period=428, master_gain=1.0,
             loop_seconds=3.0, mixer_rate=15734, prepared=None, output_dither=False,
             dual_volume=False, playback_spf=None):
    """One-shots play to their end; looping auditions stop after three seconds.

    mixer_rate is the clock used to encode the pitch word. playback_spf is
    the cartridge's volume updates per NTSC frame. The audition advances the
    prepared sample with the player's phase precision and quantizes the lone
    voice at its tracker gain.
    """
    if period<=0 or not .1<=master_gain<=4: raise ValueError('Invalid audition pitch or master gain.')
    frequency=CLOCK/period*2**(sample.finetune/96)
    if prepared is None:prepared=prepare(sample,options,filtered)
    info=sample_info(sample,prepared,options,period)
    gain=min(64,max(0,round(sample.volume*master_gain/4)))
    if atari:
        master_spf=samples_per_frame(mixer_rate)
        count=master_spf if playback_spf is None else playback_spf
        phase_bits=playback_phase_bits(master_spf,count)
        exact_rate=FPS*count
        rate=round(exact_rate)
        step=max(1,round(frequency/prepared.divide/sample_rate(mixer_rate)*65536))
        ids=_positions(len(prepared.pcm),prepared.loop_start,step,exact_rate,loop_seconds,phase_bits)
        mixed=prepared.pcm[ids].astype(np.int64)*gain
        dac=volume_dac(dual_volume)
        levels,_,_=dac.quantize(mixed,output_dither,dac.initial_carry)
        pcm=levels*dac.preview_step
    else:
        rate=44100
        step=max(1,round(frequency/rate*65536))
        looping=sample.loop_start<sample.loop_end
        source=sample.pcm[:sample.loop_end] if looping else sample.pcm
        ids=_positions(len(source),sample.loop_start if looping else len(source),step,rate,loop_seconds)
        # Honor the MOD loop endpoint; bytes after it are not played.
        # Match the isolated Atari voice's gain before its 4-bit output rounding.
        pcm=source[ids].astype(np.float64)*gain*3500/1024 if len(source) else np.zeros(1)
    return np.clip(pcm,-32768,32767).astype(np.int16),rate,prepared,info
