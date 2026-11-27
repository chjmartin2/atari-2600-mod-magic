"""Compare a cartridge at its selected NTSC playback rate to the OpenMPT master."""
from contextlib import ExitStack
from dataclasses import replace

import numpy as np

from .audio import FPS, playback_phase_bits
from .dac import volume_dac
from .led_filter import coefficients_at_hz
from .openmpt_trace import OpenMPTTrace, RecordingReference
from .target_recording import (Analysis48Scorer, _BOOT_FRAMES, _BOOT_TAPS, _HOST_RATIO,
                               _host_filter, _recording_library, pad_to_frames, record_tia48)
from .z_render import make_renderer


def at_playback_rate(bank, samples_per_frame=None, *, physical_encore=False):
    """Render a scanline-rate master's pitch words with the selected physical player."""
    master_spf = bank.report['samples_per_frame']
    count = master_spf if samples_per_frame is None else samples_per_frame
    if count == master_spf and not physical_encore:
        return bank
    if master_spf != 262:
        raise ValueError('Rate conversion requires the 1× tracker pitch words.')
    bits = playback_phase_bits(master_spf, count)
    info = dict(bank.report, samples_per_frame=count, output_rate=count*FPS, phase_bits=bits,
                led_filter_coefficients=coefficients_at_hz(count*FPS))
    if physical_encore:
        info.update(settings=dict(info['settings'], output_dither=False, dual_volume=True), led_filter=False)
    if not info['settings'].get('normalize_mod'):
        info.pop('normalization', None)
    view = replace(bank, report=info)
    if info['settings'].get('normalize_mod'):
        from .normalization import parameters
        info['normalization'] = parameters(view)
    return view


def record_cartridge(bank, renderer=None, *, samples_per_frame=None, physical_encore=False):
    bank = at_playback_rate(bank, samples_per_frame, physical_encore=physical_encore)
    return record_physical_bank(bank,renderer,physical_encore=physical_encore)


def record_physical_bank(bank, renderer=None, *, physical_encore=False):
    """Record an already clocked bank, including passages with rebased voice phases."""
    count = bank.report['samples_per_frame']
    renderer = renderer or make_renderer()
    settings = bank.report['settings']
    dual = settings.get('dual_volume',False)
    pcm = (renderer.pcm8(bank) if hasattr(renderer,'pcm8') else
           volume_dac(dual).pcm8(renderer(bank), validate=True))
    if not physical_encore and count==262 and dual and settings.get('display_mode')=='scope96':
        return record_tia48(pcm)
    return record_pcm8(pcm,count,dual)


def record_pcm8(pcm,count,dual):
    if count not in (131,262,524):
        raise ValueError(f'Unsupported playback cadence of {count} samples per frame.')
    # Project the emitted volume onto Stella's native half-line audio clock.
    # This held-register model omits the intra-tap skew of the two writes.
    # Amplitudes and DC history stay on the same fixed scale for every contender.
    dac = volume_dac(dual)
    levels = np.arange(31,dtype=np.float64)
    table = np.floor(32767 * levels / 30 * 60 / (30 + levels)).astype(np.int16)
    repeats = 524//count
    taps = np.empty(_BOOT_TAPS + len(pcm)*repeats + 1,np.int16)
    taps[:_BOOT_TAPS] = table[-dac.minimum]
    views = taps[_BOOT_TAPS:-1].reshape(-1,repeats)
    for start in range(0,len(pcm),262144):
        indices = pcm[start:start+262144]//dac.pcm8_step - dac.minimum
        views[start:start+len(indices)] = table[indices,None]
    taps[-1] = taps[-2]
    step,period = _HOST_RATIO.as_integer_ratio()
    kernel,alpha = _host_filter()
    length = round((len(taps)-_BOOT_TAPS-1)/_HOST_RATIO)
    out = np.empty(length+_BOOT_FRAMES,np.float32)
    if _recording_library().resample_capture(taps.ctypes.data,len(taps),step,period,kernel.ctypes.data,
            period,alpha,float(taps[0])/32767,out.ctypes.data,len(out)):
        raise RuntimeError('The register recording ended early.')
    return out[_BOOT_FRAMES:]


class OpenMPTComparison:
    def __init__(self,mod,timeline,settings,progress=None,*,reference_cues=(),samples_per_frame=None,physical_encore=False):
        from .openmpt_reference import load_reference
        self.source,self.provenance = load_reference(mod,timeline,settings,progress)
        self.reference_cues = reference_cues
        self.count = samples_per_frame
        self.measured_count = samples_per_frame
        self.physical_encore = physical_encore
        self.renderer = make_renderer()
        self.baseline = None
        self.windows = []
        self.resources = ExitStack()
        self.trace = OpenMPTTrace(getattr(progress,'candidate',None))

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.resources.close()

    def measure(self,bank):
        self.measured_count=self.count or bank.report['samples_per_frame']
        audio = record_cartridge(bank,self.renderer,samples_per_frame=self.count,physical_encore=self.physical_encore)
        return self.measure_recording(audio)

    def measure_recording(self,audio,*,stop_on_veto=False):
        from .musical_detail import DetailCue
        from .openmpt_search import _cue_windows
        if self.baseline is None:
            self.frames = len(audio)
            self.reference = pad_to_frames(self.source,max(len(audio),len(self.source)))
            self.recording_reference = RecordingReference(self.reference)
            self.windows = _cue_windows(self.source,pad_to_frames(audio,len(self.reference)),self.reference_cues)
            self.details = [DetailCue(self.reference[a:b],48000,normalized=True) for a,b in self.windows]
            self.scorer = self.resources.enter_context(Analysis48Scorer(self.reference))
        if len(audio)!=self.frames:
            raise ValueError('A candidate changed the duration of the cartridge performance.')
        audio = pad_to_frames(audio,len(self.reference))
        cues = [detail.losses(audio[a:b]) for (a,b),detail in zip(self.windows,self.details)]
        if self.baseline is None:
            self.baseline = cues
        vetoes = []
        for i,(old,new) in enumerate(zip(self.baseline,cues)):
            for role in ('tone','attack'):
                if old[role] is not None and new[role]>old[role]+.25+1e-7:
                    vetoes.append(dict(cue=i,role=role,increase_db=new[role]-old[role]))
        if stop_on_veto and vetoes:
            return dict(z=None,cues=cues,guard_vetoes=vetoes)
        return dict(z=self.scorer.score(audio),cues=cues,guard_vetoes=vetoes,**self.recording_reference.errors(audio))

    def observe(self,key,name,used,score,scope='song'):
        self.trace.add(key,name,used,score,score['cues'],score['z'],score['guard_vetoes'],scope)

    def info(self):
        return dict(reference=self.provenance,rate_hz=48000,guard_windows_48k=self.windows,
                    source_reference_sha256=self.provenance['normalized_pcm_sha256'],
                    output_samples_per_frame=self.measured_count,guard_margin_db=.25,
                    endpoint='Modeled cartridge volume output on the NTSC clock; mono at 48 kHz')
