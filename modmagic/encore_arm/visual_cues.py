"""Four 4-bit levels per cue, calculated from the fitted instruments at encode time."""
import numpy as np

from ..z_refine_cues import _voice_runs
from .classic import ANALYZERS

PERIOD = 4
WINDOW = 256


def levels(voices,effect):
    """Voices end in (four tracker channels, 256 samples), at the authored clock."""
    if effect==ANALYZERS[0]:
        amplitude=np.max(np.abs(voices),axis=-1)
    else:
        mix=voices.sum(axis=-2)
        mix=mix-mix.mean(axis=-1,keepdims=True)
        bins=np.abs(np.fft.rfft(mix*np.hanning(WINDOW),axis=-1))/64
        amplitude=np.stack([bins[...,a:b].max(axis=-1) for a,b in ((1,4),(4,16),(16,56),(56,129))],axis=-1)
    return np.clip(np.rint(np.sqrt(amplitude)*15),0,15).astype(np.uint16)


def compile_cues(master,effects):
    # The native tracker phase advances by one authored step every two DAC
    # samples at 2x. Use an evenly spaced slice of that clock for analysis.
    frames=master.frames
    starts=np.arange(0,frames,PERIOD,dtype=np.int64)*262
    times=(starts[:,None]+np.arange(WINDOW)).ravel()
    tracks=_voice_runs(master.events,master.prepared,262,frames*262)
    voices=np.zeros((len(starts),4,WINDOW),np.float32)
    for ch,runs in enumerate(tracks):
        bounds=np.searchsorted(times,[r.start for r in runs]+[frames*262])
        signal=np.zeros(len(times),np.float32)
        for run,a,b in zip(runs,bounds[:-1],bounds[1:],strict=True):
            if a==b or not run.sid or not run.gain:
                continue
            packet=master.prepared[run.sid]
            points=(run.phase+(times[a:b]-run.start)*run.step)>>16
            n=len(packet.pcm)
            if packet.loop_start<n:
                points=np.where(points<n,points,packet.loop_start+(points-n)%(n-packet.loop_start))
            signal[a:b]=np.where(points<n,packet.pcm[np.minimum(points,n-1)],0)*(run.gain/8192.)
        voices[:,ch]=signal.reshape(-1,WINDOW)
    return {effect:np.bitwise_or.reduce(levels(voices,effect)<<np.array([0,4,8,12],np.uint16),axis=1)
            for effect in effects}
