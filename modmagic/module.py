"""Strict 31-instrument, four-channel MOD reader and offline tick sequencer.

The original-file audition uses libopenmpt. This compiler explicitly rejects
effects it cannot translate; it does not silently claim universal MOD fidelity.
"""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import math, struct
import numpy as np

CLOCK=3546894.6  # PAL Amiga sample clock; Atari video remains NTSC.
VIBRATO_SINE = tuple(int(255 * math.sin(i * math.pi / 32)) for i in range(32))
# M.K. does not identify whether F20..FFF mean BPM (CIA) or ticks per
# row (VBlank). Only select the legacy PAL clock automatically for verified
# source bytes, regardless of the MOD's filename or title.
_VBLANK_MODULES = {
    '2efd230b001e78d447dcc4402410e5455dcf257b06cf4f17868609ff86909730',  # Walkman: Klisje Paa Klisje
}

@dataclass
class Sample:
    name: str
    pcm: np.ndarray
    volume: int
    finetune: int
    loop_start: int
    loop_end: int

@dataclass
class Module:
    path: Path
    title: str
    samples: list
    orders: list
    patterns: list
    warnings: list=field(default_factory=list)
    vblank_timing: bool=False

def read_mod(path):
    path=Path(path); data=path.read_bytes()
    if len(data)<1084 or data[1080:1084] not in (b'M.K.',b'M!K!',b'4CHN',b'FLT4'):
        raise ValueError('Open a classic 31-instrument, four-channel MOD (M.K., M!K!, 4CHN or FLT4). Other tracker formats are not supported.')
    n=data[950]
    if not 1<=n<=128: raise ValueError('Invalid MOD order count.')
    orders=list(data[952:952+n]); count=max(orders)+1
    end=1084+count*1024
    if end>len(data): raise ValueError('Truncated pattern data.')
    patterns=[]
    for p in range(count):
        rows=[]
        for row in range(64):
            cells=[]
            for ch in range(4):
                a,b,c,d=data[1084+p*1024+row*16+ch*4:1088+p*1024+row*16+ch*4]
                instrument=(a&0xf0)|(c>>4)
                if instrument>31: raise ValueError('Invalid sample number in pattern.')
                cells.append((instrument,((a&15)<<8)|b,c&15,d))
            rows.append(cells)
        patterns.append(rows)
    samples=[]; warnings=[]
    for i in range(31):
        h=data[20+i*30:50+i*30]; length=struct.unpack_from('>H',h,22)[0]*2
        ft=h[24]&15; ft=ft-16 if ft>=8 else ft
        start=struct.unpack_from('>H',h,26)[0]*2; size=struct.unpack_from('>H',h,28)[0]*2
        if end+length>len(data): raise ValueError(f'Truncated sample {i+1}.')
        pcm=np.frombuffer(data[end:end+length],dtype=np.int8).copy(); end+=length
        if size<=2 or start>=length: start=length; stop=length
        else:
            stop=min(length,start+size)
            if start+size>length: warnings.append(f'Sample {i+1}: loop end clamped to sample length.')
        samples.append(Sample(h[:22].split(b'\0')[0].decode('latin1'),pcm,min(64,h[25]),ft,start,stop))
    vblank_timing = hashlib.sha256(data).hexdigest() in _VBLANK_MODULES
    return Module(path,data[:20].split(b'\0')[0].decode('latin1') or path.stem,samples,orders,patterns,warnings,vblank_timing)

@dataclass(frozen=True)
class Voice:
    sample: int=0
    frequency: float=0
    volume: int=0
    trigger: int=0
    offset: int=0

@dataclass
class Timeline:
    ticks: list
    rows: list
    duration: float
    warnings: list
    unsupported: list
    filter_events: list=field(default_factory=list)
    stopped: bool=False


def _vibrato_offset(phase, depth, waveform):
    """ProTracker period delta for a phase in 0..63."""
    index = phase & 31
    shape = waveform & 3
    if shape == 0:
        magnitude = VIBRATO_SINE[index]
    elif shape == 1:
        ramp = index * 8
        magnitude = 255 - ramp if phase >= 32 else ramp
    else:
        # The original replay uses square for both waveform values 2 and 3.
        magnitude = 255
    delta = magnitude * depth >> 7
    return -delta if phase >= 32 else delta


def sequence(mod, max_seconds=None):
    """Resolve row/tick effects offline; events retain retrigger identities."""
    if max_seconds is None:
        # Verified VBlank songs traverse to their natural end or first loop.
        # Keep the existing safety limit for unidentified inputs.
        max_seconds = math.inf if mod.vblank_timing else 600
    channels=[dict(inst=0,sample=0,period=0,target=0,vol=0,serial=0,offset=0,
                   porta=0,vib_speed=0,vib_depth=0,vib_phase=0,vib_wave=0,trem_speed=0,
                   trem_depth=0,trem_phase=0,loop_row=0,loop_count=0,offset_mem=0,ft=0)
              for _ in range(4)]
    order=row=0; speed=6; bpm=125; now=0.; ticks=[]; rows=[]; seen=set()
    warnings=list(mod.warnings); unsupported=set(); filter_events=[]; stopped=False
    while order<len(mod.orders) and now<max_seconds:
        key=(order,row,speed,bpm,tuple((c['loop_count'],c['loop_row']) for c in channels))
        if key in seen:
            warnings.append(f'Song traversal stops at repeated order {order}, row {row}; exported song loops from its beginning.')
            break
        seen.add(key); cells=mod.patterns[mod.orders[order]][row]
        rows.append((now,order,mod.orders[order],row))
        # ProTracker stop policy: no notes or further ticks from the F00 row.
        # Other players (including OpenMPT) may ignore F00; make ours explicit.
        if any(fx==0xf and p==0 for _,_,fx,p in cells):
            stopped=True
            warnings.append(f'F00 stops playback at {now:.6f} seconds (ProTracker stop policy).')
            if not ticks: ticks.append((0., (Voice(),)*4))
            break
        jump=brk=loop=None; delay=0
        for ch,(ins,period,fx,p) in zip(channels,cells):
            if ins:
                ch['inst']=ins; sm=mod.samples[ins-1]; ch['vol']=sm.volume; ch['ft']=sm.finetune
            if fx==0xe and p>>4==5: ch['ft']=(p&15)-16 if p&8 else p&15
            if fx==9 and p: ch['offset_mem']=p*256
            if period and not (fx==0xe and p>>4==0xd):
                if fx in (3,5): ch['target']=period
                else:
                    ch.update(period=period,sample=ch['inst'],serial=ch['serial']+1,
                              offset=ch['offset_mem'] if fx==9 else 0,trem_phase=0)
                    if not ch['vib_wave'] & 4:
                        ch['vib_phase'] = 0
            if fx==3 and p: ch['porta']=p
            if fx in (4,7):
                prefix='vib' if fx==4 else 'trem'
                if p>>4: ch[prefix+'_speed']=p>>4
                if p&15: ch[prefix+'_depth']=p&15
            if fx==0xb: jump=p
            elif fx==0xd: brk=min(63,10*(p>>4)+(p&15))
            elif fx==0xc: ch['vol']=min(64,p)
            elif fx==0xf:
                if mod.vblank_timing or p<32: speed=p
                else: bpm=p
            elif fx==8: warnings.append('Stereo panning is folded to mono on TIA.')
            elif fx==0xe:
                sub,x=p>>4,p&15
                if sub==0: filter_events.append((now, not bool(x&1)))
                elif sub==1: ch['period']=max(113,ch['period']-x)
                elif sub==2: ch['period']=min(856,ch['period']+x)
                elif sub==4: ch['vib_wave']=x
                elif sub==0xa: ch['vol']=min(64,ch['vol']+x)
                elif sub==0xb: ch['vol']=max(0,ch['vol']-x)
                elif sub==6:
                    if x==0: ch['loop_row']=row
                    else:
                        if ch['loop_count']==0: ch['loop_count']=x; loop=ch['loop_row']
                        else:
                            ch['loop_count']-=1
                            if ch['loop_count']: loop=ch['loop_row']
                elif sub==0xe: delay=max(delay,x)
                elif sub not in (5,9,0xc,0xd): unsupported.add(f'E{sub:X}x')
        for tick in range(speed*(delay+1)):
            out=[]
            for ch,(ins,period,fx,p) in zip(channels,cells):
                t=tick%speed
                if tick and t:
                    if fx==1: ch['period']=max(113,ch['period']-p)
                    elif fx==2: ch['period']=min(856,ch['period']+p)
                    if fx in (3,5) and ch['target']:
                        delta=ch['target']-ch['period']; ch['period']+=max(-ch['porta'],min(ch['porta'],delta))
                    if fx in (0xa,5,6): ch['vol']=max(0,min(64,ch['vol']+((p>>4) if p>>4 else -(p&15))))
                    if fx==7: ch['trem_phase']=(ch['trem_phase']+ch['trem_speed'])%64
                if fx==0xe:
                    sub,x=p>>4,p&15
                    if sub==9 and x and tick and t%x==0: ch['serial']+=1; ch['offset']=0
                    elif sub==0xc and t==x: ch['vol']=0
                    elif sub==0xd and t==x and period:
                        ch.update(period=period,sample=ch['inst'],serial=ch['serial']+1,offset=0)
                per=ch['period']; vol=ch['vol']
                if fx in (4,6) and tick:
                    if per:
                        per += _vibrato_offset(ch['vib_phase'], ch['vib_depth'], ch['vib_wave'])
                    ch['vib_phase'] = (ch['vib_phase'] + ch['vib_speed']) % 64
                if fx==7: vol=max(0,min(64,vol+round(math.sin(ch['trem_phase']*math.tau/64)*ch['trem_depth']*4)))
                freq=CLOCK/max(1,per)*2**(ch['ft']/96) if per else 0
                if fx==0 and p: freq*=2**(([0,p>>4,p&15][t%3])/12)
                out.append(Voice(ch['sample'],freq,vol,ch['serial'],ch['offset']))
            ticks.append((now,tuple(out))); now+=2.5/bpm
        if jump is not None or brk is not None: order=jump if jump is not None else order+1; row=brk or 0
        elif loop is not None: row=loop
        else:
            row+=1
            if row==64: row=0; order+=1
    if now>=max_seconds: warnings.append(f'Traversal capped at {max_seconds:g} seconds.')
    warnings.append('Export schedules effects at NTSC frame boundaries (up to 8.4 ms rounding); finetune and modulation use arithmetic approximations.')
    return Timeline(ticks,rows,now,sorted(set(warnings)),sorted(unsupported),filter_events,stopped)
