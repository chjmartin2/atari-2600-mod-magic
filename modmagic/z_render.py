"""Fast exact DAC preview for a series of complete cartridge candidates."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from . import led_filter
from .convert import render_result
from .dac import volume_dac


@lru_cache(maxsize=1)
def _library():
    if sys.platform!='win32':
        return None
    directory=Path(__file__).resolve().parents[1]/'native'
    path=directory/'research_trace_rates.dll'
    if not path.is_file():
        path=directory/'research_trace_render.dll'
    try:
        dll=ct.CDLL(str(path))
        dll.research_map.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,
                                   ct.c_void_p,ct.c_void_p]
        dll.research_map.restype=None
        if hasattr(dll,'research_map_rate'):
            dll.research_map_rate.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,
                                            ct.c_int,ct.c_void_p,ct.c_void_p]
            dll.research_map_rate.restype=None
        dll.research_render.argtypes=[ct.c_void_p]*4+[ct.c_int]*5+[ct.c_void_p]*3+[ct.c_int]
        dll.research_render.restype=ct.c_double
    except (OSError,AttributeError):
        return None
    return dll


@lru_cache(maxsize=1)
def _pcm8_kernel():
    if sys.platform != 'win32':
        return None
    path = Path(__file__).resolve().parents[1] / 'native' / 'dac_pcm8.dll'
    try:
        kernel = ct.CDLL(str(path)).modmagic_dac_pcm8
    except (OSError, AttributeError):
        return None
    kernel.argtypes = [ct.c_void_p]*4 + [ct.c_int]*10 + [ct.c_void_p]
    kernel.restype = ct.c_int
    return kernel


class _NativeRenderer:
    def __init__(self,dll):
        self.dll=dll
        self.map_key=None
        self.points=None
        self.gains=None
        self.filter_key=None

    def pcm8(self,result):
        return self._render(result,False)

    def raw(self,result):
        return self._render(result,True)

    def _render(self,result,raw_mix):
        frames=result.frames
        spf=result.report.get('samples_per_frame',131)
        count=frames*spf
        options=result.report.get('settings',{})
        dac=volume_dac(options.get('dual_volume',False))
        def portable():
            if raw_mix:
                return render_result(result,raw_mix=True)
            return dac.pcm8(render_result(result),validate=True)
        sizes=[len(p.pcm) for p in result.prepared]
        bits=result.report.get('phase_bits',17 if result.report.get('tracker_layout')=='original-harmony-dual-2x-v1' else 16)
        if (bits not in (15,16,17) or bits!=16 and not hasattr(self.dll,'research_map_rate')
                or not 0<count<=0x7fffffff or min(sizes,default=0)<1 or sum(sizes)>0x7fffffff
                or any(not 0<=p.loop_start<=n for p,n in zip(result.prepared,sizes))):
            return portable()
        records=np.asarray([(f,c,*voice) for f,changes in sorted(dict(result.events).items())
                            for c,voice in changes.items()],np.int64).reshape(-1,7)
        if records.size:
            frame,channel,sid,gain,trigger,step,offset=records.T
            if (frame.min()<0 or frame.max()>=frames or channel.min()<0 or channel.max()>3
                    or sid.min()<0 or sid.max()>=len(sizes) or gain.min()<0 or gain.max()>64
                    or step.min()<0 or step.max()>0xffffffff or offset.min()<0 or offset.max()>0xffffffff):
                return portable()
        offsets=np.cumsum([0]+sizes[:-1])
        meta=np.asarray([(offset,n,p.loop_start) for offset,n,p in zip(offsets,sizes,result.prepared)],np.int32)
        key=(frames,spf,bits,records.tobytes(),meta.tobytes())
        if self.map_key!=key:
            if self.points is None or self.points.shape!=(count,4):
                try:
                    self.points=np.empty((count,4),np.int32)
                    self.gains=np.empty((count,4),np.int16)
                except MemoryError:
                    self.points=self.gains=self.map_key=None
                    return portable()
            args=(records.ctypes.data,len(records),meta.ctypes.data,frames,spf)
            if bits==16:
                self.dll.research_map(*args,self.points.ctypes.data,self.gains.ctypes.data)
            else:
                self.dll.research_map_rate(*args,bits,self.points.ctypes.data,self.gains.ctypes.data)
            self.map_key=key
        enabled=result.report.get('led_filter',False)
        switches=tuple(sorted(dict(result.report.get('filter_events',())).items())) if enabled else ()
        filter_key=(frames,spf,switches)
        if self.filter_key!=filter_key:
            self.filter=np.zeros(count,np.uint8)
            self.filter_end=0
            ranges=(*switches,(frames,False))
            for (start,on),(end,_) in zip(ranges,ranges[1:]):
                if on and end>0 and start<frames:
                    stop=min(frames,end)*spf
                    self.filter[max(0,start)*spf:stop]=1
                    self.filter_end=stop
            self.filter_key=filter_key
        coefficients=led_filter.playback_coefficients(result.report)
        dither=options.get('output_dither',False)
        samples=np.concatenate([p.pcm for p in result.prepared]).astype(np.int16,copy=False)
        pointers=(self.points.ctypes.data,self.gains.ctypes.data,samples.ctypes.data,self.filter.ctypes.data)
        kernel=_pcm8_kernel()
        if kernel is None or raw_mix or result.report.get('normalization'):
            raw=np.empty(count,np.int32)
            self.dll.research_render(*pointers,count,self.filter_end,*coefficients,
                                     None,None,raw.ctypes.data,int(dither))
            if raw_mix:
                return raw
            from .normalization import apply
            raw=apply(raw,result.report.get("normalization"))
            levels=np.empty(count,np.int16)
            clipped=dac.render_levels(raw,dither,levels)
            output=(levels*dac.pcm8_step).astype(np.int8)
        else:
            output=np.empty(count,np.int8)
            clipped=kernel(*pointers,count,self.filter_end,*coefficients,dac.shift,
                           dac.minimum,dac.maximum,dac.pcm8_step,int(dither),output.ctypes.data)
        result.report['clipped_output_percent']=100*clipped/count
        return output

    def __call__(self,result):
        dac=volume_dac(result.report.get('settings',{}).get('dual_volume',False))
        return (self.pcm8(result)//dac.pcm8_step).astype(np.int16)*dac.preview_step


def make_renderer():
    """Use the project's optional native integer mixer, or its portable preview."""
    dll=_library()
    if dll is None:
        return render_result
    return _NativeRenderer(dll)
