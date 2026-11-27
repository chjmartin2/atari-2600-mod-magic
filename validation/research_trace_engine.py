"""Reproducible, full-song rate/distortion research; no converter defaults changed.

All acceptance uses the identical DC-removed, full-band song SNR with the
exported integer filter and dither. Waveform fits only *propose* candidates.
"""
import argparse
import ctypes as ct
from dataclasses import dataclass, replace, asdict
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np

from modmagic import led_filter, trace_codec as tc
from modmagic.audio import samples_per_frame
from modmagic.convert import (Prepared, Result, Settings, SampleSettings, plan_rom,
    prepare, schedule_voice_events, compile_events, _build_rom, render_result, save_result, write_wav)
from modmagic.module import read_mod, sequence
from modmagic.shared_vq import layout, BudgetError
from modmagic.song_snr import SongReference, ac_energy, band_energy, snr_db
from modmagic.dac import volume_dac
from modmagic.flex_trace import Geometry, WideGeometry, Book, bytes_for_codes, decode_blocks, route_addresses
from modmagic.flex_search import assign, blocks_for, refit_skips

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_PROJECT=ROOT/'exports/Rhythm-SNR-Objectives/Rhythm_is_a_dancer-SNR-Full.modmagic.json'
DEFAULT_OUTPUT=ROOT/'exports/Rhythm-Combined-Research'


@dataclass(frozen=True)
class ResearchGeometry(Geometry):
    table: tuple=()
    @property
    def gains(self):
        return self.table or super().gains


@dataclass(frozen=True)
class ResearchWideGeometry(WideGeometry):
    table: tuple=()
    aligned: bool=False
    @property
    def gains(self):return self.table or super().gains
    @property
    def start_bits(self):return 14 if self.aligned else 15


def unpack(book):
    pool=np.frombuffer(book,np.int8,count=2048).copy()
    skips=np.frombuffer(book,'<u2',count=24,offset=2048).reshape(3,8).copy()
    gains=np.frombuffer(book,np.int8,count=64,offset=2096).reshape(16,4).copy()
    return pool,skips,gains


def codes_of(p):
    a=np.frombuffer(p.packed,np.uint8,offset=tc.TRANSFORM_HEADER).reshape(-1,3)
    return (a.astype(np.uint32)@np.array([1,256,65536],np.uint32))


def fixed_sample(source,book,codes):
    pool,skips,gains=unpack(book)
    pcm=tc.decode_blocks(pool,skips,codes,gains).ravel()[:len(source.pcm)].astype(np.int16)
    return replace(source,pcm=pcm,packed=book+tc.pack_codes(codes),bits=tc.TRANSFORM_FORMAT,trace_book=None)


@dataclass
class Choice:
    sid: int
    label: str
    sample: Prepared
    delta_bytes: int=0
    delta_error: float=0.
    score: float=0.


class Research:
    def __init__(self,project=DEFAULT_PROJECT,output=DEFAULT_OUTPUT):
        self.output=Path(output); self.output.mkdir(parents=True,exist_ok=True)
        self.started=time.perf_counter(); self.trials=[]; self.stages={}; self.evaluations=0
        self.project=json.loads(Path(project).read_text(encoding='utf8'))
        self.settings=Settings(**self.project['settings'])
        if not self.settings.output_dither: raise ValueError('This comparison requires dither on.')
        self.mod=read_mod(self.project['source']); self.timeline=sequence(self.mod)
        self.options=[SampleSettings(**x) for x in self.project['samples']]
        self.plan=plan_rom(self.mod,self.timeline,self.settings,self.options,sections=False)
        self.progress = None
        self.protected = set()
        self.initialize()
        if (self.output/'research.json').exists():
            old=json.loads((self.output/'research.json').read_text(encoding='utf8'))
            self.stages=old.get('stages',{});self.trials=old.get('history',[])
            self.evaluations+=old.get('evaluations',0)
            if self.trials:self.started-=self.trials[-1]['elapsed_seconds']
        self.log('baseline',score=self.best_score,used_bytes=self.budget(self.best))
        # Independent renderer and scheduler validation over the entire song.
        result=self.build(self.baseline)
        pcm=render_result(result)
        fast=self.render(self.baseline)
        np.testing.assert_array_equal(fast,pcm)
        assert abs(self.reference.score(pcm,'full')-self.best_score)<1e-10
        self.log('verified',samples=len(pcm),duration=len(pcm)/self.reference.rate,
                 dither=True,reference='native 8-bit /1, full band, DC removed')
        self.save('00-Baseline',self.baseline)

    @classmethod
    def for_converter(cls, mod, timeline, settings, plan, progress):
        search = cls.__new__(cls)
        search.output = None
        search.progress = progress
        search.stages = {}
        search.evaluations = 0
        search.mod = mod
        search.timeline = timeline
        search.settings = settings
        search.plan = plan
        search.options = plan[4]
        search.protected = {sid for sid, option in enumerate(search.options, 1)
                            if option.locked or option.mute
                            or (option.codec == 'traceflex' and option.trace_reuse)}
        search.initialize()
        return search

    def initialize(self):
        self.baseline=list(self.plan[0]); self.frames=self.plan[3]
        self.used=sorted({v.sample for _,vs in self.timeline.ticks for v in vs if v.sample})
        self.reference=SongReference(self.mod,self.timeline,self.settings)
        self.ref=self.reference.values.astype(np.int32)
        self.count=len(self.ref); self.spf=samples_per_frame(self.settings)
        self.points=np.empty((self.count,4),np.int32); self.gains=np.empty((self.count,4),np.int16)
        self.filter=np.zeros(self.count,np.uint8)
        switches=list(led_filter.schedule(self.timeline,self.settings,self.frames).items())+[(self.frames,False)]
        self.filter_end=0
        for (start,on),(end,_) in zip(switches,switches[1:]):
            if on: self.filter[start*self.spf:end*self.spf]=1; self.filter_end=end*self.spf
        self.coeff=led_filter.coefficients(self.settings.mixer_rate)
        renderer = self.output / 'research_trace_render.dll' if self.output is not None else None
        if renderer is None or not renderer.is_file():
            renderer = DEFAULT_OUTPUT / 'research_trace_render.dll'
        if not renderer.is_file():
            raise ValueError('Build the full-song renderer with validation/Build-Research-Renderer.cmd.')

        self.dll=ct.CDLL(str(renderer.resolve()))
        self.dll.research_map.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.dll.research_map.restype=None
        self.dll.research_render.argtypes=[ct.c_void_p]*4+[ct.c_int]*5+[ct.c_void_p]*3+[ct.c_int]
        self.dll.research_render.restype=ct.c_double
        self.map_key=None
        self._compiled={}
        self.best=list(self.baseline); self.best_score=self.score(self.best)
        banks={p.packed[:tc.TRANSFORM_HEADER] for p in self.best if p.bits==25}
        if len(banks)>1:raise ValueError('This research runner currently requires a single shared Trace bank.')
        if banks:self.book=next(iter(banks))
        else:
            flex=next((p.trace_book for p in self.best if p.bits==28),None)
            if flex is not None:
                if flex.geometry.pool_size!=2048 or flex.geometry.skip_count!=8:
                    raise ValueError('This research runner currently requires a 2,048-byte Trace bank and eight skips per join.')
                self.book=tc.make_book(flex.pool,flex.skips,flex.geometry.gains)
            else:
                from modmagic.mixed_trace import song_book
                self.book=song_book(self.mod,self.timeline)
        self.original_book=self.book

    def log(self,event,**values):
        if self.output is None:
            from modmagic.progress import report
            if event == 'allocation_screen':
                report(self.progress, None, f"Full-song allocation: instrument {values['instrument']} ({values['progress']:.0f}%)")
            elif event in ('joint_allocation_win', 'allocation_sweep'):
                report(self.progress, None, f"Full-song allocation: {values['full_snr']:.3f} dB")
            elif event == 'page_candidates':
                report(self.progress, None, f"Testing section layouts: instrument {values['instrument']} ({values['progress']:.0f}%)")
            elif event in ('polish_cycle', 'page_upgrade', 'page_bank_refit'):
                report(self.progress, None, f"Full-song Trace search: {values['full_snr']:.3f} dB")
            return
        row=dict(event=event,elapsed_seconds=round(time.perf_counter()-self.started,2),**values)
        print(json.dumps(row),flush=True); self.trials.append(row)
        self.checkpoint()

    def checkpoint(self):
        data=dict(source=str(self.mod.path),source_sha256=hashlib.sha256(self.mod.path.read_bytes()).hexdigest(),
            objective='full-band DC-removed SNR vs native /1 8-bit mix, dither on',
            reference_duration=self.count/self.reference.rate,evaluations=self.evaluations,
            stages=self.stages,history=self.trials)
        (self.output/'research.json').write_text(json.dumps(data,indent=2),encoding='utf8')

    @staticmethod
    def shape(prepared): return tuple((len(p.pcm),p.loop_start,p.divide) for p in prepared)

    def mapping(self,prepared):
        key=self.shape(prepared)
        if key==self.map_key:return
        events,frames=schedule_voice_events(self.timeline,prepared,self.settings)
        assert frames==self.frames
        records=np.asarray([(f,ch,*v) for f,changes in events for ch,v in changes.items()],np.int64)
        offsets=np.cumsum([0]+[len(p.pcm) for p in prepared[:-1]])
        meta=np.asarray([(offset,len(p.pcm),p.loop_start) for offset,p in zip(offsets,prepared)],np.int32)
        self.dll.research_map(records.ctypes.data,len(records),meta.ctypes.data,frames,self.spf,
                              self.points.ctypes.data,self.gains.ctypes.data)
        self.map_key=key

    def evaluate(self,prepared,output=None,raw=None):
        self.mapping(prepared)
        samples=np.concatenate([p.pcm for p in prepared]).astype(np.int16)
        dual=self.settings.dual_volume
        if dual and raw is None:
            raw=np.empty(self.count,np.int32)
        error=self.dll.research_render(self.points.ctypes.data,self.gains.ctypes.data,samples.ctypes.data,
            self.filter.ctypes.data,self.count,self.filter_end,*self.coeff,None if dual else self.ref.ctypes.data,
            output.ctypes.data if output is not None and not dual else None,raw.ctypes.data if raw is not None else None,
            int(self.settings.output_dither))
        if dual:
            dac=volume_dac(True)
            if output is None:
                output=np.empty(self.count,np.int16)
            dac.render_levels(raw,self.settings.output_dither,output)
            error=ac_energy(output*dac.pcm8_step-self.ref)
        self.evaluations+=1
        value = snr_db(self.reference.full_energy, error)
        return -math.inf if value is None else value

    def score(self,prepared): return self.evaluate(prepared)

    def render(self,prepared):
        output=np.empty(self.count,np.int16); self.evaluate(prepared,output)
        return output*volume_dac(self.settings.dual_volume).preview_step

    def compiled(self,prepared):
        key=self.shape(prepared)
        if key not in self._compiled:
            self._compiled[key]=compile_events(self.timeline,prepared,self.settings)
        return self._compiled[key]

    def budget(self,prepared):
        stream,_,_=self.compiled(prepared)
        if self.output is None:
            from modmagic.convert import EVENTS, payload_layout, trace_layout
            if any(not self.protects(sid, prepared[sid]) for sid in self.protected):
                return math.inf
            shared = trace_layout(prepared, stream, self.settings)
            return shared.end if shared is not None else payload_layout(prepared, (EVENTS + len(stream) + 3) & ~3)[2]
        return layout(prepared,len(stream),allow_overflow=True).end

    def protects(self, sid, sample):
        original = self.baseline[sid]
        return (sample is original or
                (sample.divide, sample.loop_start) == (original.divide, original.loop_start)
                and np.array_equal(sample.pcm, original.pcm))

    def build(self,prepared):
        stream,events,frames=self.compiled(prepared)
        if self.output is None:
            from modmagic.convert import trace_layout
            shared = trace_layout(prepared, stream, self.settings)
        else:
            shared = layout(prepared, len(stream))
        options=[]
        for sid,p in enumerate(prepared[1:],1):
            option=replace(self.options[sid-1],divide=p.divide)
            if p.bits in (4,8):option=replace(option,codec='pcm',bits=p.bits)
            elif p.bits==16:option=replace(option,codec='vq16',bits=8,force_codec=True)
            elif p.bits==25:option=replace(option,codec='trace24',bits=8)
            elif p.bits==28:
                g=p.trace_book.geometry
                option=replace(option,codec='traceflex',bits=8,trace_points=g.points,
                    trace_width=g.width,trace_pool=g.pool_size)
            options.append(option)
        plan=(prepared,stream,events,frames,options,[],shared.end if shared else self.budget(prepared))
        return _build_rom(self.mod,self.timeline,self.settings,plan,shared=shared)

    def save(self,name,prepared,**extra):
        if self.output is None:
            self.stages[name] = self.score(prepared)
            return
        pcm=self.render(prepared); scores=self.reference.scores(pcm)
        error=self.reference.error(pcm)
        scores['high_band']=snr_db(band_energy(self.ref,self.reference.rate,5000,self.reference.rate/2),
            band_energy(error,self.reference.rate,5000,self.reference.rate/2))
        row=dict(**scores,used_bytes=self.budget(prepared),**extra)
        try:
            result=self.build(prepared)
            result.report['combined_research']=dict(**row,experimental=True)
            save_result(result,self.output/(name+'.bin'))
            row['arm_bytes']=result.report['arm_bytes']
        except (ValueError,AssertionError) as exc:
            row['cart_unavailable']=str(exc)
        write_wav(self.output/(name+'.wav'),pcm,round(self.reference.rate))
        self.stages[name]=row; self.log('saved',name=name,**row)
        # Exact prepared state is reusable independently of converter choices.
        import pickle
        with (self.output/(name+'.state')).open('wb') as f:
            pickle.dump(dict(prepared=prepared,book=self.book,options=self.options),f)

    def resume(self,name):
        import pickle
        with (self.output/(name+'.state')).open('rb') as f:data=pickle.load(f)
        self.best=data['prepared'];self.book=data['book'];self.options=data['options']
        self.best_score=self.score(self.best)
        self.log('resume',name=name,full_snr=self.best_score)

    def source(self,sid,divide=None):
        option=replace(self.options[sid-1],codec='pcm',bits=8,
            divide=self.options[sid-1].divide if divide is None else divide)
        return prepare(self.mod.samples[sid-1],option,self.settings.filter)

    def select(self,source,points=192,book=None,paths=0):
        book=book or self.book; pool,skips,gains=unpack(book)
        g=ResearchGeometry(2048,points,3,tuple(map(tuple,gains.astype(int).tolist())))
        b=Book(g,pool.tobytes(),tuple(map(tuple,skips.astype(int).tolist())))
        x,w=blocks_for(source.pcm.astype(np.int8).tobytes(),g)
        codes=assign(b,x,w,paths)
        if points==192:return fixed_sample(source,book,codes)
        pcm=decode_blocks(b,codes).ravel()[:len(source.pcm)]
        return replace(source,pcm=pcm,packed=bytes_for_codes(g,codes),bits=28,trace_book=b)

    def allocate(self):
        """Screen all single substitutions, solve additive budgets, verify true song scores."""
        import pickle
        cache = None if self.output is None else self.output/'allocation-choices.state'
        base=list(self.baseline); baseline_score=self.score(base); base_bytes=self.budget(base)
        base_error=10**(-baseline_score/10)
        signature = None if cache is None else hashlib.sha256(self.mod.path.read_bytes()+self.original_book+
            json.dumps(self.project,sort_keys=True).encode()).hexdigest()
        choices={}
        if cache is not None and cache.exists():
            with cache.open('rb') as f:saved=pickle.load(f)
            if saved.get('signature')==signature:
                choices=saved['choices'];self.log('allocation_cache',choices=sum(map(len,choices.values())))
        for number,sid in enumerate(self.used,1):
            if sid in choices:continue
            original=base[sid]
            candidates=[Choice(sid,'incumbent',original)]
            if sid in self.protected:
                choices[sid] = candidates
                continue
            seen={(original.bits,original.divide,original.packed)}
            def add(label,p):
                key=(p.bits,p.divide,p.packed)
                if key not in seen:
                    seen.add(key); candidates.append(Choice(sid,label,p))
            for divide in sorted({1,2,4,original.divide}):
                for bits in (4,8):
                    option=replace(self.options[sid-1],codec='pcm',bits=bits,divide=divide)
                    try:add(f'PCM{bits}/{divide}',prepare(self.mod.samples[sid-1],option,self.settings.filter))
                    except ValueError:pass
                option=replace(self.options[sid-1],codec='vq16',bits=8,divide=divide,force_codec=True)
                try:add(f'VQ16/{divide}',prepare(self.mod.samples[sid-1],option,self.settings.filter))
                except ValueError:pass
                try: source=self.source(sid,divide)
                except ValueError:continue
                add(f'Trace192/{divide}',self.select(source))
                if divide in (1,original.divide):
                    for points in (96,128,256,384):
                        add(f'Trace{points}/{divide}',self.select(source,points))
            for c in candidates:
                trial=list(base);trial[sid]=c.sample
                try:
                    c.delta_bytes=self.budget(trial)-base_bytes
                    c.score=self.score(trial)
                    c.delta_error=10**(-c.score/10)-base_error
                except ValueError:
                    c.delta_bytes=100000;c.delta_error=1000;c.score=-100
            # Keep the incumbent even when a single-score approximation dominates it.
            frontier=[c for i,c in enumerate(candidates) if i==0 or not any(
                d.delta_bytes<=c.delta_bytes and d.delta_error<=c.delta_error and
                (d.delta_bytes<c.delta_bytes or d.delta_error<c.delta_error)
                for d in candidates)]
            choices[sid]=frontier
            if cache is not None:
                with cache.open('wb') as f:pickle.dump(dict(signature=signature,choices=choices),f)
            self.log('allocation_screen',instrument=sid,progress=round(100*number/len(self.used),1),
                tried=len(candidates),frontier=[dict(label=c.label,bytes=c.delta_bytes,full_snr=c.score) for c in frontier])
        # Multiple-choice knapsack. Byte deltas include the real event stream,
        # dictionaries and descriptors of each substitution. Shared descriptors
        # can make this estimate conservative; every assembled result is repacked.
        groups=[choices[sid] for sid in self.used]
        minimums=[min(c.delta_bytes for c in group) for group in groups]
        capacity=32768-base_bytes-sum(minimums)
        if capacity < 0:
            return
        costs=np.full(capacity+1,np.inf);costs[0]=0
        histories=[]
        for group,minimum in zip(groups,minimums):
            after=np.full_like(costs,np.inf);chosen=np.full(len(costs),-1,np.int16)
            for j,c in enumerate(group):
                extra=c.delta_bytes-minimum
                if extra>capacity:continue
                a=costs[:len(costs)-extra]+c.delta_error
                view=after[extra:];take=a<view
                view[take]=a[take];chosen[extra:][take]=j
            histories.append(chosen);costs=after
        selections=set()
        # Examine a range of byte limits instead of only the closest fit.
        for limit in np.linspace(max(0,capacity-4096),capacity,48,dtype=int):
            at=int(np.argmin(costs[:limit+1]));picks=[]
            if not np.isfinite(costs[at]):continue
            for group,minimum,history in zip(groups[::-1],minimums[::-1],histories[::-1]):
                j=int(history[at]);picks.append(j);at-=group[j].delta_bytes-minimum
            selections.add(tuple(reversed(picks)))
        # Lagrange sweeps also include options that benefit from shared overhead.
        for weight in np.geomspace(1e-9,1e-3,100):
            selections.add(tuple(min(range(len(g)),key=lambda i:g[i].delta_error+weight*g[i].delta_bytes) for g in groups))
        best=list(base);best_score=baseline_score if base_bytes <= 32768 else -math.inf;best_labels={}
        def candidate(picks):
            prepared=list(base);labels={}
            for sid,group,j in zip(self.used,groups,picks):
                prepared[sid]=group[j].sample
                if j:labels[sid]=group[j].label
            return prepared,labels
        for n,picks in enumerate(sorted(selections),1):
            prepared,labels=candidate(picks);size=self.budget(prepared)
            if size>32768:continue
            score=self.score(prepared)
            # An overflowed decoder is not an exportable win.
            if score>best_score:
                try:self.build(prepared)
                except ValueError:continue
                best,best_score,best_labels=prepared,score,labels
                self.log('joint_allocation_win',combination=n,full_snr=score,used_bytes=size,choices=labels)
        # Actual-score local swaps, including a deliberate loss buying a gain.
        for sweep in range(3):
            scored=[];chosen=None;top_score=best_score
            current_size=self.budget(best)
            for sid in self.used:
                for c in choices[sid]:
                    if c.sample.packed==best[sid].packed and c.sample.divide==best[sid].divide:continue
                    trial=list(best);trial[sid]=c.sample
                    size=self.budget(trial);score=self.score(trial)
                    scored.append((score-best_score,size-current_size,c))
                    if size<=32768 and score>top_score:
                        try:self.build(trial)
                        except ValueError:continue
                        chosen=trial;top_score=score;labels={sid:c.label}
            donors=sorted((x for x in scored if x[1]<0),key=lambda x:x[0]/(-x[1]),reverse=True)[:14]
            receivers=sorted((x for x in scored if x[0]>0),key=lambda x:x[0],reverse=True)[:16]
            pairs=0
            for _,_,a in donors:
                for _,_,b in receivers:
                    if a.sid==b.sid:continue
                    trial=list(best);trial[a.sid]=a.sample;trial[b.sid]=b.sample
                    size=self.budget(trial)
                    if size>32768:continue
                    pairs+=1;score=self.score(trial)
                    if score>top_score:
                        try:self.build(trial)
                        except ValueError:continue
                        chosen=trial;top_score=score;labels={a.sid:a.label,b.sid:b.label}
            self.log('allocation_sweep',sweep=sweep+1,pairs=pairs,full_snr=top_score,improved=chosen is not None)
            if chosen is None:break
            best,best_score=chosen,top_score;best_labels.update(labels)
        self.best,self.best_score=best,best_score
        self.choices=choices
        self.save('01-Joint-Allocation',best,choices=best_labels,
                  screened_choices=sum(map(len,choices.values())),joint_combinations=len(selections))

    def trace_members(self,prepared):
        return [sid for sid in self.used if prepared[sid].bits in (25,28)]

    def trace_data(self,prepared,targets=None,weights=None):
        """Every consumer of the shared pool, including flexible patterns."""
        rows=[]
        for sid in self.trace_members(prepared):
            p=prepared[sid]
            if p.bits==25:
                pool,skips,gains=unpack(p.packed[:tc.TRANSFORM_HEADER])
                g=ResearchGeometry(2048,192,3,tuple(map(tuple,gains.astype(int).tolist())))
                b=Book(g,pool.tobytes(),tuple(map(tuple,skips.astype(int).tolist())))
                codes=codes_of(p)
            else:
                from modmagic.flex_trace import read_codes
                b=p.trace_book;g=b.geometry;codes=read_codes(g,p.packed)
            x=self.source(sid,p.divide).pcm.astype(float) if targets is None else targets[sid]
            w=np.ones(len(x)) if weights is None else weights[sid]
            pad=-len(x)%g.points
            x=np.pad(x,(0,pad)).reshape(-1,g.points)
            w=np.pad(w,(0,pad)).reshape(x.shape)
            rows.append((sid,b,codes,x,w))
        return rows

    def replace_book(self,prepared,pool,gains=None,skips=None):
        result=list(prepared)
        for sid in self.trace_members(prepared):
            p=prepared[sid]
            if p.bits==25:
                _,old_skips,old_gains=unpack(p.packed[:tc.TRANSFORM_HEADER])
                book=tc.make_book(pool,old_skips if skips is None else skips,old_gains if gains is None else gains)
                result[sid]=fixed_sample(p,book,codes_of(p))
            else:
                b=p.trace_book
                g=ResearchGeometry(b.geometry.pool_size,b.geometry.points,b.geometry.width,
                    tuple(map(tuple,np.asarray(b.geometry.gains if gains is None else gains,dtype=int).tolist())))
                b=Book(g,pool,b.skips if skips is None else tuple(map(tuple,np.asarray(skips,dtype=int).tolist())))
                from modmagic.flex_trace import read_codes
                pcm=decode_blocks(b,read_codes(g,p.packed)).ravel()[:len(p.pcm)]
                result[sid]=replace(p,pcm=pcm,trace_book=b)
        return result

    def playback_targets(self,prepared,step=0.):
        self.mapping(prepared)
        lengths=[len(p.pcm) for p in prepared];offsets=np.cumsum([0]+lengths)
        weight=np.zeros(offsets[-1]); gradient=np.zeros_like(weight)
        if step:
            out=np.empty(self.count,np.int16);self.evaluate(prepared,out)
            error=out.astype(float)*volume_dac(self.settings.dual_volume).pcm8_step-self.ref
            error-=error.mean()
            # Straight-through proposal only: transpose the exact filter's
            # linear part, respecting its bypass schedule and hidden history.
            impulse=np.zeros(96);a=b=0.;b0,a1,a2=np.asarray(self.coeff)/4096
            for i in range(len(impulse)):
                x=1. if i==0 else 0.;y=b0*x+a
                a=2*b0*x-a1*y+b;b=b0*x-a2*y;impulse[i]=y
            filtered=np.convolve(error*self.filter,impulse[::-1],mode='full')[len(impulse)-1:len(impulse)-1+self.count]
            error=error*(1-self.filter)+filtered
        for ch in range(4):
            index=self.points[:,ch];gain=self.gains[:,ch].astype(float)
            weight+=np.bincount(index,gain*gain,minlength=len(weight))
            if step:gradient+=np.bincount(index,gain*error,minlength=len(weight))
        targets=[];weights=[]
        for sid,p in enumerate(prepared):
            w=weight[offsets[sid]:offsets[sid+1]]
            if step:
                grad=gradient[offsets[sid]:offsets[sid+1]]
                x=p.pcm.astype(float)-step*64*np.divide(grad,w,out=np.zeros_like(grad),where=w>0)
            else:x=self.source(sid,p.divide).pcm.astype(float) if sid in self.used else p.pcm.astype(float)
            targets.append(np.clip(x,-128,127));weights.append(w)
        return targets,weights

    def polish(self,cycles=12,learn=True):
        from modmagic.flex_search import refit
        if not self.trace_members(self.best):
            self.log('polish_skipped',reason='The winning allocation needs no Trace bank.')
            return
        start_score=self.best_score
        accepted=0
        def accept(prepared,label):
            nonlocal accepted
            score=self.score(prepared)
            if score>self.best_score+1e-8 and self.budget(prepared)<=32768:
                self.best,self.best_score=prepared,score;accepted+=1
                first=self.best[self.trace_members(self.best)[0]]
                if first.bits==25:self.book=first.packed[:tc.TRANSFORM_HEADER]
                else:self.book=tc.make_book(first.trace_book.pool,first.trace_book.skips,first.trace_book.geometry.gains)
                self.log('polish_accept',operation=label,full_snr=score)
                return True
            return False
        for cycle in range(cycles):
            before=self.best_score
            # Both direct sample refits and song-error proposals are tried.
            for kind,step in (('sample',0.),('song',.35),('song',1.0)):
                targets,weights=self.playback_targets(self.best,step)
                data=self.trace_data(self.best,targets,weights)
                pool=next(iter(data))[1].pool
                updated=refit(pool,[(b,c,x,w) for _,b,c,x,w in data])
                old=np.frombuffer(pool,np.int8).astype(float);new=np.frombuffer(updated,np.int8).astype(float)
                for blend in (1.,.5,.25):
                    combined=np.clip(np.rint(old+blend*(new-old)),-128,127).astype(np.int8).tobytes()
                    if combined!=pool:accept(self.replace_book(self.best,combined),f'{kind} refit {blend:g}')
            if learn:
                targets,weights=self.playback_targets(self.best,.5)
                data=self.trace_data(self.best,targets,weights)
                gains=np.asarray(data[0][1].geometry.gains,dtype=int)
                numerator=np.zeros((16,4));denominator=np.zeros((16,4))
                for sid,b,codes,x,w in data:
                    g=b.geometry;modes=codes>>g.mode_shift
                    pos=route_addresses(g,b.skips,codes)
                    pool=np.frombuffer(b.pool,np.int8).astype(float);wave=pool[pos]
                    backward=modes==g.reverse_mode;x=x.copy();w=w.copy()
                    x[backward]=x[backward,::-1];w[backward]=w[backward,::-1]
                    for m in range(16):
                        rows=modes==m
                        numerator[m]+=np.sum((w[rows]*wave[rows]*(x[rows]+.5)).reshape(-1,4,g.run),axis=(0,2))
                        denominator[m]+=np.sum((w[rows]*wave[rows]**2).reshape(-1,4,g.run),axis=(0,2))
                for m in range(16):
                    values=gains[m].copy()
                    if m<14:
                        estimate=16*numerator[m].sum()/max(1,denominator[m].sum())
                        candidates=[np.full(4,int(np.clip(round(estimate),-16,16))),values-1,values+1]
                    else:
                        estimate=np.rint(16*np.divide(numerator[m],denominator[m],out=values.astype(float)/16,where=denominator[m]>0))
                        candidates=[estimate.astype(int),values-1,values+1]
                    for values in candidates:
                        values=np.clip(values,-16,16)
                        # Preserve inversion/reversal semantics; do not create a dead zero mode.
                        values=np.clip(values,-16,-1) if m==12 else np.clip(values,1,16)
                        candidate=gains.copy();candidate[m]=values
                        if np.array_equal(candidate,gains):continue
                        pool=self.trace_data(self.best)[0][1].pool
                        if accept(self.replace_book(self.best,pool,candidate),f'gain/transform {m}'):
                            gains=candidate
            # Reassign using an actual-song residual target. Exact DP considers
            # all legal start/skip/gain codes under this proposal metric.
            targets,weights=self.playback_targets(self.best,.5)
            for sid,b,_,x,w in self.trace_data(self.best,targets,weights):
                codes=assign(b,x.astype(np.float32),w.astype(np.float32),0)
                p=self.best[sid]
                if p.bits==25:
                    book=tc.make_book(b.pool,b.skips,b.geometry.gains)
                    candidate=fixed_sample(p,book,codes)
                else:
                    pcm=decode_blocks(b,codes).ravel()[:len(p.pcm)]
                    candidate=replace(p,pcm=pcm,packed=bytes_for_codes(b.geometry,codes))
                trial=list(self.best);trial[sid]=candidate
                accept(trial,f'reassign {sid}')
            # Learn skip values from active consumers, then reassign all members.
            if cycle%3==0:
                data=self.trace_data(self.best,*self.playback_targets(self.best,0))
                group=[row for row in data if row[1].geometry.points==192]
                if group:
                    b=group[0][1]
                    codes=np.concatenate([row[2] for row in group]);x=np.concatenate([row[3] for row in group]);w=np.concatenate([row[4] for row in group])
                    skips=refit_skips(b,codes,x,w)
                    trial=self.replace_book(self.best,b.pool,skips=skips)
                    for sid,b,_,x,w in self.trace_data(trial,*self.playback_targets(trial,0)):
                        codes=assign(b,x.astype(np.float32),w.astype(np.float32),0);p=trial[sid]
                        if p.bits==25:trial[sid]=fixed_sample(p,tc.make_book(b.pool,b.skips,b.geometry.gains),codes)
                        else:trial[sid]=replace(p,pcm=decode_blocks(b,codes).ravel()[:len(p.pcm)],packed=bytes_for_codes(b.geometry,codes))
                    accept(trial,'joint skip refit and reassign')
            self.log('polish_cycle',cycle=cycle+1,limit=cycles,full_snr=self.best_score,
                     improvement=self.best_score-before,accepted=accepted)
            self.save(('03-Learned-Transforms' if learn else '02-Full-Song-Refit'),self.best,
                      cycles=cycle+1,accepted=accepted,start_snr=start_score)
            if self.best_score-before<1e-6 and cycle>=2:break

    def wide(self,original=False):
        from modmagic.flex_trace import AlignedWideGeometry, WideGeometry, seed_skips
        from validation.compare_wide_trace import freeze_layout,source_regions,encode,verify_final
        # Both layouts use the current learned transform rows, so only the
        # address/join allocation changes between these paired comparisons.
        base=list(self.baseline if original else self.best);base_score=self.score(base)
        stream,events,frames=self.compiled(base)
        plan=(base,stream,events,frames,self.options,[],self.budget(base))
        pool,learned_skips,gains=unpack(self.original_book if original else self.book)
        trials=[];winner=None;winning=base_score
        for sid in (sid for sid in (12,14,21,29) if sid in self.used):
            for aligned in (False,True):
                g=ResearchWideGeometry(32768,192,3,tuple(map(tuple,gains.astype(int).tolist())),aligned)
                menus=[('seed',seed_skips(g))]
                if g.skip_count==4:
                    menus.append(('trained',tuple(tuple(dict.fromkeys([0,(-g.run)&32767]+[
                        (int(x) if x<1024 else int(x)-2048)&32767 for x in row]))[:4] for row in learned_skips)))
                for name,skips in menus:
                    if any(len(row)!=g.skip_count for row in skips):continue
                    try:
                        frozen,p,shared,descriptor=freeze_layout(self.mod,self.timeline,self.settings,plan,[sid],pool.tobytes(),192,
                                                                  geometry=g,skips=skips)
                        regions,only=source_regions(frozen,p,shared,[sid],pool.tobytes(),False)
                        allowed=regions!='excluded'
                        p,shared,codes,usage=encode(frozen,p,shared,descriptor,[sid],regions,allowed,0)
                        result=_build_rom(self.mod,self.timeline,self.settings,p,shared=shared)
                        score=self.score(result.prepared)
                        row=dict(instrument=sid,start_bits=g.start_bits,skip_bits=g.skip_bits,used_selector_bits=g.mode_shift+4,
                                 menu=name,full_snr=score,used_bytes=result.report['used_bytes'],source_points=usage)
                        if score>winning:
                            winner=(result,frozen,allowed,score);winning=score
                        trials.append(row);self.log('wide_trial',**row)
                    except (ValueError,BudgetError) as exc:self.log('wide_unavailable',instrument=sid,start_bits=g.start_bits,reason=str(exc))
        report=dict(baseline=base_score,baseline_build='original' if original else 'learned',trials=trials,winning_snr=winning,
                    legal_full_space=1<<24,tradeoff='Even starts; four skips at each join; all ROM bytes still readable.')
        suffix='-original' if original else ''
        (self.output/f'wide-address-study{suffix}.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        if winner:
            result,frozen,allowed,score=winner
            pcm=self.render(result.prepared)
            sid=next(x['instrument'] for x in trials if x['full_snr']==score)
            verify_final(result,frozen,[sid],allowed,4192,pcm)
            save_result(result,self.output/f'06-Wide-Full-Selector{suffix}.bin')
            write_wav(self.output/f'06-Wide-Full-Selector{suffix}.wav',pcm,round(self.reference.rate))
        self.stages['06-Wide-Selector-Study'+suffix]=report;self.checkpoint()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=DEFAULT_PROJECT)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--stage',choices=('verify','allocation','polish','regions','refine-regions','wide','all'),default='all')
    parser.add_argument('--cycles',type=int,default=12)
    parser.add_argument('--wide-original',action='store_true')
    args=parser.parse_args(); r=Research(args.project,args.output)
    if args.stage in ('allocation','all'):r.allocate()
    if args.stage in ('polish','all'):
        if args.stage=='polish':r.resume('01-Joint-Allocation')
        r.polish(3,learn=False)
        r.polish(args.cycles,learn=True)
    if args.stage in ('regions','all'):
        if args.stage=='regions':r.resume('03-Learned-Transforms')
        from validation.research_trace_regions import run
        run(r)
    if args.stage=='refine-regions':
        r.resume('03-Learned-Transforms')
        from validation.research_trace_regions import refine_saved
        refine_saved(r)
    if args.stage in ('wide','all'):
        if args.stage=='wide':r.resume('03-Learned-Transforms')
        r.wide(args.wide_original)


if __name__=='__main__':main()
