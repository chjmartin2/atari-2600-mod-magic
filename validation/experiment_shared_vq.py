"""Offline shared-dictionary experiment. Never changes production codecs or BINs."""
from pathlib import Path
from dataclasses import dataclass,replace,asdict
import argparse,hashlib,json,sys,time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from modmagic.convert import SampleSettings,Prepared,Result,prepare,plan_rom,render_result,write_wav
from modmagic.module import read_mod,sequence
from modmagic.presets import single_scope
from modmagic.playback_analysis import PlaybackAnalysis
from modmagic.sample_codec import decode,encode_weighted
from modmagic.audio import sample_rate,samples_per_frame
from modmagic.fit import acceptable
from modmagic import led_filter


@dataclass
class Instrument:
    sid:int
    pcm:np.ndarray
    blocks:np.ndarray
    weights:np.ndarray
    initial:bytes


def instrument(sid,pcm,weights,initial):
    pcm=np.asarray(pcm,dtype=np.int8)
    pad=(-len(pcm))%16
    blocks=np.pad(pcm.astype(float),(0,pad)).reshape(-1,16)
    w=np.pad(np.asarray(weights,dtype=float),(0,pad)).reshape(-1,16)
    # Equal total relative-error influence per instrument. The read histogram
    # within each instrument retains actual frequency and squared tracker gain.
    w=w/max(float(np.sum(w*blocks*blocks)),float(np.sum(w)),1.)
    return Instrument(sid,pcm,blocks,w,initial)


def candidates(book):
    shapes=np.frombuffer(book,dtype=np.int8).astype(np.int16).reshape(16,16)
    return ((shapes[None,:,:]*np.arange(1,17)[:,None,None])>>4).reshape(256,16).astype(float)


def assign(item,book):
    waves=candidates(book);codes=np.empty(len(item.blocks),dtype=np.uint8);error=0.
    for start in range(0,len(codes),512):
        x=item.blocks[start:start+512];w=item.weights[start:start+512]
        distance=w@(waves*waves).T-2*(w*x)@waves.T
        ids=distance.argmin(1);codes[start:start+len(x)]=ids
        error+=float(np.sum(w*(x-waves[ids])**2))
    return codes,error


def objective(losses):
    losses=np.asarray(losses)
    return float(losses.mean()+.5*losses.max())


def book_loss(items,book):
    return objective([assign(item,book)[1] for item in items])


def refine(items,seed,iterations=12):
    """Refine exact shape/gain assignments; keep the best integer codebook."""
    current=seed;best=seed;best_loss=book_loss(items,seed)
    for iteration in range(iterations):
        numerator=np.zeros((16,16));denominator=np.zeros((16,16))
        for item in items:
            ids,_=assign(item,current);shape=ids&15;gain=((ids>>4).astype(float)+1)/16
            for k in range(1,16):
                mask=shape==k;g=gain[mask,None];w=item.weights[mask]
                numerator[k]+=(w*g*item.blocks[mask]).sum(0)
                denominator[k]+=(w*g*g).sum(0)
        shapes=np.frombuffer(current,dtype=np.int8).astype(float).reshape(16,16).copy()
        np.divide(numerator,denominator,out=shapes,where=denominator>0)
        shapes[0]=0
        new=np.clip(np.rint(shapes),-128,127).astype(np.int8).tobytes()
        loss=book_loss(items,new)
        if loss<best_loss:best,best_loss=new,loss
        if new==current:break
        current=new
    return best


def train(items):
    # Start from both the best existing dictionary and a pooled training run.
    old=min((item.initial for item in items),key=lambda b:book_loss(items,b))
    data=np.concatenate([item.blocks.ravel() for item in items]).astype(np.int8)
    weights=np.concatenate([item.weights.ravel() for item in items]).astype('<f4')
    pooled=encode_weighted(data.tobytes(),weights.tobytes())[:256]
    choices=[old,pooled,refine(items,old),refine(items,pooled)]
    return min(choices,key=lambda b:book_loss(items,b))


def cost_matrix(items,books):
    return np.array([[assign(item,book)[1] for book in books] for item in items])


def grouped(items,count,rounds=5,initial_indices=None):
    """Greedy medoid seed, then alternate instrument grouping and bank training."""
    old=[item.initial for item in items]
    if initial_indices is None:
        cost=cost_matrix(items,old)
        chosen=[min(range(len(old)),key=lambda k:objective(cost[:,k]))]
        while len(chosen)<count:
            chosen.append(min((k for k in range(len(old)) if k not in chosen),
                              key=lambda k:objective(cost[:,chosen+[k]].min(1))))
    else:
        chosen=list(initial_indices)
        if len(chosen)!=count or len(set(chosen))!=count or any(k<0 or k>=len(old) for k in chosen):
            raise ValueError('Initial banks require distinct valid instrument indices.')
    books=[old[k] for k in chosen];best=None
    for iteration in range(rounds):
        cost=cost_matrix(items,books);group=cost.argmin(1)
        score=objective(cost.min(1))
        if best is None or score<best[0]:best=(score,list(books),group.copy())
        print(f'{count} banks, grouping pass {iteration+1}: objective {score:.6f}; groups '+
              str([[item.sid for item,g in zip(items,group) if g==k] for k in range(count)]),flush=True)
        new=[]
        for k in range(count):
            members=[item for item,g in zip(items,group) if g==k]
            new.append(train(members) if members else books[k])
        if new==books:break
        books=new
    cost=cost_matrix(items,books);score=objective(cost.min(1))
    if score<best[0]:best=(score,list(books),cost.argmin(1))
    return best[1],best[2]


def replace_samples(baseline,items,books,groups):
    result=list(baseline)
    for item,group in zip(items,groups):
        codes,_=assign(item,books[group]);packed=books[group]+codes.tobytes();p=baseline[item.sid]
        result[item.sid]=replace(p,packed=packed,pcm=decode(packed,len(p.pcm)))
        assert len(p.packed)==len(packed) and result[item.sid].loop_start==p.loop_start
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'exports/Rhythm-Shared-VQ-Experiment')
    args=parser.parse_args();folder=args.output;folder.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();mod=read_mod(ROOT/'examples/Rhythm_is_a_dancer.mod');timeline=sequence(mod)
    source_hash=hashlib.sha256(mod.path.read_bytes()).hexdigest()
    input_path=ROOT/'validation/sample-tuner/Rhythm_is_a_dancer-aggressive.json'
    saved=json.loads(input_path.read_text());opts=[SampleSettings(**o) for o in saved['samples']]
    settings=replace(single_scope(),scope_window_ms=10,auto_fit=False)
    baseline,stream,events,frames,opts,changes,total=plan_rom(mod,timeline,settings,opts,True)
    assert total==saved['used_bytes']==38758
    items=[];analyses={};reference=list(baseline)
    for sid,p in enumerate(baseline):
        if p.bits!=16:continue
        print('Preparing actual playback weights for instrument',sid,flush=True)
        analysis=PlaybackAnalysis(mod,timeline,settings,opts,sid-1);analyses[sid]=analysis
        original=prepare(mod.samples[sid-1],replace(opts[sid-1],codec='pcm',bits=8),settings.filter)
        reference[sid]=original
        weights=analysis.trace(opts[sid-1])[2]
        items.append(instrument(sid,original.pcm,weights,p.packed[:256]))
    assert len(items)==23
    print('Training one shared dictionary',flush=True)
    one=[train(items)];onegroups=np.zeros(len(items),dtype=int)
    print('Training four grouped dictionaries',flush=True)
    four,fourgroups=grouped(items,4)
    variants={'01-separate':baseline,'02-one-shared':replace_samples(baseline,items,one,onegroups),
              '03-four-shared':replace_samples(baseline,items,four,fourgroups),'00-reference-same-rates':reference}
    groups_by_name={'02-one-shared':(one,onegroups),'03-four-shared':(four,fourgroups)}
    report=dict(source_sha256=source_hash,input_plan_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
        settings=asdict(settings),sample_settings=[asdict(o) for o in opts],baseline_bytes=total,
        unchanged_instruments=[i for i in range(1,len(baseline)) if baseline[i].bits!=16],
        training='Deterministic pooled and existing-codebook seeds; integer shape/gain refinement; equal instrument relative-error weights; objective mean error + 0.5 worst error.',
        limitations=['Offline experiment, no production codec or cartridge decoder changes.',
                     'Reference retains current rates/gains/filtering; only VQ quantization is removed. Other formats stay unchanged.',
                     'Fidelity metrics compare each VQ instrument against original 8-bit /1 at its configured gain.',
                     'Shared ROM sizes exclude new pointer/format/code overhead; present decoder still stores duplicated headers.',
                     'Training is heuristic, not a proof of the best dictionary or grouping. Listening and hardware tests remain necessary.'],variants={})
    for name,prepared in variants.items():
        if name.startswith('00-'):continue
        rows=[]
        for item in items:
            metrics=analyses[item.sid].fidelity(opts[item.sid-1],prepared[item.sid])
            rows.append(dict(sample=item.sid,passes_aggressive=acceptable(metrics,'aggressive'),**metrics))
        banks,group=(groups_by_name[name] if name in groups_by_name else
                     ([item.initial for item in items],np.arange(len(items))))
        for k,book in enumerate(banks):(folder/f'{name}-dictionary-{k+1:02}.dat').write_bytes(book)
        bank_rows=[[item.sid for item,g in zip(items,group) if g==k] for k in range(len(banks))]
        ideal=total-(len(items)-len(banks))*256
        report['variants'][name]=dict(dictionary_bytes=256*len(banks),dictionary_groups=bank_rows,
            projected_shared_rom_bytes=ideal,projected_over_budget=ideal-32768,
            unchanged_layout_bytes=total,failed_instruments=[r['sample'] for r in rows if not r['passes_aggressive']],
            mean_played_error=float(np.mean([r['played_error'] for r in rows])),
            mean_spectral_error=float(np.mean([r['spectral_error'] for r in rows])),
            worst_level_db=min(r['level_db'] for r in rows),instruments=rows)
        for item in items:(folder/f'{name}-sample-{item.sid:02}.vq').write_bytes(prepared[item.sid].packed)
        print(name,ideal,'bytes, fails',report['variants'][name]['failed_instruments'],flush=True)
    # Save measurements before longer rendering; completed runs add waveform checks.
    (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    switches=led_filter.schedule(timeline,settings,frames);rate=round(sample_rate(settings));audio={}
    for name,prepared in variants.items():
        print('Rendering',name,flush=True)
        r=dict(samples_per_frame=samples_per_frame(settings),settings=asdict(settings),
               led_filter=any(switches.values()),filter_events=list(switches.items()))
        result=Result(b'',prepared,events,frames,r,opts)
        pcm=render_result(result);audio[name]=pcm
        write_wav(folder/f'{name}-full.wav',pcm,rate)
        starts=(0,32,64,128,256,384)
        montage=np.concatenate([np.concatenate((pcm[round(t*rate):round((t+10)*rate)],np.zeros(rate//2,dtype=np.int16))) for t in starts])
        write_wav(folder/f'{name}-comparison.wav',montage,rate)
        if name in report['variants']:
            report['variants'][name]['clipped_output_percent']=r['clipped_output_percent']
    ref=audio['00-reference-same-rates'].astype(float)
    for name in report['variants']:
        pcm=audio[name].astype(float);error=float(np.sum((pcm-ref)**2));energy=float(ref@ref)
        report['variants'][name]['mixed_audio_snr_db']=10*np.log10(energy/max(error,1))
        report['variants'][name]['output_samples']=len(pcm)
    # Rank the instruments with greatest measured error regression.
    old={r['sample']:r for r in report['variants']['01-separate']['instruments']}
    changed=report['variants']['03-four-shared']['instruments']
    worst=sorted(changed,key=lambda r:r['played_error']-old[r['sample']]['played_error'],reverse=True)[:4]
    report['largest_error_regressions']=[dict(sample=r['sample'],played_error_change=r['played_error']-old[r['sample']]['played_error']) for r in worst]
    report['comparison_excerpt_starts_seconds']=[0,32,64,128,256,384]
    report['comparison_excerpt_duration_seconds']=10
    report['elapsed_seconds']=time.monotonic()-started
    assert hashlib.sha256(mod.path.read_bytes()).hexdigest()==source_hash
    for name,prepared in variants.items():
        assert all(len(a.pcm)==len(b.pcm) and a.loop_start==b.loop_start and a.divide==b.divide for a,b in zip(prepared,baseline))
        for sid in report['unchanged_instruments']:assert prepared[sid].packed==baseline[sid].packed
    report['verification']='All lengths, rates, loops and event records fixed; non-VQ payloads identical; MOD hash unchanged; all VQ payloads decoded with existing decoder.'
    (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    lines=['# Rhythm shared VQ experiment','',
           'The converter and cartridge decoder are unchanged. No BIN was created or overwritten.',
           'All variants use the saved Aggressive sample settings. These are comparison files, not approved production audio.','',
           'Listen to the four `*-comparison.wav` files in numerical order. Each contains the same 10-second passages at 0, 32, 64, 128, 256 and 384 seconds, separated by half a second of silence. No loudness normalization is applied.',
           '`00-reference-same-rates` removes VQ quantization but preserves the current downsampling and other sample settings. It is not the original Amiga audio. The `*-full.wav` files contain the complete song.','',
           '| Variant | Dictionary bytes | Projected ROM bytes | Instruments failing Aggressive limits | Mix SNR vs same-rate reference |',
           '|---|---:|---:|---|---:|']
    for name,v in report['variants'].items():
        lines.append(f'| {name} | {v["dictionary_bytes"]} | {v["projected_shared_rom_bytes"]} | {v["failed_instruments"]} | {v["mixed_audio_snr_db"]:.2f} dB |')
    lines+=['','Projected ROM sizes subtract duplicate dictionary headers only. A future shared format needs additional pointer/format/code accounting. Current-layout payloads still occupy 38,758 bytes.',
            'Dictionary files and `.vq` instrument payloads permit independent inspection. `report.json` contains full per-instrument metrics and grouping.','',
            '## Four dictionary groups','']
    lines += [f'- Bank {i+1}: instruments '+', '.join(map(str,g)) for i,g in enumerate(report['variants']['03-four-shared']['dictionary_groups'])]
    (folder/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('COMPLETE',folder,round(report['elapsed_seconds'],1),'seconds',flush=True)


if __name__=='__main__':main()
