"""Region-level rate/distortion experiments with fully serialized index costs."""
from dataclasses import replace
import json
import math
import struct
from collections import Counter
import numpy as np
from modmagic import trace_codec as tc
from modmagic.convert import write_wav
from modmagic.flex_trace import Book, bytes_for_codes, decode_blocks,read_codes
from modmagic.flex_search import assign, blocks_for,refit
from validation.trace_region_formats import (PAGE,MODES,pcm_bytes,pcm_decode,
    pack_patches,decode_patches,pack_pages,decode_pages)


def placeholder(p,data,pcm,book=None):
    # Used for storage accounting only. This deliberately never goes to a BIN.
    if book is not None:return replace(p,pcm=pcm,packed=book+data,bits=25,trace_book=None)
    header=p.packed[:tc.TRANSFORM_HEADER] if p.bits==25 else b''
    return replace(p,pcm=pcm,packed=header+data)


def payload(p):return p.packed[tc.TRANSFORM_HEADER:] if p.bits==25 else p.packed


def save_simulation(r,name,prepared,reserve,book_bytes=None,**details):
    if r.output is None:
        return dict(full=r.score(prepared), **details)
    pcm=r.render(prepared);scores=r.reference.scores(pcm)
    row=dict(**scores,used_bytes=r.budget(prepared)+reserve,decoder_reserve_bytes=reserve,
        simulation_only=True,cartridge_decoder_implemented=False,**details)
    write_wav(r.output/(name+'.wav'),pcm,round(r.reference.rate))
    (r.output/(name+'.json')).write_text(json.dumps(row,indent=2),encoding='utf8')
    import pickle
    with (r.output/(name+'.state')).open('wb') as f:
        pickle.dump(dict(prepared=prepared,book=book_bytes or r.book,details=row),f)
    r.stages[name]=row;r.log('region_result',name=name,**row)
    return row


def refine_page_bank(r,winner,base,selections,books,reserve,current_book):
    """Fit all shared-bank consumers together and accept only true song gains."""
    refits=0;winning=r.score(winner)
    for iteration in range(4):
        before=winning;targets,weights=r.playback_targets(winner,.5)
        fixed=list(winner)
        for sid in selections:fixed[sid]=replace(fixed[sid],bits=8,trace_book=None)
        inputs=[(b,c,x,w) for _,b,c,x,w in r.trace_data(fixed,targets,weights)]
        for sid,modes in selections.items():
            packet=payload(winner[sid]);count=len(modes);origin=4+2*count
            directory=np.frombuffer(packet,'<u2',count=count,offset=4).astype(int)&8191
            for page,mode in enumerate(modes):
                kind=MODES[mode]
                if not isinstance(kind,int):continue
                b=books[kind];start=page*PAGE;n=min(PAGE,len(winner[sid].pcm)-start)
                x=targets[sid][start:start+n];w=weights[sid][start:start+n];pad=-n%kind
                x=np.pad(x,(0,pad)).reshape(-1,kind);w=np.pad(w,(0,pad)).reshape(x.shape)
                end=directory[page+1] if page+1<count else len(packet)-origin
                codes=read_codes(b.geometry,packet[origin+directory[page]:origin+end])
                inputs.append((b,codes,x,w))
        old_pool=np.frombuffer(current_book,np.int8,count=2048).astype(float)
        proposal=np.frombuffer(refit(current_book[:2048],inputs),np.int8).astype(float)
        best_change=None
        for blend in (1.,.5,.25):
            pool_bytes=np.clip(np.rint(old_pool+blend*(proposal-old_pool)),-128,127).astype(np.int8).tobytes()
            new_book=pool_bytes+current_book[2048:]
            new_books={n:replace(b,pool=pool_bytes) for n,b in books.items()}
            trial=r.replace_book(fixed,pool_bytes)
            for sid in selections:
                packet=payload(winner[sid]);pcm=decode_pages(packet,len(winner[sid].pcm),new_books)
                trial[sid]=placeholder(base[sid],packet,pcm,new_book)
            score=r.score(trial)
            if score>winning+1e-8 and r.budget(trial)+reserve<=32768:
                winning=score;best_change=(trial,new_book,new_books);refits+=1
        if best_change is not None:winner,current_book,books=best_change
        r.log('page_bank_refit',iteration=iteration+1,full_snr=winning,improvement=winning-before)
        if winning<=before+1e-8:break
    return winner,current_book,books,winning,refits


def refine_saved(r):
    import pickle
    from validation.research_trace_engine import ResearchGeometry,unpack
    with (r.output/'05-Variable-Pages-Polished.state').open('rb') as f:state=pickle.load(f)
    winner=state['prepared'];details=state['details'];reserve=details['decoder_reserve_bytes']
    current_book=state['book'];pool,skips,gains=unpack(current_book)
    table=tuple(map(tuple,gains.astype(int).tolist()))
    books={n:Book(ResearchGeometry(2048,n,3,table),pool.tobytes(),tuple(map(tuple,skips.astype(int).tolist())))
           for n in MODES if isinstance(n,int)}
    selections={}
    for sid in map(int,details['page_modes']):
        packet=payload(winner[sid])
        if winner[sid].bits==25 and packet[:2]==b'PG':
            count=struct.unpack_from('<H',packet,2)[0]
            selections[sid]=np.frombuffer(packet,'<u2',count=count,offset=4).astype(int)>>13
    winner,current_book,books,winning,refits=refine_page_bank(r,winner,r.best,selections,books,reserve,current_book)
    for sid in selections:
        np.testing.assert_array_equal(decode_pages(payload(winner[sid]),len(winner[sid].pcm),books),winner[sid].pcm)
    save_simulation(r,'05-Variable-Pages-Polished',winner,reserve,book_bytes=current_book,
        accepted_bank_refits=refits,baseline_snr=r.best_score,page_points=PAGE,directory_bytes_per_page=2,
        page_modes={sid:dict(Counter(str(MODES[m]) for m in modes)) for sid,modes in selections.items()},
        beats_playable_baseline=winning>r.best_score,
        note='Serialized and roundtrip checked. Exact dithered song score; 256-byte ARM extension remains an allowance.')


def donors(r,base):
    score=r.score(base);size=r.budget(base);result=[]
    for sid in r.trace_members(base):
        p=base[sid];points=p.trace_book.geometry.points if p.bits==28 else 192
        for n in sorted({192,384}-{points}):
            if n<points:continue
            source=r.source(sid,p.divide);candidate=r.select(source,n)
            trial=list(base);trial[sid]=candidate
            delta=r.budget(trial)-size
            if delta<0:
                value=r.score(trial)
                result.append((sid,candidate,delta,value-score))
    result.sort(key=lambda c:c[3]/(-c[2]),reverse=True)
    r.log('region_donors',candidates=len(result),best=[dict(instrument=sid,saved=-cost,snr_change=delta)
        for sid,p,cost,delta in result[:10]])
    return result


def patches(r,base,donor_list):
    baseline=r.score(base);size=r.budget(base);reserve=128
    _,weight=r.playback_targets(base,0)
    choices=[]
    for sid in r.trace_members(base):
        p=base[sid];source=r.source(sid,p.divide).pcm
        error=(source.astype(float)-p.pcm)**2*weight[sid]
        n=min(96,len(source));worst=int(np.convolve(error,np.ones(n),mode='valid').argmax())
        windows=sorted(set([(0,min(k,len(source))) for k in (24,48,96,192)]+[(worst,n)]))
        for start,n in windows:
            for bits in (4,8):
                packet=pack_patches(payload(p),[(start,bits,source[start:start+n])])
                pcm=decode_patches(packet,p.pcm)
                candidate=placeholder(p,packet,pcm)
                trial=list(base);trial[sid]=candidate
                score=r.score(trial);delta=r.budget(trial)-size
                if score>baseline:choices.append((sid,candidate,delta,score-baseline,start,n,bits))
    choices.sort(key=lambda x:x[3]/x[2],reverse=True)
    best=None;winning=-math.inf;selected=None;trials=0
    # Multiple donor changes are allowed, so code/metadata overhead is paid.
    donor_sets=[()]+[(d,) for d in donor_list[:12]]
    donor_sets += [(a,b) for i,a in enumerate(donor_list[:8]) for b in donor_list[i+1:8] if a[0]!=b[0]]
    for choice in choices[:32]:
        sid,p,_,_,start,n,bits=choice
        for donor_set in donor_sets:
            if any(d[0]==sid for d in donor_set):continue
            trial=list(base);trial[sid]=p
            for dsid,dp,_,_ in donor_set:trial[dsid]=dp
            total=r.budget(trial)+reserve
            if total>32768:continue
            trials+=1;score=r.score(trial)
            if score>winning:
                winning,best=score,trial
                selected=dict(instrument=sid,start=start,points=n,pcm_bits=bits,
                    donors=[x[0] for x in donor_set],beats_playable_baseline=score>baseline)
    r.log('patch_screen',improving_single_patches=len(choices),feasible_combinations=trials)
    if best is not None:
        save_simulation(r,'04-PCM-Patch-Simulation',best,reserve,baseline_snr=baseline,**selected)
    else:r.log('patch_unavailable',reason='No patch plus decoder reserve fit in 32 KiB')


def pages(r,base):
    from validation.research_trace_engine import ResearchGeometry,unpack
    pool,skips,gains=unpack(r.book);table=tuple(map(tuple,gains.astype(int).tolist()))
    books={n:Book(ResearchGeometry(2048,n,3,table),pool.tobytes(),tuple(map(tuple,skips.astype(int).tolist())))
           for n in MODES if isinstance(n,int)}
    targets,weights=r.playback_targets(base,.5)
    cache={};baseline=r.score(base);base_size=r.budget(base)
    for number,sid in enumerate(r.trace_members(base),1):
        if sid in r.protected:
            continue
        p=base[sid];source=r.source(sid,p.divide).pcm
        values=[];raws=[]
        for mode in MODES:
            if isinstance(mode,int):
                b=books[mode];x,w=blocks_for(source.astype(np.int8).tobytes(),b.geometry)
                # Match against the song-residual target with actual playback weights.
                pad=-len(source)%mode
                x=np.pad(targets[sid],(0,pad)).reshape(-1,mode).astype(np.float32)
                w=np.pad(weights[sid],(0,pad)).reshape(x.shape).astype(np.float32)
                codes=assign(b,x,w,0)
                reconstructed=decode_blocks(b,codes).ravel()[:len(source)]
                raw=bytes_for_codes(b.geometry,codes)
                chunks=[raw[3*(start//mode):3*((min(start+PAGE,len(source))+mode-1)//mode)]
                        for start in range(0,len(source),PAGE)]
            else:
                bits=int(mode[3:]);raw=pcm_bytes(source,bits);reconstructed=pcm_decode(raw,len(source),bits)
                chunks=[pcm_bytes(source[start:start+PAGE],bits) for start in range(0,len(source),PAGE)]
            values.append(reconstructed);raws.append(chunks)
        costs=np.asarray([[len(chunk) for chunk in row] for row in raws])
        losses=[]
        for reconstructed in values:
            diff=weights[sid]*(reconstructed-targets[sid])**2
            losses.append(np.add.reduceat(diff,np.arange(0,len(diff),PAGE))/4096/r.reference.full_energy)
        cache[sid]=(values,raws,costs,np.asarray(losses))
        r.log('page_candidates',instrument=sid,progress=round(100*number/len(r.trace_members(base)),1),pages=costs.shape[1])
    # Shared mode-length table, and conservative code-extension reserve.
    reserve=256+16
    results={};retained=None
    for pcm_allowed in (False,True):
        winner=None;winning=-math.inf;best_modes={};count=0
        if retained is not None:
            winner,winning,best_modes=retained
        for penalty in np.geomspace(1e-9,2e-3,90):
            trial=list(base);selected={}
            for sid,(values,raws,costs,losses) in cache.items():
                menu=8 if pcm_allowed else 6
                modes=np.argmin(losses[:menu]+penalty*costs[:menu],axis=0)
                try:packet=pack_pages(modes,[raws[m][i] for i,m in enumerate(modes)])
                except ValueError:continue
                p=base[sid];pcm=decode_pages(packet,len(p.pcm),books)
                expected=np.concatenate([values[m][i*PAGE:(i+1)*PAGE] for i,m in enumerate(modes)])
                np.testing.assert_array_equal(pcm,expected)
                proposal=placeholder(p,packet,pcm,r.book)
                # An instrument can retain its fixed format and avoid indexing.
                index_cost=len(packet)-(len(payload(p)))
                old_loss=np.sum(weights[sid]*(p.pcm-targets[sid])**2)/4096/r.reference.full_energy
                loss=losses[modes,np.arange(len(modes))].sum()
                if loss+penalty*index_cost<old_loss:
                    trial[sid]=proposal
                    selected[sid]=dict(Counter(str(MODES[m]) for m in modes))
            if not selected:continue
            total=r.budget(trial)+reserve
            if total>32768:continue
            count+=1;score=r.score(trial)
            if score>winning:
                winner,winning,best_modes=trial,score,selected
        name='05-Variable-Pages-With-PCM' if pcm_allowed else '05-Variable-Pages-Trace-Only'
        if winner is not None:
            results[name]=save_simulation(r,name,winner,reserve,baseline_snr=baseline,
                page_points=PAGE,directory_bytes_per_page=2,page_modes=best_modes,
                feasible_combinations=count,beats_playable_baseline=winning>baseline,
                note='Exact serialized streams; 256-byte decoder reserve is a design allowance, not measured ARM code.')
            retained=(winner,winning,best_modes)
        else:r.log('pages_unavailable',pcm_allowed=pcm_allowed,reason='No indexed plan fits after decoder reserve')
    if retained is not None:
        winner,winning,best_modes=retained
        winner=list(winner)
        selections={}
        for sid in best_modes:
            packet=payload(winner[sid]);n=struct.unpack_from('<H',packet,2)[0]
            selections[sid]=np.frombuffer(packet,'<u2',count=n,offset=4).astype(int)>>13
        # Spend the remainder on regions with the best measured whole-song gain.
        for sweep in range(16):
            proposals=[]
            for sid,modes in selections.items():
                values,raws,costs,losses=cache[sid]
                for page,old in enumerate(modes):
                    for new in range(8):
                        benefit=losses[old,page]-losses[new,page]
                        extra=costs[new,page]-costs[old,page]
                        if benefit>0 and r.budget(winner)+reserve+extra<=32768:
                            proposals.append((benefit/max(1,extra),sid,page,new))
            proposals.sort(reverse=True)
            accepted=None;score_now=winning
            for _,sid,page,new in proposals[:160]:
                modes=selections[sid].copy();modes[page]=new
                values,raws,_,_=cache[sid]
                try:packet=pack_pages(modes,[raws[m][i] for i,m in enumerate(modes)])
                except ValueError:continue
                trial=list(winner);pcm=winner[sid].pcm.copy()
                pcm[page*PAGE:(page+1)*PAGE]=values[new][page*PAGE:(page+1)*PAGE]
                trial[sid]=placeholder(base[sid],packet,pcm,r.book)
                if r.budget(trial)+reserve>32768:continue
                score=r.score(trial)
                if score>score_now+1e-8:accepted=(trial,sid,modes,page,new);score_now=score
            if accepted is None:break
            winner,sid,modes,page,new=accepted;selections[sid]=modes;winning=score_now
            r.log('page_upgrade',sweep=sweep+1,instrument=sid,page=page,mode=MODES[new],
                  full_snr=winning,used_bytes=r.budget(winner)+reserve)
        for sid,modes in selections.items():
            np.testing.assert_array_equal(decode_pages(payload(winner[sid]),len(winner[sid].pcm),books),winner[sid].pcm)
        save_simulation(r,'05-Variable-Pages-Allocated',winner,reserve,
            baseline_snr=baseline,page_points=PAGE,directory_bytes_per_page=2,
            page_modes={sid:dict(Counter(str(MODES[m]) for m in modes)) for sid,modes in selections.items()},
            beats_playable_baseline=winning>baseline)
        winner,current_book,books,winning,refits=refine_page_bank(r,winner,base,selections,books,reserve,r.book)
        if r.output is None:
            r.section_winner = (winner, current_book, selections)
        results['05-Variable-Pages-Polished']=save_simulation(r,'05-Variable-Pages-Polished',winner,reserve,
            book_bytes=current_book,accepted_bank_refits=refits,
            baseline_snr=baseline,page_points=PAGE,directory_bytes_per_page=2,
            page_modes={sid:dict(Counter(str(MODES[m]) for m in modes)) for sid,modes in selections.items()},
            beats_playable_baseline=winning>baseline,
            note='Serialized and roundtrip checked. Exact dithered song score; 256-byte ARM extension remains an allowance.')
    return results


def run(r):
    base=list(r.best);d=donors(r,base);patches(r,base,d);pages(r,base)
