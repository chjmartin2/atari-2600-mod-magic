"""Bounded, in-context Zimtohrli search over actual playable encodings."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
import hashlib
import struct

import numpy as np

from . import sample_codec
from .convert import Prepared, prepare
from .flex_trace import FORMAT, bytes_for_codes, decode_blocks, read_codes, route_addresses
from .progress import report
from .section_search import as_fixed_section, books_for
from .section_trace import LENGTHS, SectionBook
from .trace_codec import DEFAULT_SKIPS, TRANSFORMS, make_book
from validation.trace_region_formats import PAGE, decode_pages, pack_pages, pcm_bytes


class CandidateDoesNotFit(ValueError):
    """A legal proposed edit cannot be scheduled or placed on this cartridge."""


@lru_cache(maxsize=12)
def _books(bank):
    return dict(zip(LENGTHS, books_for(bank)))


def _pages(sample):
    """Expose fixed and directory-backed Trace packets as the same logical pages."""
    length = sample.trace_book.fixed_points
    if length:
        stride = PAGE // length * 3
        return [(LENGTHS.index(length), sample.packed[i:i + stride])
                for i in range(0, len(sample.packed), stride)]
    count = struct.unpack_from('<H', sample.packed, 2)[0]
    directory = struct.unpack_from(f'<{count}H', sample.packed, 4)
    data = sample.packed[4+2*count:]
    offsets = [entry & 8191 for entry in directory] + [len(data)]
    return [(entry >> 13, data[offsets[i]:offsets[i+1]]) for i,entry in enumerate(directory)]


def _with_pages(sample, pages, *, retain_fixed=True, bank=None):
    bank = bank or sample.trace_book.pool
    point_count = len(sample.pcm)
    fixed = sample.trace_book.fixed_points
    if retain_fixed and fixed and all(mode == LENGTHS.index(fixed) for mode,_ in pages):
        packed = b''.join(raw for _,raw in pages)
        book = _books(bank)[fixed]
        pcm = decode_blocks(book, read_codes(book.geometry, packed)).ravel()[:point_count]
    else:
        if sum(len(raw) for _,raw in pages) > 8192:
            return None
        fixed = 0
        packed = pack_pages([mode for mode,_ in pages], [raw for _,raw in pages])
        pcm = decode_pages(packed, point_count, _books(bank))
    return replace(sample, packed=packed, pcm=pcm, trace_book=SectionBook(bank, fixed))


def _source_at(mod, sid, settings, option, *, divide, bits=8):
    plain = replace(option, codec='pcm', bits=bits, divide=divide)
    try:
        return prepare(mod.samples[sid-1], plain, settings.filter)
    except ValueError as exc:
        if '65,535 points' not in str(exc):
            raise
        return None


def _source_for_packet(mod, sid, settings, sample, option):
    source = _source_at(mod, sid, settings, option, divide=sample.divide)
    if source is None or len(source.pcm) < len(sample.pcm):
        return sample.pcm
    return source.pcm[:len(sample.pcm)]


def _trace_edits(sample, option, depth):
    pages = _pages(sample)
    books = _books(sample.trace_book.pool)
    for operation in ('quieter', 'louder', 'route'):
        new = []
        for mode,raw in pages:
            if mode >= len(LENGTHS):
                new.append((mode, raw))
                continue
            book = books[LENGTHS[mode]]
            g = book.geometry
            codes = read_codes(g, raw)
            modes = codes >> g.mode_shift
            if operation == 'route':
                # A different first join, keeping the start, gain and later joins.
                mask = np.uint32((g.skip_count-1) << g.start_bits)
                changed = (codes & ~mask) | ((codes + (1 << g.start_bits)) & mask)
            else:
                # Select a legal gain vector closest to the requested gain change.
                # This map uses the fixed format's coefficients only.
                gains = np.asarray(g.gains, np.int32)
                factor = .75 if operation == 'quieter' else 1.30
                lookup = ((gains[:,None,:]*factor - gains[None,:,:])**2).sum(axis=2)
                lookup[:,g.reverse_mode] = np.inf
                table = lookup.argmin(axis=1).astype(np.uint32)
                table[g.reverse_mode] = g.reverse_mode
                changed = (codes & ((1 << g.mode_shift)-1)) | (table[modes] << g.mode_shift)
            new.append((mode, bytes_for_codes(g, changed)))
        revised = _with_pages(sample, new)
        if revised is not None and revised.packed != sample.packed:
            yield f'Trace selectors {operation}', revised, option


def _vq_seed(source):
    """An explicit VQ16 proposal seeded by peak and zero crossings of source blocks."""
    x = np.pad(source.pcm, (0,-len(source.pcm)%16)).reshape(-1,16).astype(np.int32)
    peak = np.max(np.abs(x),axis=1)
    gains = np.clip((peak+7)//8,1,16)
    crossings = np.count_nonzero(np.diff(np.signbit(x),axis=1),axis=1)
    # Sixteen deterministic shape classes; reserve code zero for true silence.
    ids = np.where(peak==0,0,1+np.minimum(14,2*crossings+(x[:,0]<0)))
    shapes = np.zeros((16,16),np.int8)
    for code in np.unique(ids[ids!=0]):
        members = np.flatnonzero(ids==code)
        unit = np.rint(x[members]*16/gains[members,None])
        shapes[code] = np.clip(np.mean(unit,axis=0).round(),-128,127)
    codes = ((gains-1)*16+ids).astype(np.uint8)
    packed = shapes.tobytes()+codes.tobytes()
    return replace(source, bits=16, trace_book=None, packed=packed,
                   pcm=sample_codec.decode(packed,len(source.pcm)))


def _seed_bank(values):
    points = np.resize(values,2048).astype(np.int8)
    return make_book(points.tobytes(),DEFAULT_SKIPS,TRANSFORMS)


def _trace_seed(source, bank):
    length=192
    book=_books(bank)[length]
    g=book.geometry
    count=(len(source.pcm)+length-1)//length
    # Start each block at a pool point with the same quantized amplitude and
    # slope direction as the source. The cyclic source offset breaks ties.
    pool=np.frombuffer(book.pool,np.int8).astype(np.int16)
    def keys(x,following):
        return ((x+128)//16)*2+(following>x)
    pool_keys=keys(pool,np.roll(pool,-1))
    starts=np.arange(count,dtype=np.uint32)*length
    src_keys=keys(source.pcm[starts],source.pcm[np.minimum(starts+1,len(source.pcm)-1)])
    addresses=starts%len(pool)
    for key in np.unique(src_keys):
        options=np.flatnonzero(pool_keys==key)
        if options.size:
            mask=src_keys==key
            addresses[mask]=options[np.searchsorted(options,addresses[mask])%len(options)]
    gains=np.asarray(g.gains)
    unity=int(np.sum((gains-16)**2,axis=1).argmin())
    codes=addresses | np.uint32(unity << g.mode_shift)
    pcm=decode_blocks(book,codes).ravel()[:len(source.pcm)]
    return replace(source,bits=FORMAT,packed=bytes_for_codes(g,codes),pcm=pcm,
                   trace_book=SectionBook(bank,length))


def _sample_edits(mod, sid, settings, current, option, seed_bank, depth):
    source=mod.samples[sid-1]
    if option.codec=='native':
        if option.force_codec:
            return
        pcm=_source_at(mod,sid,settings,option,divide=1)
        if pcm is not None:
            yield 'Original native-rate PCM8',pcm,replace(option,codec='pcm',bits=8,divide=1)
        return
    sample=as_fixed_section(current)
    if isinstance(sample.trace_book,SectionBook):
        yield from _trace_edits(sample,_section_option(option,sample),depth)
    elif sample.bits==16:
        codes=np.frombuffer(sample.packed[256:],np.uint8)
        for delta in (-1,1):
            gain=np.clip((codes>>4).astype(np.int16)+delta,0,15)
            raw=sample.packed[:256]+((gain<<4)|(codes&15)).astype(np.uint8).tobytes()
            revised=replace(sample,packed=raw,pcm=sample_codec.decode(raw,len(sample.pcm)))
            yield f'VQ16 selector gain {delta:+}',revised,replace(option,codec='vq16',bits=8,divide=sample.divide)
    elif sample.bits in (4,8):
        for gain in (.90,1.10):
            opt=replace(option,codec='pcm',bits=sample.bits,divide=sample.divide,
                        gain=min(4,option.gain*gain))
            revised=_source_at(mod,sid,settings,opt,divide=sample.divide,bits=sample.bits)
            if revised is not None:
                yield f'PCM gain ×{gain:g}',revised,opt

    # Budget candidates are explicit legal PCM/VQ/Trace encodings. No lossy
    # codec selection, training threshold or SNR shortlist runs here.
    cap=min(len(source.pcm),option.trim or len(source.pcm))
    if option.preserve_loop and source.loop_start<source.loop_end:
        cap=min(cap,source.loop_end)
    if option.tail_limit:
        cap=min(cap,option.tail_limit)
    min_div=max(1,(cap+65534)//65535)
    divs={max(min_div,min(16,sample.divide)),max(min_div,min(16,sample.divide*2))}
    if sample.divide>1:
        divs.add(max(min_div,sample.divide//2))
    for divide in sorted(divs):
        if divide>16:
            continue
        clean=_source_at(mod,sid,settings,option,divide=divide)
        if clean is None or len(clean.pcm)>65535:
            continue
        if (not option.force_codec or option.codec=='pcm') and len(clean.pcm)<=65535:
            for bits in (4,8):
                opt=replace(option,codec='pcm',bits=bits,divide=divide)
                if (len(clean.pcm)*bits+7)//8<=32768:
                    candidate=clean if bits==8 else prepare(source,opt,settings.filter)
                    yield f'PCM{bits} /{divide}',candidate,opt
        if (not option.force_codec or option.codec=='vq16') and len(clean.pcm)>32:
            opt=replace(option,codec='vq16',bits=8,divide=divide)
            yield f'VQ16 /{divide}',_vq_seed(clean),opt
        if divide==sample.divide and not isinstance(sample.trace_book,SectionBook) and not option.force_codec:
            opt=replace(option,codec='traceflex',bits=8,divide=divide,trace_pool=2048,
                        trace_points=192,trace_width=3)
            yield 'Shared Trace seed',_trace_seed(clean,seed_bank),opt


def _section_option(option,sample):
    return replace(option,codec='traceflex',bits=8,divide=sample.divide,trace_pool=2048,
                   trace_points=sample.trace_book.fixed_points or option.trace_points,trace_width=3)


def _section_edits(mod,sid,settings,sample,option,depth):
    sample=as_fixed_section(sample)
    if not isinstance(sample.trace_book,SectionBook):
        return
    pages=_pages(sample)
    books=_books(sample.trace_book.pool)
    source=_source_for_packet(mod,sid,settings,sample,option)
    # Attack, sustained middle and tail pages can require different byte allocations.
    indices=list(dict.fromkeys([0,len(pages)-1] + ([len(pages)//2] if depth>1 else [])))
    for index in indices:
        mode, raw=pages[index]
        start=index*PAGE
        target=source[start:start+PAGE]
        modes={6,7} if index==0 else {6}
        if mode<len(LENGTHS):
            modes.update((max(0,mode-1),min(len(LENGTHS)-1,mode+1)))
        else:
            modes.add(3)
        for new_mode in sorted(modes-{mode}):
            if new_mode>=len(LENGTHS):
                payload=pcm_bytes(target,4 if new_mode==6 else 8)
            elif mode<len(LENGTHS):
                old_length,new_length=LENGTHS[mode],LENGTHS[new_mode]
                oldbook=books[old_length]
                oldcodes=read_codes(oldbook.geometry,raw)
                positions=np.arange(0,len(target),new_length)
                old_index,offset=np.divmod(positions,old_length)
                addresses=route_addresses(oldbook.geometry,oldbook.skips,oldcodes)
                next_codes=(oldcodes[old_index]&np.uint32(0xfffff800)) | addresses[old_index,offset].astype(np.uint32)
                payload=bytes_for_codes(books[new_length].geometry,next_codes)
            else:
                length=LENGTHS[new_mode]
                unity=int(np.sum((np.asarray(books[length].geometry.gains)-16)**2,axis=1).argmin())
                codes=(np.arange(0,len(target),length,dtype=np.uint32)+start)%2048 | (unity<<20)
                payload=bytes_for_codes(books[length].geometry,codes)
            edited=pages.copy()
            edited[index]=(new_mode,payload)
            proposal=_with_pages(sample,edited)
            if proposal is not None:
                label=LENGTHS[new_mode] if new_mode<len(LENGTHS) else ('PCM4','PCM8')[new_mode-6]
                yield f'Page {index+1} to {label}',proposal,_section_option(option,sample)


def _bank_groups(result, editable):
    groups=defaultdict(list)
    for sid,original in enumerate(result.prepared[1:],1):
        sample=as_fixed_section(original)
        if isinstance(sample.trace_book,SectionBook):
            groups[('Trace',sample.trace_book.pool)].append(sid)
        elif sample.bits==sample_codec.FORMAT:
            groups[('VQ16',sample.packed[:256])].append(sid)
    return [(kind,bank,tuple(ids)) for (kind,bank),ids in groups.items()
            if all(sid in editable and not result.sample_settings[sid-1].trace_reuse for sid in ids)]


def _bank_edits(result,kind,bank,ids,depth):
    size=2048 if kind=='Trace' else 256
    users=np.zeros(size,np.int32)
    totals=np.zeros(size,np.int64)
    for sid in ids:
        sample=as_fixed_section(result.prepared[sid])
        hits=np.zeros(size,np.int32)
        if kind=='Trace':
            for page,(mode,raw) in enumerate(_pages(sample)):
                if mode>=len(LENGTHS):
                    continue
                book=_books(bank)[LENGTHS[mode]]
                codes=read_codes(book.geometry,raw)
                addresses=route_addresses(book.geometry,book.skips,codes)
                selector_modes=codes >> book.geometry.mode_shift
                active=np.repeat(np.asarray(book.geometry.gains)[selector_modes]!=0,book.geometry.run,axis=1)
                reverse=selector_modes==book.geometry.reverse_mode
                addresses[reverse]=addresses[reverse,::-1]
                active[reverse]=active[reverse,::-1]
                n=min(PAGE,len(sample.pcm)-page*PAGE)
                hits+=np.bincount(addresses.ravel()[:n][active.ravel()[:n]],minlength=size).astype(np.int32)
        else:
            codes=np.frombuffer(sample.packed[256:],np.uint8)
            indices=(codes.astype(np.int32)[:,None]%16*16+np.arange(16)).ravel()[:len(sample.pcm)]
            hits=np.bincount(indices,minlength=size)
            hits[:16]=0  # Shape zero is the explicit silence codeword.
        totals+=hits
        users+=hits>0
    order=np.lexsort((np.arange(size),-totals,-users))
    locations=[int(p) for p in order if totals[p]][:depth+1]
    values=np.frombuffer(bank[:size],np.int8)
    for position in locations:
        for delta in (-4,4):
            new_value=int(values[position])+delta
            if not -128<=new_value<=127:
                continue
            array=values.copy()
            array[position]=new_value
            new_bank=array.tobytes()+bank[size:]
            replacements=[]
            for sid in ids:
                sample=as_fixed_section(result.prepared[sid])
                if kind=='Trace':
                    sample=_with_pages(sample,_pages(sample),bank=new_bank)
                else:
                    raw=new_bank+sample.packed[256:]
                    sample=replace(sample,packed=raw,pcm=sample_codec.decode(raw,len(sample.pcm)))
                option=result.sample_settings[sid-1]
                if kind=='Trace':
                    option=_section_option(option,sample)
                else:
                    option=replace(option,codec='vq16',bits=8,divide=sample.divide)
                replacements.append((sid,sample,option))
            yield f'{kind} bank byte {position} {delta:+}',replacements


def _used(result):
    return result.report['used_bytes']


def _storage_id(sample):
    return sample.bits,sample.divide,sample.loop_start,len(sample.pcm),sample.packed,sample.trace_book


def optimize_z(mod,timeline,settings,initial,*,build,evaluate,progress=None,depth=1,
               whole_per_instrument=True,preserve=None,on_incumbent=None):
    """Search a fitting seed. All listening decisions use raw standard Zimtohrli.

    build(prepared, options) must emit the real candidate; signal infeasibility
    via CandidateDoesNotFit. evaluate(result, stage, ids) scores the continuous
    mixed passages for ids, or the complete song for (). A stage draft is only
    retained after its whole-song comparison against the verified incumbent.
    """
    if type(depth) is not int or not 1<=depth<=4:
        raise ValueError('Z search depth must be an integer from 1 through 4.')
    if len(initial.rom)!=32768 or _used(initial)>32768:
        raise ValueError('The full Z search needs a playable 32 KiB starting cartridge.')
    # Only read-only references to inputs are shared. Trial results carry their
    # own reports, options and prepared lists, including when the seed wins.
    audible={voice.sample for _,voices in timeline.ticks for voice in voices if voice.sample and voice.volume}
    if hasattr(evaluate, 'active_instruments'):
        audible.intersection_update(evaluate.active_instruments)
    active=tuple(sid for sid,opt in enumerate(initial.sample_settings,1)
                 if sid in audible and len(mod.samples[sid-1].pcm) and not opt.mute and not opt.locked)
    protected=[i for i,opt in enumerate(initial.sample_settings,1) if opt.locked or opt.mute]
    logs=[]
    checkpoints=[]
    distances={}
    donors={}
    deferred=defaultdict(list)
    edits_since_seed={}

    def score(result,stage,ids):
        key=(hashlib.sha256(result.rom).digest(),ids)
        if key not in distances:
            report(progress,None,f'Zimtohrli {stage} · '+('instruments '+','.join(map(str,ids)) if ids else 'whole song'))
            value=float(evaluate(result,stage,ids))
            if not np.isfinite(value) or not 0<=value<=1:
                raise ValueError('Zimtohrli must return a finite raw distance between zero and one.')
            distances[key]=value
        return distances[key]

    def assemble(base,replacements):
        prepared=base.prepared.copy()
        options=base.sample_settings.copy()
        for sid,sample,option in replacements:
            prepared[sid]=sample
            options[sid-1]=option
        # The cartridge has one flexible-Trace decoder. Compatible fixed and
        # section descriptors address identical pool points but have different
        # descriptor layouts, so convert all compatible fixed descriptors at
        # once when introducing the section decoder. PCM, selectors and loops
        # of held instruments are identical.
        if any(isinstance(p.trace_book,SectionBook) for p in prepared):
            for sid,p in enumerate(prepared[1:],1):
                if p.bits==FORMAT and not isinstance(p.trace_book,SectionBook):
                    prepared[sid]=as_fixed_section(p)
        result=build(prepared,options)
        if len(result.rom)!=32768 or _used(result)>32768:
            raise CandidateDoesNotFit('ROM exceeds 32 KiB.')
        return result

    def local_round(base,stage,ids,proposals):
        incumbent=None
        best=base
        best_rank=None
        seen=set()
        for label,replacements in proposals:
            key=tuple((sid,_storage_id(p)) for sid,p,_ in replacements)
            if key in seen or all(_storage_id(base.prepared[sid])==_storage_id(p) for sid,p,_ in replacements):
                continue
            seen.add(key)
            log=dict(stage=stage,instruments=list(ids),proposal=label)
            logs.append(log)
            try:
                trial=assemble(base,replacements)
            except CandidateDoesNotFit as exc:
                log.update(feasible=False,reason=str(exc))
                if len(replacements)==1 and stage in ('sample','section'):
                    sid,p,opt=replacements[0]
                    extra=len(p.packed)-len(base.prepared[sid].packed)
                    deferred[sid].append((max(0,extra),label,p,opt))
                continue
            if incumbent is None:
                incumbent=score(base,stage,ids)
                best_rank=(incumbent,_used(base))
                if on_incumbent:on_incumbent(base,ids)
            z=score(trial,stage,ids)
            log.update(feasible=True,incumbent_distance=incumbent,distance=z,
                       occupied_bytes=_used(trial),incumbent_bytes=_used(base))
            saved=_used(base)-_used(trial)
            if saved>0 and len(replacements)==1 and stage in ('sample','section'):
                sid,p,opt=replacements[0]
                # Sacrifice per byte is expressed only in Z distance. Retain
                # the most efficient donor for later joint, fully rebuilt trials.
                rank=((z-incumbent)/saved,-saved)
                if sid not in donors or rank<donors[sid][0]:
                    donors[sid]=(rank,saved,label,p,opt)
            if (z,_used(trial))<best_rank:
                best=trial
                best_rank=(z,_used(trial))
                if on_incumbent:on_incumbent(best,ids)
                selected=log
        if best is not base:
            selected['selected_locally']=True
            if whole_per_instrument:
                original_distance=score(base,stage,())
                candidate_distance=score(best,stage,())
                selected.update(whole_incumbent_distance=original_distance,whole_distance=candidate_distance)
                if (candidate_distance,_used(best))>=(original_distance,_used(base)):
                    selected['accepted_whole']=False
                    if len(ids)==1 and stage in ('sample','section'):
                        sid=ids[0]
                        edits_since_seed[sid]=(best.prepared[sid],best.sample_settings[sid-1])
                    return base
                if preserve is not None and not preserve(base,best):
                    selected.update(accepted_whole=False,presence_veto=True)
                    return base
                selected['accepted_whole']=True
        return best

    champion=initial
    starting=score(champion,'baseline',())
    if on_incumbent:on_incumbent(champion)
    whole=starting
    def checkpoint(draft,stage):
        nonlocal champion,whole
        measured=score(draft,stage,())
        accept=(measured,_used(draft))<(whole,_used(champion))
        if accept and preserve is not None:
            accept=preserve(champion,draft)
        checkpoints.append(dict(stage=stage,incumbent_distance=whole,distance=measured,
                                incumbent_bytes=_used(champion),occupied_bytes=_used(draft),accepted=accept))
        if accept:
            champion,whole=draft,measured
            if on_incumbent:on_incumbent(champion)

    bank_candidates=[as_fixed_section(p) for p in initial.prepared[1:]]
    seed_bank=next((p.trace_book.pool for p in bank_candidates if isinstance(p.trace_book,SectionBook)),None)
    if seed_bank is None and active:
        seed_bank=_seed_bank(mod.samples[active[0]-1].pcm)
    for stage in ('sample','section'):
        if stage=='section' and not settings.trace_sections:
            continue
        draft=champion
        for sid in active:
            sampler=draft.prepared[sid]
            option=draft.sample_settings[sid-1]
            if stage=='sample':
                proposals=_sample_edits(mod,sid,settings,sampler,option,seed_bank,depth)
            else:
                proposals=_section_edits(mod,sid,settings,sampler,option,depth)
            trial=local_round(draft,stage,(sid,),((label,[(sid,p,o)]) for label,p,o in proposals))
            if trial is not draft:
                edits_since_seed[sid]=(trial.prepared[sid],trial.sample_settings[sid-1])
                draft=trial
        checkpoint(draft,stage)

    draft=champion
    for kind,bank,ids in _bank_groups(draft,set(active)):
        draft=local_round(draft,'bank',ids,_bank_edits(draft,kind,bank,ids,depth))
    checkpoint(draft,'bank')

    # Combine affordable edits that could not compete as single moves. The
    # shared layout is rebuilt on every attempt (payload sizes alone can lie).
    draft=champion
    donor_order=sorted(donors,key=lambda sid:donors[sid][0])
    for target in sorted(deferred):
        candidates=sorted(deferred[target],key=lambda x:x[0])
        # Explore the cheapest deferred upgrade and, at higher depth, further
        # alternatives. Keep distinct byte shapes for donor/recipient pairings.
        unique={}
        for extra,label,p,opt in candidates:
            unique.setdefault(_storage_id(p),(extra,label,p,opt))
        for extra,label,p,opt in list(unique.values())[:depth]:
            for donor in [d for d in donor_order if d!=target][:depth+1]:
                _,_,description,compact,compact_opt=donors[donor]
                replacements=[(target,p,opt),(donor,compact,compact_opt)]
                ids=tuple(sorted((donor,target)))
                draft=local_round(draft,'allocation',ids,[(f'{description} + {label}',replacements)])
    # Recover worthwhile combinations even when a complete earlier sweep lost
    # its whole-song comparison or a later shared-bank edit superseded it.
    if edits_since_seed:
        pending=[(sid,p,opt) for sid,(p,opt) in edits_since_seed.items()
                 if _storage_id(p)!=_storage_id(draft.prepared[sid])]
        if len(pending)>=2:
            ids=tuple(sid for sid,_,_ in pending)
            draft=local_round(draft,'allocation',ids,[('Combine local instrument winners',pending)])
    checkpoint(draft,'allocation')

    audit=dict(metric='Google Zimtohrli Distance with dynamic time warping',depth=depth,
               whole_per_instrument=whole_per_instrument,
               starting_distance=starting,distance=whole,starting_bytes=_used(initial),
               occupied_bytes=_used(champion),active_instruments=list(active),protected_instruments=protected,
               whole_evaluations=sum(not ids for _,ids in distances),local_evaluations=sum(bool(ids) for _,ids in distances),
               checkpoints=checkpoints,trials=logs)
    return replace(champion,report={**champion.report,'z_optimization':audit})
