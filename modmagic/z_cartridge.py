"""Recover optimized sample packets from the BIN and its ordinary build report."""
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import islice,permutations
import hashlib
import json
from .storage import exports_directory
from pathlib import Path
import struct

import numpy as np

from . import flex_trace, native_codec, sample_codec, trace_codec
from .arm_player import EVENTS, TABLE
from .convert import Prepared, Result, SampleSettings, seed_settings_match, schedule_voice_events
from .event_detail import apply_profile
from .section_search import books_for
from .section_trace import LENGTHS, SectionBook
from validation.trace_region_formats import PAGE, decode_pages, pcm_decode


def _bytes(rom,start,count):
    if start<0 or count<0 or start+count>len(rom):
        raise ValueError('Sample metadata points outside the cartridge.')
    return rom[start:start+count]


@lru_cache(maxsize=64)
def _decode_section_pcm(pool, fixed, packed, points):
    """Reuse the exact decode of unchanged sections during bank verification."""
    books = dict(zip(LENGTHS, books_for(pool)))
    pcm = flex_trace.decode(books[fixed], packed, points) if fixed else decode_pages(packed, points, books)
    pcm.flags.writeable = False
    return pcm


def _sample(rom,sid,entry,option):
    start,end,loop,word=struct.unpack_from('<4I',rom,TABLE+16*sid)
    n=end>>16
    if not n or (end|loop)&65535 or loop>end or n!=entry.get('stored_points',n):
        raise ValueError('Invalid instrument playback geometry.')
    trace=entry.get('trace',{})
    codec=entry.get('codec','')
    bank=word&0x3fffffff
    book=None
    if word in (4,8):
        bits=word
        packed=_bytes(rom,start,(bits*n+7)//8)
        pcm=pcm_decode(packed,n,bits)
    elif codec=='vq16' or word==16:
        bits=16
        size=(n+15)//16
        if 'vq_stored_codes' in entry:
            stored=(word>>16)&8191
            if stored!=entry['vq_stored_codes'] or stored>size:
                raise ValueError('Invalid compact VQ code stream length.')
            packed=_bytes(rom,word&65535,256)+_bytes(rom,start,stored)+bytes(size-stored)
        else:
            packed=(_bytes(rom,start,256+size) if word==16 else
                    _bytes(rom,bank,256)+_bytes(rom,start,size))
        pcm=sample_codec.decode(packed,n)
    elif codec=='native8-dictionary':
        bits=word
        packed=_bytes(rom,start,bits+2*((n+15)//16))
        pcm=native_codec.decode(packed,n,bits)
    elif codec in ('section-trace','flexible-trace'):
        bits=flex_trace.FORMAT
        if word>>30!=3:
            raise ValueError('Missing Trace descriptor tag.')
        pool_addr=struct.unpack('<I',_bytes(rom,bank,4))[0]
        if 'section_points' in trace or codec=='section-trace':
            fixed=struct.unpack('<I',_bytes(rom,bank+4,4))[0]&65535
            book=SectionBook(_bytes(rom,pool_addr,trace_codec.TRANSFORM_HEADER),fixed)
            if fixed:
                packed=_bytes(rom,start,3*((n+fixed-1)//fixed))
            elif entry.get('compact_section_pages'):
                from .section_trace import expand_compact_pages
                packed=expand_compact_pages(memoryview(rom)[start:],n)
            else:
                pages=(n+PAGE-1)//PAGE
                header=_bytes(rom,start,4+pages*2)
                if header[:4]!=struct.pack('<2sH',b'PG',pages):
                    raise ValueError('Invalid Trace page directory.')
                last=struct.unpack_from('<H',header,len(header)-2)[0]
                points=n-(pages-1)*PAGE
                mode=last>>13
                tail=(3*((points+LENGTHS[mode]-1)//LENGTHS[mode]) if mode<len(LENGTHS)
                      else (points+1)//2 if mode==6 else points)
                packed=_bytes(rom,start,len(header)+(last&8191)+tail)
            # All addresses, geometry, descriptors and payloads are still read
            # from this ROM. Give each Prepared its own editable PCM array.
            pcm=_decode_section_pcm(bytes(book.pool),fixed,bytes(packed),n).copy()
        else:
            geom=flex_trace.Geometry(trace['pool_bytes'],trace['points_per_pattern'],trace['selector_bytes'])
            desc=_bytes(rom,bank,geom.descriptor_size)
            skips=struct.unpack_from(f'<{3*geom.skip_count}H',desc,len(desc)-6*geom.skip_count)
            rows=tuple(skips[i:i+geom.skip_count] for i in range(0,len(skips),geom.skip_count))
            book=flex_trace.Book(geom,_bytes(rom,pool_addr,geom.pool_size),rows)
            packed=_bytes(rom,start,geom.stream_size(n))
            pcm=flex_trace.decode(book,packed,n)
        if book.descriptor(pool_addr)!=_bytes(rom,bank,book.geometry.descriptor_size):
            raise ValueError('Unsupported or inconsistent Trace descriptor.')
    else:
        formats=dict(zip(('global-trace192','global-trace192-transforms','global-trace192-extended',
                          'global-trace192-half-stride'),trace_codec.TRACE_FORMATS,strict=True))
        if codec not in formats:
            raise ValueError('Unknown saved instrument encoding.')
        bits=formats[codec]
        size=trace_codec.HEADER if bits==trace_codec.FORMAT else trace_codec.TRANSFORM_HEADER
        packed=_bytes(rom,bank,size)+_bytes(rom,start,3*((n+trace_codec.BLOCK-1)//trace_codec.BLOCK))
        pcm=trace_codec.decode(packed,n,transformed=bits!=trace_codec.FORMAT,
                               extended=bits==trace_codec.EXTENDED_FORMAT,
                               half_stride=bits==trace_codec.HALF_STRIDE_FORMAT)
    return Prepared(pcm,packed,loop>>16,bits,entry.get('stored_divide',option.divide),book)


def _packets(rom,report,options):
    rows={row['sample']:row for row in report['sample_analysis']}
    return [_sample(rom,sid,rows.get(sid,{}),opt)
            for sid,opt in enumerate([SampleSettings(bits=8),*options])]


def read_cartridge(path,mod,timeline,settings):
    """Read data only. Check file identity, source, playback settings and native duration."""
    path=Path(path)
    rom=path.read_bytes()
    info=json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
    return read_cartridge_bytes(rom,info,mod,timeline,settings)


def read_cartridge_bytes(rom,info,mod,timeline,settings):
    """Verify the same physical payload and manifest for file and in-memory seeds."""
    if settings.cartridge_target not in ('harmony','tracker'):
        raise ValueError('The selected master must contain a Harmony tracker program.')
    expected_tracker_bytes=32768
    if settings.cartridge_target=='tracker':
        from .tracker import rom_budget
        import build_demo
        expected_tracker_bytes=rom_budget(settings)
        if (info.get('tracker_layout')!='cdfjplus-four-voice-v1' or info.get('stella_type')!='CDF'
                or info.get('rom_bytes')!=expected_tracker_bytes
                or hashlib.sha256(rom[:2048]).hexdigest()!=build_demo.DRIVER_HASH):
            raise ValueError('The selected cartridge does not contain the expanded CDFJ+ tracker.')
    if (len(rom)!=expected_tracker_bytes or info['rom_sha256']!=hashlib.sha256(rom).hexdigest()
            or info['source_sha256']!=hashlib.sha256(mod.path.read_bytes()).hexdigest()
            or not seed_settings_match(info.get('settings'),settings) or len(info['samples'])!=len(mod.samples)):
        raise ValueError('The saved ROM must match its report, source MOD and playback settings.')
    options=[SampleSettings(**fields) for fields in info['samples']]
    prepared=_packets(rom,info,options)
    active={voice.sample for _,voices in timeline.ticks for voice in voices if voice.sample}
    for sid,sample in enumerate(prepared):
        # Earlier manifests recorded the UI divisor even when the builder
        # emitted its standard one-point /1 placeholder for an unused slot.
        if sid not in active and sample.bits==4 and sample.packed==b'\x88' and len(sample.pcm)==1:
            prepared[sid]=replace(sample,divide=1)
    if info.get('event_codec_info'):
        from . import event_codec
        from .packed_events import filter_changes
        stream=_bytes(rom,EVENTS,info['event_bytes'])
        embedded=None if stream[:4]==struct.pack('<I',event_codec.MAGIC) else info['event_codec_info']
        events,switches,frames=event_codec.decode(stream,EVENTS,embedded_info=embedded)
        if filter_changes(switches)!=filter_changes(dict(info['filter_events'])):
            raise ValueError('The cartridge filter differs from its report.')
    elif info.get('joint_event_schedule'):
        from .packed_events import filter_changes, read_rewrite
        events,switches,frames=read_rewrite(rom,info)
        if switches != filter_changes(dict(info['filter_events'])):
            raise ValueError('The rewritten cartridge filter differs from its report.')
    else:
        profile=info.get('event_approximation',{}).get('profile')
        events,frames=schedule_voice_events(apply_profile(timeline,profile) if profile else timeline,prepared,settings,
                                          authored_rate=info['output_rate'])
    if frames!=info['frames']:
        raise ValueError('The saved ROM has a different playback duration.')
    result=Result(rom,prepared,events,frames,info,options)
    if info.get('digital_pcm8_sha256'):
        from .dac import volume_dac
        from .z_render import make_renderer
        pcm=volume_dac(settings.dual_volume).pcm8(make_renderer()(result),validate=True)
        if hashlib.sha256(pcm).hexdigest()!=info['digital_pcm8_sha256']:
            raise ValueError('The saved ROM has a different digital audio signature.')
    return result


def verified_master_path(mod):
    """Use the source bytes to locate a retained master even after a MOD is renamed."""
    return exports_directory()/'Verified-Masters'/(hashlib.sha256(mod.path.read_bytes()).hexdigest()+'.bin')


def matching_cartridge(path,mod,timeline,settings,requested):
    """An automatic resume is optional. Explicitly loaded projects report read errors."""
    try:
        info=json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
        if (info.get('encoder_objective')!='zimtohrli-presence' or not seed_settings_match(info.get('settings'),settings)
                or requested not in (info.get('samples'),info.get('encoder_requested_samples'))):
            return None
        return read_cartridge(path,mod,timeline,settings)
    except (OSError,ValueError,TypeError,KeyError,IndexError,struct.error):
        return None


@lru_cache(maxsize=96)
def _pack_streams(sizes,holes):
    """Fill small ROM gaps by subset sum, leaving the largest span for the remainder."""
    if sum(sizes)>sum(b-a for a,b in holes) or not holes:
        return None
    by_capacity=sorted(range(len(holes)),key=lambda i:holes[i][1]-holes[i][0])
    top=by_capacity.pop()
    def subset(items,cap):
        history=[1]
        mask=(1<<(cap+1))-1
        for i in items:
            bits=history[-1]
            history.append((bits|(bits<<sizes[i]))&mask)
        target=history[-1].bit_length()-1
        take=[]
        for j in range(len(items)-1,-1,-1):
            if (history[j]>>target)&1:
                continue
            i=items[j]
            take.append(i)
            target-=sizes[i]
        return take
    for priority in (tuple(range(len(sizes))),tuple(reversed(range(len(sizes))))):
        for bins in (by_capacity,by_capacity[::-1]):
            for order in islice(permutations(bins),128):
                rest=list(priority)
                result=[0]*len(sizes)
                for i in order:
                    start,end=holes[i]
                    take=subset(rest,end-start)
                    for j in take:
                        result[j]=start
                        start+=sizes[j]
                    group=set(take)
                    rest=[j for j in rest if j not in group]
                start,end=holes[top]
                if sum(sizes[j] for j in rest)<=end-start:
                    for j in rest:
                        result[j]=start
                        start+=sizes[j]
                    return tuple(result)
    return None


class FixedSectionLayout:
    """Retain a verified event decoder while refitting its section packets."""

    def __init__(self,result):
        self.base=result
        self.high=(EVENTS+result.report['event_bytes']+3)&~3
        self.regions=[(self.high,len(result.rom))]
        settings=result.report['settings']
        if settings.get('display_mode')=='scope96' and settings.get('mixer_rate')==15734:
            allowed=[(0x800,0xc00),(0xc00+result.report['kernel_bytes'],0x1000),(0x1400,0x17f0),
                     ((0x1800+result.report['arm_bytes']+3)&~3,0x2180),(0x21e0,TABLE),(TABLE+512,EVENTS)]
            if settings.get('dual_volume'):
                allowed.append((0x1020,0x1100))
            # An earlier audited compact builder records the regions it
            # actually used. Keep the intersection with this kernel's map.
            for lo,hi in result.report.get('event_compaction',{}).get('packing',{}).get('hole_ranges',()):
                self.regions.extend((max(a,lo),min(b,hi)) for a,b in allowed if max(a,lo)<min(b,hi))
        self.payloads=[]
        self.protected=[]
        self.descriptors={}
        for sid,sample in enumerate(result.prepared):
            pointer,_,_,word=struct.unpack_from('<4I',result.rom,TABLE+16*sid)
            bank=word&0x3fffffff
            header=0
            if sample.trace_book is not None:
                book=sample.trace_book
                self.descriptors[book]=word
                pool=struct.unpack_from('<I',result.rom,bank)[0]
                self.protected.extend([(bank,bank+book.geometry.descriptor_size),(pool,pool+len(book.pool))])
            elif sample.bits==16 and word!=16:
                header=256
            elif sample.bits in trace_codec.TRACE_FORMATS:
                header=trace_codec.HEADER if sample.bits==trace_codec.FORMAT else trace_codec.TRANSFORM_HEADER
            if header:
                self.protected.append((bank,bank+header))
            self.payloads.append((pointer,header))

    def _relocate(self,prepared):
        """Repack known sample streams above the events. All other live bytes are pinned."""
        base=self.base
        available=np.zeros(32768,dtype=bool)
        available[base.report['used_bytes']:]=True
        for low,high in self.regions[1:]:
            available[low:high]=True
        for (start,head),before in zip(self.payloads,base.prepared):
            stop=start+len(before.packed)-head
            if any(a<=start and stop<=b for a,b in self.regions):
                available[start:stop]=True
        for low,high in self.protected:
            available[low:high]=False
        rom=bytearray(base.rom)
        locations={}
        groups={}
        for sid,((start,header),before,after) in enumerate(zip(self.payloads,base.prepared,prepared)):
            data=after.packed[header:]
            stop=start+len(before.packed)-header
            # Small packets sharing bytes with a pool, descriptor, or the
            # existing kernel-area placement keep their original addresses.
            if not available[start:stop].all():
                if before.packed!=after.packed:
                    return None
                locations[sid]=start
                available[start:stop]=False
            else:
                groups.setdefault(data,[]).append(sid)
        boundaries=np.flatnonzero(np.diff(np.r_[False,available,False]))
        initial_holes=list(zip(boundaries[::2].tolist(),boundaries[1::2].tolist()))
        order=sorted(groups,key=lambda data:(-len(data),data))
        if all(prepared[i].bits<256 for ids in groups.values() for i in ids):
            containers=[]
            aliases={}
            for data in order:
                for j,larger in enumerate(containers):
                    index=larger.find(data)
                    if index>=0:
                        aliases[data]=j,index
                        break
                else:
                    aliases[data]=len(containers),0
                    containers.append(data)
            starts=_pack_streams(tuple(map(len,containers)),tuple(initial_holes))
            if starts is not None:
                for data,start in zip(containers,starts):
                    rom[start:start+len(data)]=data
                for data,ids in groups.items():
                    j,offset=aliases[data]
                    for sid in ids:
                        struct.pack_into('<I',rom,TABLE+16*sid,starts[j]+offset)
                return rom,max(base.report['used_bytes'],max((s+len(d) for s,d in zip(starts,containers)),default=0))
        for tightest in (False,True):
            holes=initial_holes.copy()
            placed=[]
            for data in order:
                ids=groups[data]
                align=2 if any(prepared[i].bits>=256 for i in ids) else 1
                start=None
                for addr,container in placed:
                    index=container.find(data)
                    while index>=0 and (addr+index)%align:
                        index=container.find(data,index+1)
                    if index>=0:
                        start=addr+index
                        break
                if start is None:
                    choices=[]
                    for j,(lo,hi) in enumerate(holes):
                        addr=(lo+align-1)&-align
                        if addr+len(data)<=hi:
                            choices.append((hi-addr if tightest else lo,j,addr))
                    if not choices:
                        break
                    _,j,start=min(choices)
                    lo,hi=holes.pop(j)
                    stop=start+len(data)
                    holes.extend((a,b) for a,b in ((lo,start),(stop,hi)) if a<b)
                    placed.append((start,data))
                for sid in ids:
                    locations[sid]=start
            else:
                for start,data in placed:
                    rom[start:start+len(data)]=data
                for sid,address in locations.items():
                    struct.pack_into('<I',rom,TABLE+16*sid,address)
                return rom,max(base.report['used_bytes'],max((a+len(data) for a,data in placed),default=0))
        return None

    def try_build(self,prepared,options):
        base=self.base
        if base.report['settings'].get('normalize_mod'):
            from .normalization import parameters
            trial = replace(base, prepared=prepared, report=base.report.copy())
            if parameters(trial) != base.report.get('normalization'):
                return None  # this packet edit requires recompiling the mixer constants
        rom=bytearray(base.rom)
        relocate=False
        used=base.report['used_bytes']
        changed_descriptors={}
        for sid,(before,after) in enumerate(zip(base.prepared,prepared,strict=True)):
            if after is before:
                continue
            if ((after.bits,after.divide,after.loop_start,len(after.pcm))!=
                (before.bits,before.divide,before.loop_start,len(before.pcm))):
                return None
            if after.trace_book!=before.trace_book:
                if (not isinstance(after.trace_book,SectionBook) or after.trace_book not in self.descriptors
                        or not isinstance(before.trace_book,SectionBook) or before.trace_book.pool!=after.trace_book.pool):
                    return None
                changed_descriptors[sid]=self.descriptors[after.trace_book]
            if after.packed==before.packed:
                continue
            if not isinstance(after.trace_book,SectionBook):
                return None
            start=struct.unpack_from('<I',rom,TABLE+16*sid)[0]
            stop=start+len(before.packed)
            if (not any(a<=start and stop<=b for a,b in self.regions) or
                    _bytes(base.rom,start,len(before.packed))!=before.packed):
                return None
            if len(after.packed)!=len(before.packed):
                relocate=True
            else:
                rom[start:start+len(after.packed)]=after.packed
        if relocate:
            placed=self._relocate(prepared)
            if placed is None:
                return None
            rom,used=placed
        for sid,word in changed_descriptors.items():
            struct.pack_into('<I',rom,TABLE+16*sid+12,word)
        if rom==base.rom:
            return base if options==base.sample_settings else None
        # Interior aliases are legal in a compact ROM. Decode every pointer from
        # the modified image and require every logical sample to match the proposal.
        rom=bytes(rom)
        try:
            decoded=_packets(rom,base.report,options)
        except (ValueError,struct.error,IndexError):
            return None
        for actual,expected in zip(decoded,prepared,strict=True):
            if (actual.packed!=expected.packed or actual.trace_book!=expected.trace_book or
                    not np.array_equal(actual.pcm,expected.pcm)):
                return None
        report=dict(base.report,rom_sha256=hashlib.sha256(rom).hexdigest(),used_bytes=used,free_bytes=32768-used,
                    samples=[asdict(o) for o in options],sample_packing='Refitted sections in existing event layout')
        if relocate:
            def physical_bytes(blob,packets):
                mask=np.zeros(32768,dtype=bool)
                for low,high in self.protected:
                    mask[low:high]=True
                for sid,((_,head),sample) in enumerate(zip(self.payloads,packets)):
                    at=struct.unpack_from('<I',blob,TABLE+16*sid)[0]
                    mask[at:at+len(sample.packed)-head]=True
                return int(mask.sum()),int(mask[:self.high].sum())
            new,low_new=physical_bytes(rom,prepared)
            old,low_old=physical_bytes(base.rom,base.prepared)
            delta=new-old
            report['sample_bytes']+=delta
            report['alignment_bytes']+=used-base.report['used_bytes']-delta+low_new-low_old
            if report.get('shared_vq'):
                report['shared_vq']=dict(report['shared_vq'],
                                         reclaimed_bytes=report['shared_vq']['reclaimed_bytes']+low_new-low_old)
            info=dict(report['event_compaction'])
            info['packing']={'method':'Relocated sample packets within verified event layout',
                             'end':used,'previous_end':base.report['used_bytes'],'hole_ranges':self.regions[1:]}
            report['event_compaction']=info
        for field in ('digital_pcm8_sha256','song_zimtohrli_distance','song_zimtohrli_dtw_distance',
                      'song_snr_db','song_total_snr_db','song_presence_distance','presence_by_instrument'):
            report.pop(field,None)
        rows=[]
        for row in base.report['sample_analysis']:
            sid=row['sample']
            if prepared[sid].packed!=base.prepared[sid].packed:
                row=dict(row,stored_bytes=len(prepared[sid].packed),
                         stored_rms=float(np.sqrt(np.mean(prepared[sid].pcm.astype(float)**2))))
                row.pop('snr_db',None)
                row.pop('snr_exact',None)
                book=prepared[sid].trace_book
                if isinstance(book,SectionBook):
                    from collections import Counter
                    from .z_encoder import _pages
                    row['codec']='flexible-trace' if book.fixed_points else 'section-trace'
                    row['trace']=dict(row['trace'],section_points=None if book.fixed_points else PAGE,
                                      points_per_pattern=book.fixed_points or None)
                    if book.fixed_points:
                        row['trace'].pop('section_modes',None)
                    else:
                        names=(*map(str,LENGTHS),'pcm4','pcm8')
                        row['trace']['section_modes']=dict(Counter(names[mode] for mode,_ in _pages(prepared[sid])))
            rows.append(row)
        return replace(base,rom=rom,prepared=prepared,sample_settings=options,report=dict(report,sample_analysis=rows))
