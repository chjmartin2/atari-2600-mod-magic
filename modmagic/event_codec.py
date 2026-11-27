"""Lossless channel dictionaries, exact tracker-clock folding, and bounded LZ.

The expanded frame event schedule is the authority. Clock folding is accepted
only after checking every tick and event against that schedule. Otherwise the
same codec uses video frames as its time unit. Four independent bounded LZ
histories permit streaming on original Harmony without a song-sized RAM buffer.
"""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import struct
from .audio import FPS, FRAME_CLOCK
from .led_filter import schedule
from .progress import report

TAG=0x40000000
MAGIC=0x33435645  # EVC3
HEADER=136
WINDOW=128
RAM=0x40001490
CONTEXT=156  # seven words followed by 128 history bytes


@lru_cache(maxsize=128)
def compress(data, window=WINDOW):
    """Optimal literal/match parsing for a bounded LZ history.

    00..7f: 1..128 literal bytes; 80..ff: 3..130 copied bytes,
    followed by distance-1. Overlapping copies are intentional and bounded.
    """
    if window not in (32, 128, 256):
        raise ValueError('Event history must be 32, 128 or 256 bytes.')
    n=len(data); matches=[(0,0)]*n; prior=defaultdict(list)
    for i in range(n-2):
        key=data[i:i+3]; best=distance=0
        for j in reversed(prior[key]):
            if i-j>window: break
            size=3
            while size<min(130,n-i) and data[j+size]==data[i+size]:size+=1
            if size>best:best,distance=size,i-j
            if best==min(130,n-i):break
        matches[i]=(best,distance);prior[key].append(i)
    cost=[0]*(n+1); choices=[None]*n
    for i in range(n-1,-1,-1):
        size=min(range(1,min(128,n-i)+1),key=lambda k:1+k+cost[i+k])
        cost[i]=1+size+cost[i+size];choices[i]=(size,0)
        longest,distance=matches[i]
        if longest>=3:
            size=min(range(3,longest+1),key=lambda k:cost[i+k])
            if 2+cost[i+size]<cost[i]:cost[i]=2+cost[i+size];choices[i]=(size,distance)
    out=bytearray();i=0
    while i<n:
        size,distance=choices[i]
        if distance:out.extend((128+size-3,distance-1))
        else:out.append(size-1);out.extend(data[i:i+size])
        i+=size
    assert len(out)==cost[0]
    return bytes(out)


def decompress(data, window=WINDOW):
    out=bytearray();i=0
    while i<len(data):
        code=data[i];i+=1
        if code<128:
            count=code+1
            if i+count>len(data):raise ValueError('Truncated event literals')
            out.extend(data[i:i+count]);i+=count
        else:
            if i==len(data):raise ValueError('Truncated event match')
            distance=data[i]+1;i+=1
            if distance>window or distance>len(out):raise ValueError('Invalid event match distance')
            for _ in range((code&127)+3):out.append(out[-distance])
    return bytes(out)


def clock(timeline,settings,ordered,frames):
    fallback=(1,1,frames,{fr:fr for fr,_ in ordered})
    if settings.start or settings.end or len(timeline.ticks)<2:return fallback
    ticks=timeline.ticks; delta=ticks[1][0]-ticks[0][0]
    if ticks[0][0]!=0 or not delta>0:return fallback
    ratio=Fraction(delta).limit_denominator(1000000) * FRAME_CLOCK
    num,den=ratio.numerator,ratio.denominator
    if not den<=num<=8*den or num+8*den>=2**32:return fallback
    mapping={}
    for i,(tm,_) in enumerate(ticks):
        fr=round(tm*FPS)
        if abs(tm-i*delta)>1e-7 or (i*num+den//2)//den!=fr:return fallback
        mapping[fr]=i
    if (len(ticks)*num+den//2)//den!=frames:return fallback
    if any(fr not in mapping for fr,_ in ordered):return fallback
    return num,den,len(ticks),mapping


def encode(ordered,frames,timeline,settings,base,progress=None,*,window=WINDOW,verified_clock=None):
    report(progress,None,'Finding repeated song events')
    num,den,units,mapping=verified_clock or clock(timeline,settings,ordered,frames)
    pitches=sorted({r[3] for _,changes in ordered for r in changes.values()})
    pitch_ids={v:i for i,v in enumerate(pitches)}
    modes=[];mode_ids={};tracks=[];waits=[];wait_ids={}
    def intern(table,ids,item):
        if item not in ids:ids[item]=len(table);table.append(item)
        return ids[item]
    for channel in range(4):
        report(progress,channel/4,f'Building voice {channel+1}/4 dictionary')
        updates=[(mapping[fr],changes[channel]) for fr,changes in ordered if channel in changes]
        records=[];record_ids={};ids=[]
        if not updates or updates[0][0]!=0:return None
        for i,(at,(sid,gain,trigger,pitch,phase)) in enumerate(updates):
            duration=(updates[i+1][0] if i+1<len(updates) else units)-at
            if not 1<=duration<=65535:return None
            offset=phase>>16 if trigger else 0
            if trigger and phase&65535:raise ValueError('Fractional event offset')
            mode=sid|(gain<<5)|(trigger<<12)|(offset<<13)
            mid=intern(modes,mode_ids,mode);wid=intern(waits,wait_ids,duration)
            rid=intern(records,record_ids,(pitch_ids[pitch],mid,wid));ids.append(rid)
        tracks.append((records,ids))
    if max(len(pitches),len(modes),len(waits),*(len(r) for r,_ in tracks))>65536:return None
    wide=any(n>256 for n in (len(pitches),len(modes),len(waits)))
    packed20=len(pitches)<=256 and len(modes)<=128 and len(waits)<=32
    pitch_bits,mode_bits=10,8
    packed24=wide and len(pitches)<=1024 and len(modes)<=256 and len(waits)<=64
    if wide and not packed24:
        # Preserve earlier 10:8:6 streams. For wider wait or mode tables,
        # allocate the same three bytes according to the actual table sizes.
        pitch_bits,mode_bits,wait_bits=(max(1,(n-1).bit_length()) for n in
                                        (len(pitches),len(modes),len(waits)))
        packed24=pitch_bits+mode_bits+wait_bits<=24
    pitch_bytes=3 if max(pitches,default=0)<1<<24 else 4
    wide_ids=any(len(r)>256 for r,_ in tracks)
    mode_bytes=4 if any(x>>16 for x in modes) else 2
    data=bytearray(HEADER)
    pitch_address=base+len(data)
    for pitch in pitches:data.extend(pitch.to_bytes(pitch_bytes,'little'))
    while len(data)%mode_bytes:data.append(0)
    mode_address=base+len(data)
    data.extend(struct.pack('<'+('I' if mode_bytes==4 else 'H')*len(modes),*modes))
    wait_address=base+len(data)
    data.extend(struct.pack('<'+'H'*len(waits),*waits))
    descriptors=[]
    for channel,(records,ids) in enumerate(tracks):
        report(progress,channel/4,f'Compressing voice {channel+1}/4 events')
        if wide and len(data)&1:data.append(0)
        record_address=base+len(data)
        if packed20:
            accumulator=bits=0
            for pid,mid,wid in records:
                accumulator|=(pid|(mid<<8)|(wid<<15))<<bits;bits+=20
                while bits>=8:data.append(accumulator&255);accumulator>>=8;bits-=8
            if bits:data.append(accumulator&255)
        elif packed24:
            for pid,mid,wid in records:
                data.extend((pid|(mid<<pitch_bits)|(wid<<(pitch_bits+mode_bits))).to_bytes(3,'little'))
        else:
            for record in records:data.extend(struct.pack('<HHH' if wide else '<BBB',*record))
        raw=struct.pack('<'+('H' if wide_ids else 'B')*len(ids),*ids)
        packed=compress(raw,window)
        root_address=base+len(data);data.extend(packed)
        descriptors.append((root_address,len(packed),record_address,len(records),wait_address,len(waits)))
    if len(data)&1:data.append(0)
    filter_address=base+len(data)
    switches=list(schedule(timeline,settings,frames).items())
    for i,(fr,enabled) in enumerate(switches):
        start=mapping.get(fr,fr)
        end=mapping.get(switches[i+1][0],switches[i+1][0]) if i+1<len(switches) else units
        duration=end-start
        while duration:
            part=min(32767,duration);data.extend(struct.pack('<H',part|(32768 if enabled else 0)));duration-=part
    data.extend(b'\0\0')
    flags=int(wide)|(int(wide_ids)<<1)|(int(mode_bytes==4)<<2)|(int(packed20)<<3)|(int(pitch_bytes==3)<<4)|(int(packed24)<<5)|(int(window==256)<<6)
    if packed24 and (pitch_bits,mode_bits)!=(10,8):
        flags|=(pitch_bits<<8)|(mode_bits<<13)
    struct.pack_into('<10I',data,0,MAGIC,TAG|len(pitches),num,den,units,mode_address,filter_address,flags,pitch_address,len(modes))
    for channel,descriptor in enumerate(descriptors):struct.pack_into('<6I',data,40+24*channel,*descriptor)
    report(progress,1,'Song events compressed')
    return bytes(data)


def information(data,base):
    magic,tag,num,den,units,mode,filters,flags,pitches,modes=struct.unpack_from('<10I',data)
    if magic!=MAGIC or tag&TAG==0:raise ValueError('Invalid EVC3 header')
    window=256 if flags&64 else WINDOW
    return dict(format='channel-lz-v3',pitch_count=tag&0x3fffffff,numerator=num,denominator=den,
                units=units,mode_address=mode,filter_address=filters,wide=bool(flags&1),
                wide_ids=bool(flags&2),mode_bytes=4 if flags&4 else 2,pitch_address=pitches,
                packed20=bool(flags&8),packed24=bool(flags&32),pitch_bytes=3 if flags&16 else 4,
                pitch_bits=(flags>>8)&31 or 10,mode_bits=(flags>>13)&31 or 8,
                mode_count=modes,descriptors=[struct.unpack_from('<6I',data,40+24*c) for c in range(4)],
                ram_bytes=4*(28+window),history_bytes=4*window)


def _phrase_stream(data,base,root,length,info):
    """Expand compact track calls. Each phrase contains ordinary LZ commands."""
    address=info['phrase_address']-base
    entries=struct.unpack_from('<'+'H'*info['phrase_count'],data,address)
    pos=root-base
    end=pos+length
    if not 0<=pos<=end<=len(data):
        raise ValueError('Invalid compact track extent.')
    resume=None
    stream=bytearray()
    while pos<end or resume is not None:
        bound=end if resume is None else len(data)
        if not 0<=pos<bound:
            raise ValueError('Incomplete channel phrase.')
        op=data[pos]
        if op==255:
            if resume is not None or pos+1>=bound or data[pos+1]>=len(entries):
                raise ValueError('Invalid channel phrase call.')
            resume=pos+2
            pos=entries[data[pos+1]]-base
        elif op==254:
            if resume is None:raise ValueError('Unexpected channel phrase return.')
            pos,resume=resume,None
        else:
            size=op+2 if op<128 else 2
            if pos+size>bound:raise ValueError('Incomplete channel phrase command.')
            stream.extend(data[pos:pos+size])
            pos+=size
    return stream


def pitch_table(data,base,info):
    width=2 if 'first_high_pitch' in info else info['pitch_bytes']
    pos=info['pitch_address']-base
    count=info['pitch_count']
    if width not in (2,3,4) or not 0<=pos<=pos+width*count<=len(data):
        raise ValueError('Pitch table extends outside the packed program.')
    first_high=info.get('first_high_pitch',count)
    return [int.from_bytes(data[pos+i*width:pos+(i+1)*width],'little')+
            (65536 if i>=first_high else 0) for i in range(count)]


def decode(data,base,*,embedded_info=None):
    """Independent host decoder returns canonical frame updates and filters."""
    info=embedded_info if embedded_info is not None else information(data,base)
    pitches=pitch_table(data,base,info)
    events={};filters={}
    frame=lambda unit:(unit*info['numerator']+info['denominator']//2)//info['denominator']
    for channel,(root,length,records,nrecords,waits,nwaits) in enumerate(info['descriptors']):
        source=(_phrase_stream(data,base,root,length,info) if 'phrase_address' in info
                else data[root-base:root-base+length])
        raw=decompress(source,info['history_bytes']//4);width=2 if info['wide_ids'] else 1
        if len(raw)%width:raise ValueError('Incomplete record ID')
        ids=struct.unpack('<'+('H' if width==2 else 'B')*(len(raw)//width),raw)
        unit=0
        for rid in ids:
            if rid>=nrecords:raise ValueError('Record ID outside table')
            if info['packed20']:
                pos=records-base+rid*20//8
                value=int.from_bytes(data[pos:pos+3],'little')>>(4*(rid&1))
                pid,mid,wid=value&255,(value>>8)&127,(value>>15)&31
            elif info['packed24']:
                pos=records-base+rid*3
                value=int.from_bytes(data[pos:pos+3],'little')
                pb,mb=info['pitch_bits'],info['mode_bits']
                pid,mid,wid=value&((1<<pb)-1),(value>>pb)&((1<<mb)-1),value>>(pb+mb)
            else:
                stride=6 if info['wide'] else 3
                pid,mid,wid=struct.unpack_from('<HHH' if info['wide'] else '<BBB',data,records-base+rid*stride)
            if pid>=info['pitch_count'] or mid>=info['mode_count'] or wid>=nwaits:raise ValueError('Invalid dictionary index')
            pitch=pitches[pid]
            mode=struct.unpack_from('<I' if info['mode_bytes']==4 else '<H',data,info['mode_address']-base+mid*info['mode_bytes'])[0]
            wait=struct.unpack_from('<H',data,waits-base+wid*2)[0]
            if wait==0:raise ValueError('Zero event duration')
            events.setdefault(frame(unit),{})[channel]=(mode&31,(mode>>5)&127,(mode>>12)&1,pitch,(mode>>13)<<16)
            unit+=wait
        if unit!=info['units']:raise ValueError('Channel does not cover full song')
    pos=info['filter_address']-base;unit=0
    while True:
        word=struct.unpack_from('<H',data,pos)[0];pos+=2
        if not word:break
        filters[frame(unit)]=bool(word&32768);unit+=word&32767
    if unit!=info['units']:raise ValueError('Filter does not cover full song')
    return sorted(events.items()),filters,frame(info['units'])
