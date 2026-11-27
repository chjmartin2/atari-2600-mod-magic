"""Research-only serializations for PCM patches and variable-size Trace pages.

These have independent decoders and exact byte counts, but no cartridge decoder
yet. They must never be passed to the regular BIN exporter as playable codecs.
"""
from dataclasses import dataclass
import struct
import numpy as np
from modmagic.flex_trace import Book, Geometry, read_codes, decode_blocks

PAGE=768
MODES=(48,96,128,192,256,384,'pcm4','pcm8')


def pcm_bytes(values,bits):
    values=np.asarray(values,np.int16)
    if bits==8:return values.astype(np.int8).tobytes()
    q=np.clip(np.rint(values/16)+8,0,15).astype(np.uint8)
    q=np.pad(q,(0,-len(q)%2),constant_values=8)
    return (q[::2]|q[1::2]<<4).tobytes()


def pcm_decode(data,count,bits):
    if bits==8:return np.frombuffer(data,np.int8,count=count).astype(np.int16)
    raw=np.frombuffer(data,np.uint8)
    return ((np.stack((raw&15,raw>>4),axis=1).ravel()[:count].astype(np.int16)-8)*16)


def pack_patches(base_payload,patches):
    """Header + seven-byte indexed records + unchanged base stream + literals."""
    top=6+7*len(patches)+len(base_payload);records=[];payload=bytearray(base_payload)
    for start,bits,values in patches:
        raw=pcm_bytes(values,bits)
        records.append(struct.pack('<HHHB',start,len(values),top,bits))
        top+=len(raw);payload.extend(raw)
    if top>65535:raise ValueError('Patch stream exceeds 16-bit relative pointers.')
    return b'RP'+struct.pack('<HH',len(patches),len(base_payload))+b''.join(records)+payload


def decode_patches(data,base_pcm):
    if data[:2]!=b'RP':raise ValueError('Bad patch header')
    count,base_bytes=struct.unpack_from('<HH',data,2)
    output=base_pcm.copy();end=0
    for i in range(count):
        start,n,offset,bits=struct.unpack_from('<HHHB',data,6+7*i)
        if bits not in (4,8) or start<end or start+n>len(output):raise ValueError('Invalid or overlapping patch')
        if offset<6+7*count+base_bytes:raise ValueError('Patch points into metadata or selectors')
        output[start:start+n]=pcm_decode(data[offset:],n,bits);end=start+n
    return output


def pack_pages(modes,payloads):
    """Two bytes/page: three mode bits and thirteen relative payload-offset bits."""
    if len(modes)!=len(payloads):raise ValueError('Page count mismatch')
    offset=0;directory=[]
    for mode,raw in zip(modes,payloads):
        if not 0<=mode<8 or offset>=8192:raise ValueError('Page pointer exceeds 13 bits')
        directory.append((mode<<13)|offset);offset+=len(raw)
    if offset>8192:raise ValueError('Per-instrument page data exceeds 8 KiB')
    return b'PG'+struct.pack('<H',len(modes))+struct.pack(f'<{len(modes)}H',*directory)+b''.join(payloads)


def decode_pages(data,points,books):
    if data[:2]!=b'PG':raise ValueError('Bad page header')
    count=struct.unpack_from('<H',data,2)[0]
    if count!=(points+PAGE-1)//PAGE:raise ValueError('Incorrect directory length')
    entries=struct.unpack_from(f'<{count}H',data,4);origin=4+2*count;output=[]
    for i,entry in enumerate(entries):
        mode=entry>>13;start=entry&8191;n=min(PAGE,points-i*PAGE)
        end=(entries[i+1]&8191) if i+1<count else len(data)-origin
        if end<start:raise ValueError('Invalid page offset')
        raw=data[origin+start:origin+end];kind=MODES[mode]
        if isinstance(kind,int):
            b=books[kind]
            if len(raw)!=3*((n+kind-1)//kind):raise ValueError('Incorrect Trace page length')
            values=decode_blocks(b,read_codes(b.geometry,raw)).ravel()[:n]
        else:values=pcm_decode(raw,n,int(kind[3:]))
        output.append(values)
    return np.concatenate(output).astype(np.int16)
