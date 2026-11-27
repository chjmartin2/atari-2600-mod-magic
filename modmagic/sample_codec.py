"""Random-access gain/shape vector quantization for the Harmony ARM mixer.

VQ16: 16 signed-byte shapes of 16 points (256 bytes), followed by one byte
per block. Low nibble selects a shape; high nibble encodes gain 1..16.
Decode is (shape * gain) >> 4, including arithmetic rounding of negatives.
Shape zero is silence. No SRAM, history, floating point, or block decode is
needed by the cartridge. Training is deterministic and happens on the PC.
"""
from functools import lru_cache
import numpy as np

FORMAT = 16
BLOCK = 16
HEADER = 256


def decode(data, length):
    if len(data) != HEADER + (length + 15)//16:
        raise ValueError('Invalid VQ16 payload length')
    shapes=np.frombuffer(data[:HEADER],dtype=np.int8).astype(np.int16).reshape(16,16)
    codes=np.frombuffer(data[HEADER:],dtype=np.uint8)
    points=(shapes[codes & 15] * ((codes >> 4).astype(np.int16)+1)[:,None]) >> 4
    return points.ravel()[:length].copy()


@lru_cache(maxsize=96)
def encode(source):
    """Return actual packed bytes; source is signed 8-bit PCM, not a filename."""
    pcm=np.frombuffer(source,dtype=np.int8).astype(np.float64)
    if not len(pcm): raise ValueError('Cannot encode an empty sample')
    blocks=np.pad(pcm,(0,(-len(pcm))%16)).reshape(-1,16)
    peak=np.max(np.abs(blocks),axis=1)
    gains=np.clip(np.ceil(peak/8),1,16).astype(np.int16)
    normalized=blocks*16/gains[:,None]
    # Attack blocks receive extra importance; sustained blocks still contribute
    # individually, so long sustains are represented rather than truncated.
    weights=np.ones(len(blocks)); weights[:min(16,len(blocks))]=4
    shapes=np.zeros((16,16))
    distance=np.sum(normalized**2,axis=1)
    for k in range(1,16):
        index=int(np.argmax(distance*weights))
        shapes[k]=normalized[index]
        distance=np.minimum(distance,np.sum((normalized-shapes[k])**2,axis=1))
    for iteration in range(12):
        # Training distances have only 16 dictionary columns.
        distances=(normalized**2).sum(1)[:,None]+(shapes**2).sum(1)-2*normalized@shapes.T
        ids=distances.argmin(1)
        updated=shapes.copy()
        for k in range(1,16):
            mask=ids==k
            if mask.any(): updated[k]=np.average(normalized[mask],axis=0,weights=weights[mask])
        if np.max(np.abs(updated-shapes))<.05: break
        shapes=updated
    shapes=np.clip(np.rint(shapes),-128,127).astype(np.int16)
    # Choose shape AND gain against the exact integer decoder, not normalized
    # training error. This also gives silence an exact representation.
    candidates=(shapes[None,:,:]*np.arange(1,17)[:,None,None]) >> 4
    candidates=candidates.reshape(256,16).astype(np.float64)
    ids=np.empty(len(blocks),dtype=np.uint8)
    energies=np.sum(candidates*candidates,axis=1)
    for start in range(0,len(blocks),256):
        part=blocks[start:start+256]
        distances=energies[None,:]-2*part@candidates.T
        ids[start:start+len(part)]=distances.argmin(1)
    return shapes.astype(np.int8).tobytes()+ids.tobytes()


@lru_cache(maxsize=96)
def encode_weighted(source,weight_bytes):
    """Same on-cartridge format, trained only on points read audibly in song.

Each point's weight sums squared tracker gain over all its DAC reads. Unheard
points have zero weight, but are retained in the timeline and block indexing.
"""
    pcm=np.frombuffer(source,dtype=np.int8).astype(float)
    weights=np.frombuffer(weight_bytes,dtype='<f4').astype(float)
    if len(weights)!=len(pcm) or not len(pcm) or np.any(weights<0) or not np.all(np.isfinite(weights)):
        raise ValueError('Invalid VQ playback weights.')
    padding=(-len(pcm))%16
    blocks=np.pad(pcm,(0,padding)).reshape(-1,16)
    w=np.pad(weights,(0,padding)).reshape(-1,16)
    if not w.any():return bytes(256+len(blocks))
    w/=w.max()
    peak=np.max(np.where(w>0,np.abs(blocks),0),axis=1)
    gains=np.clip(np.ceil(peak/8),1,16)
    normalized=np.where(w>0,blocks*16/gains[:,None],0)
    shapes=np.zeros((16,16));distance=np.sum(w*normalized**2,axis=1)
    for k in range(1,16):
        index=int(np.argmax(distance));shapes[k]=normalized[index]
        distance=np.minimum(distance,np.sum(w*(normalized-shapes[k])**2,axis=1))
    for _ in range(12):
        distances=(w*normalized**2).sum(1)[:,None]+w@(shapes**2).T-2*(w*normalized)@shapes.T
        ids=distances.argmin(1);updated=shapes.copy()
        for k in range(1,16):
            mask=ids==k;den=w[mask].sum(0)
            updated[k]=np.divide((w[mask]*normalized[mask]).sum(0),den,out=np.zeros(16),where=den>0)
        if np.max(np.abs(updated-shapes))<.05:break
        shapes=updated
    shapes=np.clip(np.rint(shapes),-128,127).astype(np.int16)
    candidates=((shapes[None,:,:]*np.arange(1,17)[:,None,None])>>4).reshape(256,16).astype(float)
    ids=np.empty(len(blocks),dtype=np.uint8)
    for start in range(0,len(blocks),256):
        part=blocks[start:start+256];weight=w[start:start+256]
        distances=weight@(candidates*candidates).T-2*(weight*part)@candidates.T
        ids[start:start+len(part)]=distances.argmin(1)
    return shapes.astype(np.int8).tobytes()+ids.tobytes()
