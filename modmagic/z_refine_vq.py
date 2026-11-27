"""Fixed-allocation VQ edits. The ROM still uses the same sixteen shapes and selectors."""
from dataclasses import replace
import numpy as np

from . import sample_codec


def refit_shapes(sample,target):
    """Fit an independent VQ dictionary with all existing selectors held fixed."""
    header=sample.packed[:256]
    selectors=sample.packed[256:]
    old=np.frombuffer(header,np.int8).reshape(16,16).astype(np.float64)
    codes=np.frombuffer(selectors,np.uint8)
    gains=((codes>>4).astype(np.float64)+1)/16
    ids=codes&15
    n=len(target)
    if n!=len(sample.pcm) or n>len(codes)*16:
        return
    blocks=np.pad(np.asarray(target,np.float64),(0,-n%16)).reshape(-1,16)
    valid=np.arange(blocks.size).reshape(blocks.shape)<n
    seen={header}
    def packed(shapes):
        shapes=np.clip(np.rint(shapes),-128,127).astype(np.int8)
        shapes[0]=old[0]  # designated silent shape
        return shapes.tobytes()
    def proposals():
        for label,weights in [('source',np.ones(len(blocks))),
                              ('quiet',1/np.sqrt(256.+np.mean(blocks*blocks,axis=1)))]:
            sums=np.zeros_like(old)
            energy=np.zeros_like(old)
            np.add.at(sums,ids,blocks*valid*(gains*weights)[:,None])
            np.add.at(energy,ids,valid*(gains*gains*weights)[:,None])
            fitted=np.divide(sums,energy,out=old.copy(),where=energy>0)
            for ratio in (.375,.75,1.):
                yield f'{label} shape fit {ratio:g}',old+ratio*(fitted-old)
        for scale in (.75,.875,1.125,1.25):
            yield f'dictionary gain ×{scale:g}',old*scale
        padded=np.pad(old,((0,0),(1,1)),mode='edge')
        smooth=(padded[:,:-2]+2*old+padded[:,2:])*.25
        for amount in (-.375,.375,.75):
            yield f'dictionary detail {amount:g}',old+amount*(old-smooth)
    for label,shapes in proposals():
        bank=packed(shapes)
        if bank not in seen:
            seen.add(bank)
            raw=bank+selectors
            yield label,replace(sample,packed=raw,pcm=sample_codec.decode(raw,n))
