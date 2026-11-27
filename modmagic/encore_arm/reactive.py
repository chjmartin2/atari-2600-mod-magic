"""Small lookup tables for motion driven by measurements in the cartridge."""
from functools import lru_cache
import numpy as np
from ..themes import THEMES

# Physical scanlines. A TIA foreground ink applies to the entire row.
REGIONS = {
    'Vector Highway': ((10,78),), 'Echo Vault': ((0,192),),
    'Neon Rain': ((146,192),), 'Prism Peaks': ((24,66),),
    'Aurora Scope': ((0,64),(138,192)), 'Reactor Iris': ((0,192),),
    'Peak Console': ((0,192),), 'Checker Grid': ((64,192),),
}
IRIS_FLASH_REGIONS=((0,46),(146,192))
FLAGS = {'Echo Vault':'ECHO','Aurora Scope':'AURORA','Prism Peaks':'PRISM',
         'Reactor Iris':'IRIS','Neon Rain':'RAIN','Zero Crossing':'ZERO',
         'Checker Grid':'CHECKER'}

def palette(theme):
    return THEMES['Green Dream' if theme=='Classic green' else theme]

@lru_cache(maxsize=1)
def puddles():
    y,x=np.mgrid[-3:4,:20]
    frames=[]
    for center in (3,13,8):
        for radius in range(1,9):
            oval=((x-center)/radius)**2+(y/(1+radius/3))**2
            frames.append(abs(oval-1)<.48)
    return np.array(frames).reshape(3,8,7,20)

def assets(scene,theme,array,bits):
    out='#define GALLERY_REACTIVE 1\n'
    if scene in FLAGS: out+=f'#define GALLERY_{FLAGS[scene]} 1\n'
    colors=palette(theme)
    bright=max(colors,key=lambda c:c&14)
    out+=f'#define BEAT_INK {bright}\n'
    regions=REGIONS.get(scene,())
    condition=' || '.join(f'(line-{a}u<{b-a})' for a,b in regions) or '0'
    out+=f'#define CYCLE_LINE(line) ({condition})\n'
    if scene=='Reactor Iris':
        rim=' || '.join(f'(line-{a}u<{b-a})' for a,b in IRIS_FLASH_REGIONS)
        out+=f'#define IRIS_FLASH_LINE(line) ({rim})\n'
    if scene=='Neon Rain':
        out+=array('rain_bits',np.pad(bits,(2,2)),'uint32_t')
        out+=array('pool_words',puddles().astype(np.uint32)@bits,'uint32_t')
    if scene=='Zero Crossing':
        # Bit zero of PF0 selects the reflected right half on meter rows.
        out+=array('bar_length',np.array([1 | sum(map(int,bits[20-round(i*20/16):])) for i in range(17)]),'uint32_t')
    if scene=='Prism Peaks':
        # Split an outward-travelling 20-bit contour into three TIA registers.
        for k in range(3):
            width=min(8,20-8*k)
            out+=array(f'prism_bits{k}',np.array([sum(int(bits[19-8*k-j]) for j in range(width) if key>>j&1)
                       for key in range(1<<width)]),'uint32_t')
    return out

