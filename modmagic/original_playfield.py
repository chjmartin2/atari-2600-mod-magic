"""Compact, music-driven 20-column designs for the 32 KiB original Harmony."""
import math

SCENES=('Ribbon Scope','Pulse Diamond','Mountain Echo','Center VU','Dot Parade','Bass Shutters')

def span(scene,x,sample):
    """Inclusive pixel endpoints in a 16-row half-screen, or an empty column."""
    level=sample-16
    amp=min(15,abs(level)*2)
    if scene=='Ribbon Scope':
        y=max(0,min(15,8-level))
        return (min(y,8),max(y,8)) if level else None
    if scene=='Pulse Diamond':
        radius=amp-abs(19-x)
        return (7-radius//2,8+radius//2) if radius>=0 else None
    if scene=='Mountain Echo':
        crest=abs((x%12)-6)
        return (max(0,15-(amp+crest)//2),15) if amp else None
    if scene=='Center VU':
        return (5,10) if (20-x)*15<=amp*20 else None
    if scene=='Dot Parade':
        y=max(0,min(15,round(7.5+4*math.sin(x*math.pi/10)-level*.75)))
        return y,y
    if scene=='Bass Shutters':
        height=(amp+2*(x%5))//3
        if not height or x%5==0:return None
        return (0,min(15,height)) if (x//5)&1 else (max(0,15-height),15)
    raise ValueError('Unknown original Harmony playfield scene')

def tables(scene):
    return bytes(0xf0 if pair is None else pair[0]<<4|pair[1]
                 for x in range(20) for sample in range(32)
                 for pair in (span(scene,x,sample),))

def kernel(padding=None):
    from .encore_arm.kernel import riot_kernel
    return riot_kernel(classic_colors=(0,14),classic_cycle=True,aligned_rows=True,
                       free_padding=padding,reflect=True)

def preview(recipe,analysis):
    import numpy as np
    from .visual_render import RGB
    from .themes import THEMES
    colors=THEMES[recipe.layers[0].theme if recipe.layers else 'Rainbow']
    raw=analysis.window((0,1,2,3),8)
    values=np.clip(16+np.floor(raw[np.linspace(0,len(raw)-1,20,dtype=int)]*16),0,30)
    if recipe.mode in ('Pulse Diamond','Center VU'):values[:]=16+min(15,max(abs(values-16)))
    phase=int(analysis.seconds*4) if recipe.cycle else 0
    image=np.zeros((16,20),dtype='uint8')
    for x,sample in enumerate(values):
        s=span(recipe.mode,x,int(sample))
        if s:
            for y in range(s[0],s[1]+1):image[y,x]=colors[(phase+y*len(colors)//16)%len(colors)]
    return RGB[np.concatenate((image,image[:,::-1]),axis=1).repeat(12,axis=0).repeat(4,axis=1)>>1], '20 reflected playfield columns · 16 rows'
