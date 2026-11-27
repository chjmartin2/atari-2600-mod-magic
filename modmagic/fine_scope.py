"""96-column two-field sprite raster. Each data stream supplies six player bytes per row."""
from functools import lru_cache
from build_demo import Kernel
from .themes import THEMES

KINDS=('Fireworks','Five Scopes + Spectrum','Master Scope','Four Stacked Scopes','Spectrum Analyzer','Channel VU')
ROWS=80
SKYLINE=((0,0x08,0x20),(0x20,0x1c,0x30),(0x60,0x3c,0x38),
         (0x60,0x7d,0x7c),(0xf0,0xff,0xff),(0,0x69,0x33))

def scene_names(target,rate):
    prefix=('Harmony' if target=='harmony' else 'Encore')+(' 7K' if rate=='0.5x' else ' 15K')
    return tuple(f'{name} · {prefix}' for name in KINDS)

def kind(name):
    return KINDS.index(name.split(' · ')[0])

def preview(recipe,analysis):
    """Preview the two interleaved fields together, using the Studio's four demo stems."""
    import numpy as np
    from .visual_render import RGB
    mode=kind(recipe.mode)
    mask=np.zeros((ROWS,96),bool)
    def trace(channels,x,width,center,radius):
        signal=analysis.window(channels,14)
        h=np.clip(np.rint(center-radius*2*signal[np.linspace(0,len(signal)-1,width,dtype=int)]),
                  center-radius,center+radius).astype(int)
        for i,y in enumerate(h):
            last=h[max(0,i-1)]
            mask[min(y,last):max(y,last)+1,x+i]=True
    if mode==0:
        amplitude=float(np.abs(analysis.window((0,1,2,3),30)).max())
        angles=np.arange(16)*np.pi/8
        for cluster,(cx,cy) in enumerate(((30,24),(70,42))):
            age=(analysis.seconds*31+cluster*17)%35
            for speed in (.7,1.2):
                for tail in range(3):
                    t=max(0,age-tail)
                    x=np.rint(cx+np.sin(angles)*t*speed).astype(int)
                    y=np.rint(cy+np.cos(angles)*t*speed+t*t/64-amplitude*3).astype(int)
                    ok=(x>=0)&(x<96)&(y>=0)&(y<ROWS)
                    mask[y[ok],x[ok]]=True
    if mode in (1,3):
        for c in range(4):
            trace((c,),48*(c&1) if mode==1 else 0,48 if mode==1 else 96,
                  10+20*((c>>1) if mode==1 else c),9)
    if mode in (1,2):trace((0,1,2,3),0,96,51 if mode==1 else 40,10 if mode==1 else 38)
    if mode in (1,4,5):
        values=(analysis.spectrum((0,1,2,3),32,8) if mode!=5 else
                [np.max(np.abs(analysis.window((c,),24))) for c in range(4)])
        width=96//len(values)
        for i,value in enumerate(values):
            height=min(17 if mode==1 else 79,round(value*(17 if mode==1 else 79)))
            mask[80-height:,i*width+1:(i+1)*width-1]=True
    theme=recipe.layers[0].theme if recipe.layers else 'Rainbow'
    colors=THEMES[theme]
    image=np.zeros((192,160,3),np.uint8)
    for row in range(ROWS):
        color=colors[((ROWS-row)//8 if '7K' in recipe.mode else int(analysis.seconds*7))%len(colors)]
        image[18+row*2,32:128][mask[row]]=RGB[((color&240)|12)>>1]
    if mode==0 and '15K' in recipe.mode:
        from .encore_arm.classic import column_bit
        brightest=max(colors,key=lambda c:c&14)
        for i,(pf0,pf1,pf2) in enumerate(SKYLINE):
            word=pf0|(pf1<<8)|(pf2<<16)
            row=np.tile(np.repeat([bool(word&column_bit(x)) for x in range(20)],4),2)
            image[180+2*i:182+2*i,row]=RGB[brightest>>1]
    return image,'96 horizontal positions · 80 rows · two interleaved sprite fields'

@lru_cache(maxsize=64)
def kernel(encore,half,theme,skyline=False):
    k=Kernel()
    e,tag,j=k.emit,k.label,k.target
    def sync():e(0x85,2)
    def audio(second=False):
        if second and half:return
        ds=(2 if second else 0) if encore else (7 if second else 6)
        e(0xa9,ds,0x85,25)
        if encore:e(0xa9,ds+1,0x85,26)
    def call():e(0xa9,255,0x8d,0xf3,0x1f)
    def pairs(label,n):
        e(0xa2,n);tag(label);sync();audio();sync();audio(True);call();e(0xca);j(0xd0,label)
    # Prefetch one sprite row during the dark scanline. The mapper can then mix
    # audio while the 6507 draws the complete next scanline from its own RIOT RAM.
    ram=bytearray((0xa9,255,0x8d,0xf3,0x1f,0x85,2))
    base=0x98
    def immediate(op):
        ram.extend((op,0));return base+len(ram)-1
    dac_args=[]
    if not half:
        dac_args.append(immediate(0xa9));ram.extend((0x85,25))
        if encore:dac_args.append(immediate(0xa9));ram.extend((0x85,26))
    if half:ram.extend((0xea,0x24,0x80))
    args=[]
    for reg in (27,28,27):args.append(immediate(0xa9));ram.extend((0x85,reg))
    args.extend((immediate(0xa0),immediate(0xa2),immediate(0xa9)))
    ram.extend((0x24,0x80,0xea,0xea))
    ram.extend((0x84,28,0x86,27,0x85,28,0x85,27,0x4c,0,0))
    e(0x78,0xd8,0xa2,255,0x9a,0xa9,0)
    tag('clear');e(0x95,0,0xca);j(0xd0,'clear')
    e(0xa2,len(ram)-1);tag('copy_riot');e(0xbd,0,0);rom_source=len(k.code)-2
    e(0x95,base,0xca);j(0x10,'copy_riot')
    if encore:
        e(0xa9,255,0x8d,0xf2,0x1f,0xa9,0,0x8d,0xf1,0x1f,0x8d,0xf1,0x1f,0xa9,0xa7,0x8d,0xf0,0x1f)
    e(0xa2,6,0x86,4,0x86,5,0xa2,1,0x86,0x25,0x86,0x26,0xa2,2,0x86,1)
    call();e(0xa5,0x80,0x8d,0xf2,0x1f)
    if encore:
        tag('prime');call();e(0xa9,10);j(0xf0,'prime')
    tag('frame')
    sync();audio();e(0xa2,2,0x86,0,0x86,1)
    sync();audio(True);call()
    sync();audio();sync();audio(True);e(0xa6,0x80,0x86,0);call()
    pairs('vblank',16)
    sync();audio()
    # Identical RESP/HMOVE phases to the calibrated 96-point scope.
    e(0xa5,0x83,0x49,0x80,0x85,0x83,0x09,0x10,0x85,0x20,0x49,0x10,0x85,0x21)
    e(*([0xea]*(0 if encore else 3)))
    e(0x85,0x10,0xea,0x85,0x11)
    sync()
    if not half:audio(True)
    if half:e(0xea,0x24,0x80)
    e(0x85,0x2a);call()
    pairs('upper',9)
    sync();audio();e(0xa6,0x80,0x86,1,0xe6,0x84)
    sync();audio(True);call()
    colors=[]
    compact_colors=skyline and not encore
    if compact_colors:e(0xa5,0x84,0x29,63,0xaa)
    else:e(0xa6,0x84)
    e(0xbd,0,0);colors.append(len(k.code)-2)
    e(0x85,6,0x85,7,0xa2,ROWS,0x86,0x85,0xa5,0x83);j(0x10,'first_field');j(0x4c,'second_field')
    for field,stream in enumerate((12,13)):
        tag('first_field' if field==0 else 'second_field')
        e(0xa2,0);dest=len(k.code)-1;e(0x86,base+len(ram)-2,0xa2,0);hi=len(k.code)-1
        e(0x86,base+len(ram)-1)
        tag(f'row{field}');sync();audio()
        e(0xa6,0x80,0x86,27,0x86,28,0x86,27)
        for addr in args:e(0xa9,stream,0x85,addr)
        for i,addr in enumerate(dac_args):e(0xa9,(2+i if encore else 7),0x85,addr)
        e(0x4c,base,0)
        back=0xf400+len(k.code);k.code[dest]=back&255;k.code[hi]=back>>8
        e(0xc6,0x85);j(0xf0,'bottom')
        if half:
            e(0xa6,0x85,0xbd,0,0);colors.append(len(k.code)-2)
            e(0x85,6,0x85,7)
        j(0x4c,f'row{field}')
    tag('bottom')
    sync();audio();e(0xa6,0x80,0x86,27,0x86,28,0x86,27)
    sync();audio(True);call()
    if skyline:
        e(0xa9,max(THEMES[theme],key=lambda c:c&14)|0x40,0x29,max(THEMES[theme],key=lambda c:c&14),0x85,8)
        # The timed bottom border has twelve visible lines. Grow buildings
        # down to a continuous shoreline without entering the particle raster.
        for a,b,c in SKYLINE:
            sync();audio();e(0xa9,a|64,0x29,a,0x85,13,0xa9,b|64,0x29,b,0x85,14,0xa9,c|64,0x29,c,0x85,15)
            sync();audio(True);call()
        e(0xa6,0x80,0x86,13,0x86,14,0x86,15)
    else:pairs('lower',6)
    sync();audio();e(0xa2,2,0x86,1)
    sync();audio(True);call()
    pairs('overscan',14)
    j(0x4c,'frame')
    k.code[rom_source:rom_source+2]=(0xf400+len(k.code)).to_bytes(2,'little')
    e(*ram)
    palette=THEMES[theme]
    for offset in colors:k.code[offset:offset+2]=(0xf400+len(k.code)).to_bytes(2,'little')
    e(*[((palette[(i//8)%len(palette)]&0xf0)|12) for i in range(64 if compact_colors else 256)])
    return bytes(k.finish())
