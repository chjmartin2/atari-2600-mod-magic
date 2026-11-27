"""Asymmetric 40-column, 48-row playfield on the Encore at one sample per scanline."""
from functools import lru_cache
from build_demo import Kernel
from .themes import THEMES

STACK='Four Stacked Scopes · Encore 15K'
HIRES='Four Hires Stacked Scopes · Encore 15K'
MODES=('Lava Bridges','Gyroscope','Polar Station','Afterimage','Turbine Hall','Dune Runner',
       'Blossom Engine','Signal Buoys','Five Scopes + Spectrum · Encore 15K',STACK+' (playfield)',
       'Spectrum Analyzer · Encore 15K','Channel VU · Encore 15K')

@lru_cache(maxsize=2)
def kernel(encore=True):
    k=Kernel();e,tag,j=k.emit,k.label,k.target
    ram=bytearray()
    def r(*b):ram.extend(b)
    def sync():e(0x85,2)
    def dac(second=False):
        if encore:
            s=2 if second else 0;e(0xa9,s,0x85,25,0xa9,s+1,0x85,26)
        else:e(0xa9,7 if second else 6,0x85,25,0xea,0x24,0x80)
    def call():e(0xa9,255,0x8d,0xf3,0x1f)
    # The first line fetches all six independent bytes and caches them.
    # The second reproduces that row from RIOT while the ARM mixes audio.
    if encore:r(0x8d,0xf3,0x1f)  # P cycle 76; the beam wraps directly into Q.
    else:r(0x85,2)
    r(0xea,0x86,25)
    if encore:r(0xea,0x84,26)
    else:r(0xea,0x24,0x80)
    if not encore:r(0x8d,0xf3,0x1f)
    else:r(0xea,0xea)
    for i in range(3):r(0xa5,0x88+i,0x85,13+i)
    r(0x24,0x80,0xea,0xea,0xea)
    for i in range(3):r(0xa5,0x8b+i,0x85,13+i)
    r(0xea)
    r(0x4c,0,0)
    visible_return=len(ram)-2
    blank_address=0x40a0+len(ram)
    if encore:
        # Stay on the RIOT bus for the rest of P and the first half of Q.
        # The prefetched samples still reach both TIA registers on cycles 5/10.
        r(0x8d,0xf3,0x1f,0x85,2,0xea,0x86,25,0xea,0x84,26)
        r(0xa0,8,0x88,0xd0,0xfd,0x60)
    e(0x78,0xd8,0xa2,255,0x9a,0xa9,255,0x8d,0xf2,0x1f,0xa9,0)
    tag('clear');e(0x95,0,0xca);j(0xd0,'clear')
    e(0xa2,len(ram)-1);tag('copy');e(0xbd,0,0);address=len(k.code)-2
    e(0x95,0xa0,0xca);j(0x10,'copy')
    e(0xa9,0x42,0x29,15,0x85,0x81,0x85,1)
    if encore:e(0xa9,255,0x8d,0xf2,0x1f,0xa9,0,0x8d,0xf1,0x1f,0x8d,0xf1,0x1f,0xa9,0xa7,0x8d,0xf0,0x1f)
    call();e(0xa5,0x80,0x8d,0xf2,0x1f)
    if encore:
        tag('prime');call();e(0xa9,10);j(0xf0,'prime')
    def blank(n,label):
        e(0xa9,64+n,0x29,63)
        if encore:
            e(0x85,0x85);tag(label);sync();dac()
            e(0xa2,2,0xa0,3,0xa9,255,0x20,blank_address&255,blank_address>>8,0xc6,0x85)
        else:
            e(0xaa);tag(label);sync();dac();sync();dac(True);call();e(0xca)
        j(0xd0,label)
    tag('frame');sync();dac();e(0xa6,0x81,0x86,0,0x86,1)
    sync();dac(True);call();sync();dac();sync();dac(True);e(0xa6,0x80,0x86,0);call()
    blank(17,'vblank')
    sync();dac();sync();dac(True);e(0xa6,0x80,0x86,1);call();e(0xa2,96,0x86,0x84)
    tag('draw');sync()
    if encore:dac()
    else:e(0xa9,6,0x85,25)
    e(0xa9,18,0x85,8)
    # Latch left PF1 before its first pixel at x=16. Cache PF0 in the
    # following gap. Both halves retain identical boundaries on P and Q.
    if encore:e(0xa2,12,0x86,13,0xa9,13,0x85,14,0x86,0x88,0x85,0x89)
    else:
        # The original CDF driver fast-fetches LDA only. Its single DAC leaves
        # five spare cycles here, so both PF bytes can be cached immediately.
        for i in range(2):e(0xa9,12+i,0x85,13+i,0x85,0x88+i)
        e(0xea,0x24,0x80)
    for i in range(2,6):e(0xa9,12+i,0x85,13+i%3,0x85,0x88+i)
    if encore:e(0xa2,2,0xa0,3)
    else:e(0xa9,7,0xaa)
    e(0xa9,255,0x4c,0xa0,0x40)
    ram[visible_return:visible_return+2]=(0xf400+len(k.code)).to_bytes(2,'little')
    e(0xc6,0x84);j(0xd0,'draw')
    sync();dac();e(0xa6,0x81,0x86,1)
    sync();dac(True);call();blank(14,'over');j(0x4c,'frame')
    k.code[address:address+2]=(0xf400+len(k.code)).to_bytes(2,'little');e(*ram)
    return bytes(k.finish())

def original_meters(name):
    return name in ('Spectrum Analyzer · Harmony 15K','Channel VU · Harmony 15K')

def preview(recipe,analysis):
    import numpy as np
    from .low_scenes import artwork
    from .visual_render import RGB
    from .audio import FPS
    name=recipe.mode
    mode=(10 if name.startswith('Spectrum') else 11) if original_meters(name) else MODES.index(name)
    theme=recipe.layers[0].theme if recipe.layers else 'Rainbow'
    colors=np.asarray(THEMES[theme])
    field=int(analysis.seconds*FPS)
    channels=np.asarray([analysis.window((c,),21) for c in range(4)])
    samples=channels[:,np.linspace(0,channels.shape[1]-1,40,dtype=int)]
    voices=np.rint(samples*24).astype(int)
    master=np.rint(samples.mean(axis=0)*32).astype(int).clip(-16,15)
    y,x=np.mgrid[:48,:40]
    ink=colors[((field>>3)+(y>>2))%len(colors)].copy()
    pose=(field//4+int(np.abs(master).mean()))&15
    brightest=colors[(colors&14).argmax()]
    mask=np.zeros((48,40),bool)
    if mode<8:
        original=artwork(name)[pose].copy()
        if mode==0:original[14:26]=False
        if mode==2:original[:12]=False
        if mode==5:original[:22]=False
        if mode==7:original[22:]=False
        mask=original[y*32//48,np.minimum(x,39-x)]
        if mode==0:mask|=abs(y-22-master[(x+pose)&31]//2)<=1
        if mode==1 and np.abs(master).max()>6:ink[(y>=20)&(y<=27)]=brightest
        if mode==2:mask|=abs(y-10-master[x]//2)<=1
        if mode==3:
            xx=np.minimum(x,39-x)-19.5;yy=(y-23.5)*.84
            theta=np.rint((np.arctan2(yy,xx)+np.pi)*39/(2*np.pi)).astype(int)
            mask=(np.rint(3*np.hypot(xx,yy)).astype(int)+master[theta]//2-pose)%16<3
        if mode==5:
            mask|=abs(y-12-((voices[0,x]+voices[1,x])//3).clip(-9,9))<=1
            mask|=abs(y-26+((voices[2,x]+voices[3,x])//3).clip(-8,8))<=1
        if mode==6:mask|=abs(np.hypot((19.5-np.minimum(x,39-x))/20,(y+.5)/24-1)-.86)<.041
        if mode==7:mask|=(abs(y-36-master[x]//3)<=1)|(abs(y-43-master[(x+9)&31]//4)<=1)
    if mode in (8,9):
        if mode==8:
            pane=(y>=12)*2+(x>=20)
            v=np.where(y>=24,master[x],voices[pane,2*(x%20)])
            center=np.select([y<12,y<24],[5,17],29)
            tip=center+(v//2).clip(-5,5)
        else:
            pane=np.select([y<9,y<18,y<30,y<39],[0,1,4,2],3)
            center=np.array([4,13,34,43,24])[pane]
            value=np.vstack((voices,master))[pane,x]//2
            radius=np.where(pane==4,5,4)
            tip=center+value.clip(-radius,radius)
            ink[pane==4]=brightest
        mask=(y>=np.minimum(tip,center))&(y<=np.maximum(tip,center))
        if mode==8:
            mask[:24,19:21]=False
    if mode in (8,10,11):
        if mode==11:
            heights=np.abs(channels).max(axis=1)*96
            mask=(x%10>=1)&(x%10<=8)&(48-y<=heights[x//10])
        else:
            height=12 if mode==8 else 48
            heights=analysis.spectrum(tuple(range(4)),32,8)*height
            b=x//5
            band=b if mode==8 else np.where(b<4,6-2*b,2*(b-4)+1)
            mask|=(48-y<=heights[band])&((x%5<4) if mode==8 else ((x%5>=1)&(x%5<=3)))
    pixels=np.where(mask,ink,0).repeat(4,axis=0).repeat(4,axis=1)
    return RGB[pixels>>1],f'{name.split(" · ")[0]} · 40 playfield columns × 48 rows'

def header(name,theme):
    import numpy as np
    from .low_scenes import artwork
    from .encore_arm.classic import column_bit
    mode=MODES.index(name);colors=THEMES[theme]
    def array(n,dt,v):return 'static const '+dt+' '+n+'[]={'+','.join(map(str,np.asarray(v).flatten().tolist()))+'};\n'
    out=f'#define REVIEW_MODE {mode}\n#define REVIEW_COLORS {len(colors)}\n#define REVIEW_WHITE {max(colors,key=lambda c:c&14)}\n'
    out+=array('review_colors','uint8_t',[(colors[i%len(colors)]&240)|max(4,colors[i%len(colors)]&14) for i in range(32)])
    secondary=[c for c in colors if c!=max(colors,key=lambda c:c&14)] or colors
    out+=array('review_secondary','uint8_t',[secondary[i%len(secondary)] for i in range(32)])
    if mode in (8,10,11):
        bands=4 if mode==11 else 8
        masks=[[0]*6 for _ in range(bands)]
        for x in range(40):
            width=40//bands;b=x//width;local=x%width
            if (local<4 if mode==8 else 0<local<width-1):
                index=(6-2*b if b<4 else 2*(b-4)+1) if mode==10 else b
                bit=column_bit(x%20);r=(bit.bit_length()-1)//8
                masks[index][3*(x//20)+r]|=bit>>(8*r)
        out+=array('review_bars','uint8_t',masks)
    if name in MODES[:8]:
        base=artwork(name).copy()
        if name=='Lava Bridges':base[:,14:26]=False
        elif name=='Polar Station':base[:,:12]=False
        elif name=='Afterimage':base[:]=False
        elif name=='Dune Runner':base[:,:22]=False
        elif name=='Signal Buoys':base[:,22:]=False
        elif name=='Blossom Engine':
            y,x=np.mgrid[:32,:20];dist=np.hypot((19.5-x)/20,(y+.5)/16-1)
            base|=abs(dist-.86)<.041
        masks=base.astype(np.uint32)@np.asarray([1<<x for x in range(20)],np.uint32)
        out+=array('review_pose','uint32_t',masks)
    if name=='Afterimage':
        y,x=np.mgrid[:48,:20];xx=x-19.5;yy=(y-23.5)*.84
        out+=array('review_radius','uint8_t',np.rint(np.hypot(xx,yy)*3).astype(int))
        out+=array('review_angle','uint8_t',np.rint((np.arctan2(yy,xx)+np.pi)*39/(2*np.pi)).astype(int))
    return out
