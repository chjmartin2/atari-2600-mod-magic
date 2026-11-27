"""Asymmetric 40-column playfield with four DAC samples per scanline pair."""
from functools import lru_cache
import numpy as np
from modmagic.encore_arm.classic import column_bit
from . import spectrum

TITLE_FIRST_ROW=3
RULE_ROWS=(13,15)
TITLE_RASTER_START=46  # Nine 12-scanline glyph rows straddle screen center.

# The signed sample is measured in physical scanlines; reserve one row at
# the band edge to give both polarities the same fifteen-line excursion.
GRID_HEIGHT=tuple(16-max(-15,min(15,v)) for v in range(-16,17))
GRID_STOPS=(0,2,4,6, 4,6,8,10, 8,10,12,2)

def scope_inks(colors,phase):
    return [colors[(phase+stop*len(colors)//14)%len(colors)] for stop in GRID_STOPS]

@lru_cache(maxsize=16)
def assemble(background, title):
    base=0xf400
    rom=bytearray()
    ram=bytearray()
    emit=lambda *b:rom.extend(b)
    mem=lambda *b:ram.extend(b)
    address=lambda n:(n&255,n>>8)
    operands={}
    ink_operands={}
    right0_register={}
    heads=[]
    tail_jumps=[]
    # Reserve two mailbox bytes at the end of RIOT. Jumps into RIOT use
    # its $4000 mirror: the high operand cannot be mistaken for a CDF stream.
    qmid, pfirst=0xfe,0xff
    for parity in range(2):
        heads.append(128+len(ram))
        mem(0x8d,0xf3,0x1f)
        if title:
            mem(0xea,0xea,0xea)
        else:
            # Six cycles, exactly the length of the three title NOPs.
            ink_operands[parity]=128+len(ram)+1
            mem(0xa9,0,0x8d,8,0)
        mem(0x86,25,0x84,26)
        for b in (0,1,2):
            operands[parity,b]=128+len(ram)+1
            mem(0xa9,0,0x85,13+b)
        mem(0xa5,qmid,0x4a,0xaa,0x69,0)
        operands[parity,3]=128+len(ram)+1
        right0_register[parity]=128+len(ram)+3
        mem(0xa0,0,0x8c,13,0)  # absolute store aligns both midpoint DACs
        operands[parity,4]=128+len(ram)+1
        mem(0xa0,0,0x86,25,0x85,26,0x84,14)
        operands[parity,5]=128+len(ram)+1
        mem(0xa9,0,0x85,15)
        mem(0xa5,operands[parity,0],0x85,13,0xa4,operands[parity,1])
        if parity==1 and not title:
            mem(0x24,0x80)  # Three cycles, then fall through to the shared tail.
        else:
            tail_jumps.append(len(ram)+1)
            mem(0x4c,0,0x40)
    tail=128+len(ram)
    for i in tail_jumps:ram[i]=tail
    mem(0xa5,pfirst,0x4a,0xaa,0x69,0,0x84,14,0x86,25,0x85,26,0x4c,0,0xf5)
    assert len(ram)<=qmid-128, len(ram)
    emit(0x78,0xd8,0xa2,0xff,0x9a,0xa9,0xff,0x8d,0xf2,0x1f)
    emit(0xa9,0,0xa2,0x2c,0x95,0x40,0xca,0x10,0xfb)
    emit(0xa9,background,0x85,9,0xa9,2,0x85,1,0xa9,142,0x85,8,0xa2,len(ram)-1)
    copy=len(rom)
    emit(0xbd,0,0,0x95,0x80,0xca,0x10,0xf8)
    emit(0xa9,0,0x8d,0xf1,0x1f,0x8d,0xf1,0x1f,0xa9,0xa7,0x8d,0xf0,0x1f,
         0xa0,0xff,0x8c,0xf3,0x1f,0xa9,0,0x8d,0xf2,0x1f,
         0x8c,0xf3,0x1f,0xa9,10,0xf0,0xf9)
    # After warmup put silence in the first pair and synchronize once.
    # Load literal 8 with fast fetch bypassed (LDA #$48, AND #$0F).
    emit(0xa9,0x48,0x29,15,0xaa,0x85,2,0xea,0xea,0x86,25,0x85,26,0x4c,0,0xf5)
    rom[copy+1:copy+3]=bytes(address(base+len(rom)))
    rom.extend(ram)
    rom.extend(bytes(256-len(rom)))
    emit(0xa9,6,0x85,15,0xa9,4,0x85,qmid,0xa9,5,0x85,pfirst)
    emit(0xa2,0,0xa0,1,0x4c,0,0)
    table=[]; handlers={}
    for p in range(1,262,2):
        q=(p+1)%262
        origin=TITLE_RASTER_START if title and 17<=p<=251 else 40
        height=12 if title else spectrum.ROW_LINES
        rows=16 if title else spectrum.ROWS
        qrow,qphase=divmod(q-origin,height)
        row,phase=divmod(p-origin,height)
        slot=phase//2
        next_row=row+1
        if slot==6:
            stage=136+next_row if 0<=next_row<rows else 128
            dest=ink_operands[next_row%2]
        else:
            stage=next_row*8+(slot//3)*4+slot%3 if 0<=next_row<rows else 128
            dest=operands[next_row%2,slot]
        # Stage one more blank row in overscan to clear the last rule from
        # the odd RIOT head before that head is used in the top border.
        if not -1<=row<=rows:dest=None
        # Drive sync from the first right-half PF slot in the black border.
        override={261:(0,2),37:(1,0),233:(1,2),25:(8,254)}.get(p)
        if title:
            for line,ink in zip(RULE_ROWS,(253,252)):
                first=TITLE_RASTER_START+line*12
                if p==first-5: override=(8,ink)
        # The P261 and Q2 right-PF0 writes fall a scanline apart in parity.
        # Redirect Q2's black-border write to VSYNC for the three-line pulse,
        # then restore the register operand before this program is used again.
        if p in (1,3):
            dest=right0_register[((2-origin)//height)%2]
            stage=128 if p==1 else 129
        head=qrow%2
        source=row*8 if 0<=row<rows else 128
        if title:
            # The adjacent row is blank on both sides of each rule. Show its
            # already-staged triplets after four scanlines, on both halves.
            if qrow in RULE_ROWS and qphase>=4: head^=1
            if row in RULE_ROWS and phase>=4: source=128
        key=(head,dest,override[0] if override else 13)
        if key not in handlers:
            handlers[key]=base+len(rom)
            emit(0xa9,7,0x85,key[2])
            emit(0xa9,8,0x86,25,0x84,26,0x85,14,0xa9,9,0x85,15)
            emit(0xa2,2,0xa0,3,0xa9,11,0x24 if dest is None else 0x85,0x80 if dest is None else dest)
            emit(0xa9,0xff,0x4c,heads[head],0x40)
        table.append((handlers[key],source,stage,override[1] if override else 255))
    return bytes(rom),table

@lru_cache(maxsize=32)
def title_strip(text):
    from .marquee_font import ROWS
    glyphs=[]
    for c in (text.strip().upper() or 'PULSE')[:18]:
        if c in ROWS:
            rows=np.frombuffer(bytes.fromhex(ROWS[c]),np.uint8)
            glyph=(rows[:,None]>>np.arange(6,-1,-1))&1
            glyph=glyph[:,glyph.any(axis=0)]
        else:
            glyph=np.zeros((9,3),np.uint8)
        glyphs.extend((glyph,np.zeros((9,1),np.uint8)))
    letters=np.concatenate(glyphs[:-1],axis=1)
    # One complete title passes through the viewport per loop, even for one letter.
    left=max(0,(40-letters.shape[1])//2)
    return np.pad(letters,((0,0),(left,40-left)))

@lru_cache(maxsize=32)
def title_frames(text):
    strip=title_strip(text)
    return np.stack([strip[:,(np.arange(40)+i)%strip.shape[1]] for i in range(strip.shape[1])])

def assets(design,theme):
    from .classic import BACKGROUNDS
    from .reactive import palette
    bg=BACKGROUNDS[design.background] or 0
    title=design.scene=="Pulse Type"
    header=(f'#define ENCORE_CLASSIC 1\n#define ENCORE_GALLERY 1\n'
            f'#define CLASSIC_BACKGROUND {bg}\n#define CLASSIC_TRACE 142\n')
    size=0
    def array(t,name,values,n):
        nonlocal size
        v=np.asarray(values).flatten()
        size+=n*len(v)
        return 'static const '+t+' '+name+'[]={'+','.join(map(str,v.tolist()))+'};\n'
    bits=np.array([column_bit(x) for x in range(20)])
    colors=palette(theme)
    header+=f'#define WIDE_COLORS {len(colors)}\n#define WIDE_ROTATE {int(design.rotate)}\n'
    if title or design.scene=='Spectrum':
        _,table=assemble(bg,title)
        header+='#define GALLERY_WIDE 1\ntypedef struct {uint16_t pc; uint8_t row,stage,override;} WideSlot;\n'
        header+='static const WideSlot wide_slots[131]={'+','.join('{%d,%d,%d,%d}'%s for s in table)+'};\n'
        size+=6*len(table)
    if title:
        strip=title_strip(design.marquee)
        # Append a viewport for wraparound and a guard byte for the last
        # four-byte read. Each row is stored once, regardless of scroll phase.
        wrapped=np.concatenate((strip,strip[:,:40]),axis=1)
        packed=np.pad(np.packbits(wrapped,axis=1,bitorder='little'),((0,0),(0,1)))
        header+=f'#define WIDE_TITLE {strip.shape[1]}\n#define TITLE_ROWS {strip.shape[0]}\n#define TITLE_STRIDE {packed.shape[1]}\n'
        header+=array('uint8_t','title_strip',packed,1)
        header+=array('uint8_t','title_reverse',[int(f'{i:08b}'[::-1],2) for i in range(256)],1)
        header+=f'#define TITLE_ROW {TITLE_FIRST_ROW}\n#define RULE_ONE {RULE_ROWS[0]}\n#define RULE_TWO {RULE_ROWS[1]}\n'
        title_ink=max(colors,key=lambda c:c&14)
        # Raster override codes 252..254 select the second rule, first rule and title.
        header+=array('uint8_t','title_inks',[(colors[(i+len(colors)//2)%len(colors)],c,title_ink)
                                               for i,c in enumerate(colors)],1)
    elif design.scene=='Spectrum':
        header+=f'#define SPECTRUM_ROWS {spectrum.ROWS}\n#define SPECTRUM_BANDS {len(spectrum.BINS)}\n'
        header+=f'#define SPECTRUM_POWER_SHIFT {spectrum.POWER_SHIFT}\n'
        header+=array('int16_t','spectrum_coef',spectrum.COEFFICIENTS,2)
        header+=array('uint8_t','spectrum_level',spectrum.LEVELS,1)
        header+=array('uint32_t','spectrum_left',[column_bit(l) for l,r in spectrum.COLUMNS],4)
        header+=array('uint32_t','spectrum_right',[column_bit(r-20) for l,r in spectrum.COLUMNS],4)
        header+=array('uint8_t','spectrum_inks',[spectrum.inks(colors,i) for i in range(len(colors))],1)
    else:
        from .gallery_kernel import assemble as assemble_grid
        _,handlers=assemble_grid(bg,False,scope_grid=True)
        header+='#define GALLERY_SCOPE_GRID 1\n'
        header+=f'#define GRID_FILLED {int(design.grid_filled)}\n'
        header+=array('uint16_t','grid_handlers',handlers,2)
        header+=array('uint8_t','grid_height',GRID_HEIGHT,1)
        header+=array('uint8_t','grid_ink',[scope_inks(colors,i) for i in range(len(colors))],1)
        header+='#define STUDIO_PF_CHANNELS 1\n'
        shifts=[(int(bit).bit_length()-1)//8 for bit in bits]
        header+=array('uint8_t','grid_reg',shifts+[3+s for s in shifts],1)
        header+=array('uint8_t','grid_bit',[int(bit)>>(8*s) for bit,s in zip(bits,shifts)]*2,1)
        span=round((design.window_ms or 8)*31.4)
        header+=f'#define WIDE_VOICE_SLOTS {64 if span>31*16 else 32}\n'
        header+=array('uint16_t','wide_offsets',np.rint(np.linspace(0,span,40)).astype(int),2)
        header+=array('uint8_t','voice_offsets',np.rint(np.linspace(0,span/16,20)).astype(int),1)
    return header,size



def preview(recipe,signal,field):

    from ..audio import FPS

    from ..visual_render import RATE, RGB

    from .classic import BACKGROUNDS

    from .reactive import palette

    from .gallery import SCENES

    d=recipe.design

    count=signal.shape[1]

    start=round(field*4*RATE/FPS)

    width=(d.window_ms or 8)*RATE/1000

    colors=palette(recipe.classic_palette)

    entry=(field//5)%len(colors) if d.rotate else 0

    if d.scene=='Spectrum':
        screen=spectrum.preview(signal,field,colors,d.rotate,BACKGROUNDS[d.background] or 0)
        return RGB[screen>>1], SCENES[d.scene][1]+'  •  4-field hold'

    if d.scene=='Pulse Type':

        frames=title_frames(d.marquee)

        bg=BACKGROUNDS[d.background] or 0
        screen=np.full((192,160),bg,dtype=np.uint8)
        first=TITLE_RASTER_START-40+TITLE_FIRST_ROW*12
        glyphs=frames[field%len(frames)].repeat(12,axis=0).repeat(4,axis=1).astype(bool)
        screen[first:first+len(glyphs)][glyphs]=max(colors,key=lambda c:c&14)
        for row,offset in zip(RULE_ROWS,(0,len(colors)//2)):
            first=TITLE_RASTER_START-40+row*12
            screen[first:first+4]=colors[(entry+offset)%len(colors)]
        return RGB[screen>>1], SCENES[d.scene][1]+'  •  40 columns · 4-field hold'

    bg=BACKGROUNDS[d.background] or 0
    pixels=np.full((192,40),bg,dtype=np.uint8)
    inks=scope_inks(colors,entry)

    def plot(columns,pane,values):
        rows=np.clip(32-values,0,63)
        first=64*pane
        palette=np.asarray(inks)[4*pane:4*pane+4]
        if d.grid_filled:
            for x,tip in zip(columns,rows):
                if tip!=32:
                    lo,hi=sorted((tip,32))
                    pixels[first+lo:first+hi+1,x]=palette[np.arange(lo,hi+1)//16]
        else:
            pixels[first+rows,columns]=palette[rows//16]

    idx=(start+np.rint(np.linspace(0,width,20)).astype(int))%count
    for ch,voice in enumerate(signal[:4]):
        v=np.rint(voice[idx]*60).astype(int)
        cols=np.arange(1,20) if ch%2 else np.arange(19)
        plot(cols+20*(ch%2),ch//2,v[cols])

    idx=(start+np.rint(np.linspace(0,width,40)).astype(int))%count
    v=np.rint(signal[:,idx].mean(axis=0)*64).astype(int)
    plot(np.arange(40),2,v)
    screen=pixels.repeat(4,axis=1)
    return RGB[screen>>1], SCENES[d.scene][1]+'  •  40 columns · 1 scanline per step · 4-field hold'

