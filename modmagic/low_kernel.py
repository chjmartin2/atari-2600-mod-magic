"""6507 NTSC playfield sequencer shared by the two lower-rate audio transports."""
from functools import lru_cache
from build_demo import Kernel
import numpy as np
from .low_scenes import SCENES, artwork, foreground_colors
from .encore_arm.classic import column_bit

@lru_cache(maxsize=96)
def kernel(name,theme):
    target,rate=SCENES[name]
    encore=target=='encore-arm'
    half=rate=='0.5x'
    from .low_scenes import FINE
    from . import review_playfield as review
    if name in review.MODES:return review.kernel()
    if review.original_meters(name):return review.kernel(False)
    if name in FINE:
        from .fine_scope import kernel as sprite_kernel
        return sprite_kernel(encore,half,theme,skyline=not half and name.startswith('Fireworks'))
    rows=48 if half else 32
    k=Kernel()
    e,tag,jump=k.emit,k.label,k.target
    references=[]
    zero=0x80
    phase,shade,peak,clock=0x81,0x82,0x83,0x84
    pointers=(0x90,0x92,0x94)
    def lookup(label):
        e(0xbd,0,0)
        references.append((len(k.code)-2,label))
    def call(): e(0xa9,255,0x8d,0xf3,0x1f)
    def start(line):
        # WSYNC first. Issue the DAC writes at the same horizontal position on every audio line.
        e(0x85,2)
        if not half or not line%2:
            e(0xa9,0 if encore else 6,0x85,25)
            if encore: e(0xa9,1,0x85,26)
    def finish(line):
        if encore or not half or line%2: call()
    def blank(name,count):
        e(0xa2,count//2)
        tag(name)
        for parity in (0,1):
            start(parity)
            finish(parity)
        e(0xca)
        jump(0xd0,name)
    e(0x78,0xd8,0xa2,0xff,0x9a,0xa9,0)
    tag('clear')
    e(0x95,0,0xca)
    jump(0xd0,'clear')
    if encore:
        e(0xa9,255,0x8d,0xf2,0x1f,0xa9,0,0x8d,0xf1,0x1f,0x8d,0xf1,0x1f,0xa9,0xa7,0x8d,0xf0,0x1f)
    e(0xa2,1,0x86,10,0xa2,2,0x86,1)
    call()
    e(0xa5,zero,0x8d,0xf2,0x1f)
    if encore:
        tag('prime')
        call()
        e(0xa9,10)
        jump(0xf0,'prime')
    tag('field')
    for n in range(12):
        start(n)
        if n==0: e(0xa2,2,0x86,0,0x86,1)
        if n==3: e(0xa6,zero,0x86,0)
        if n==4:
            # Peak is measured at many equally spaced points down the picture.
            e(0xa5,phase,0x18,0x65,peak,0x69,4,0x85,phase,0x4a,0x4a,0x4a,0x4a,0xaa)
        if 5<=n<=10:
            plane=(n-5)//2
            lookup(f'ptr{n-5}')
            e(0x85,pointers[plane]+(n-5)%2)
        if n==11:
            e(0xe6,clock,0xa5,clock,0x4a,0x4a,0x85,shade,0xa2,0,0x86,peak,0xa0,0)
        finish(n)
    blank('vertical_blank',26)
    start(0); finish(0)
    start(1); e(0xa6,zero,0x86,1); finish(1)
    tag('row')
    # Split playfield, palette and envelope work across separate scanlines of each artwork row.
    for n in range(192//rows):
        start(n)
        if n==0:
            for reg,ptr in enumerate(pointers,13): e(0xb1,ptr,0x85,reg)
        if n==1:
            if half:
                # $F100 and $F200 are two background phases, $F300 is the specular highlight.
                e(0x98,0x18,0x65,clock,0xaa,0x86,0x85,0xbd,0,0xf1,0x85,9)
                e(0xbd,0,0xf3)
            else:
                e(0x98,0x18,0x65,shade,0x29,63,0xaa)
                lookup('foreground')
            e(0x85,8)
        if n==2:
            # The accumulator still carries the actual DAC nibble from start().
            e(0xaa)
            lookup('level')
            e(0xc5,peak)
            jump(0x90,'keep_peak')
            e(0x85,peak)
            tag('keep_peak')
        if half and n==3:
            e(0x98,0x18,0x65,shade,0x29,63,0xaa)
            lookup('foreground')
            e(0x85,8,0xa6,0x85,0xbd,0,0xf2,0x85,9)
        finish(n)
    e(0xc8,0xc0,rows)
    jump(0xf0,'done')
    jump(0x4c,'row')
    tag('done')
    start(0)
    e(0xa2,2,0x86,1,0xa6,zero,0x86,9,0x86,13,0x86,14,0x86,15)
    finish(0)
    start(1)
    finish(1)
    blank('overscan',28)
    jump(0x4c,'field')
    words=artwork(name).astype(np.uint32)@np.array([column_bit(i) for i in range(20)],np.uint32)
    for plane in range(3):
        tag(f'plane{plane}')
        k.code.extend(((words>>(plane*8))&255).astype(np.uint8).tobytes())
    for plane,ptr in enumerate(pointers):
        base=k.labels[f'plane{plane}']
        for byte in (0,1):
            tag(f'ptr{2*plane+byte}')
            e(*[((base+i*rows)>>(8*byte))&255 for i in range(16)])
    tag('foreground'); e(*foreground_colors(theme))
    tag('level'); e(*[min(24,abs(v-8)*3) for v in range(16)])
    for off,label in references:
        k.code[off:off+2]=k.labels[label].to_bytes(2,'little')
    result=bytes(k.finish())
    if len(result)>0xbf0: raise ValueError('Raster artwork exceeds the cartridge kernel window.')
    return result
