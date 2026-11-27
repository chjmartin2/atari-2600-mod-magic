"""Averaged master-scope windows, independent of audio playback.

Twenty contiguous buckets span the nearest whole number of DAC samples to
5-25 ms. Q12 reciprocals avoid division in the ARM callback. This RAM replaces
the disabled spectrum workspace and ends before the LED-filter state.
"""
import struct
from .audio import sample_rate
from .arm_player import Ops

RAM=0x40001400  # sum, bucket count, completed buckets, spare, 20 signed averages
VALUES=RAM+16
TABLE=0x2100  # 20 * (count byte, padding byte, reciprocal halfword)
COLUMNS=20


def counts(milliseconds):
    if milliseconds not in range(5,26):raise ValueError('Scope window must be a whole number from 5 to 25 ms.')
    total=round(sample_rate()*milliseconds/1000)
    return [((i+1)*total)//COLUMNS-(i*total)//COLUMNS for i in range(COLUMNS)]


def tables(milliseconds):
    return b''.join(struct.pack('<BBH',n,0,round(4096/n)) for n in counts(milliseconds))


def trace(samples, milliseconds, gain=4):
    """Desktop counterpart of the ARM bucket averages, clamp and slew limit."""
    sizes=counts(milliseconds); offset=0; result=[]
    shift=9-{1:0,2:1,4:2,8:3}[gain]
    for n in sizes:
        mean=(sum(int(x) for x in samples[offset:offset+n])*round(4096/n))>>12
        y=max(66,min(106,86-(mean>>shift)))
        if result:y=max(result[-1]-3,min(result[-1]+3,y))
        result.append(y);offset+=n
    return result


def emit_reset(t):
    o=Ops(t);o.mov(0,0);t.literal(1,RAM)
    for i in range(3):o.st(0,1,i)


def emit_capture(t):
    """Accumulate unquantized mixed r6; preserve r5/r6 and bounded callback cost."""
    o=Ops(t);t.literal(7,RAM);o.ld(4,7,2);o.cmp(4,COLUMNS);t.branch('window_capture_done',2)
    o.ld(0,7);o.plus(0,0,6);o.st(0,7)
    o.ld(1,7,1);o.add(1,1);o.st(1,7,1)
    o.shl(2,4,2);t.literal(3,TABLE);o.plus(3,3,2);o.byte(2,3)
    o.compare(1,2);t.branch('window_capture_done',3)
    t.mem(0x8800,2,3,1);t.alu(0x4340,0,2);t.shift(0x1000,0,0,12)
    o.shl(2,4,2);o.plus(2,7,2);o.st(0,2,4)
    o.add(4,1);o.st(4,7,2);o.mov(0,0);o.st(0,7);o.st(0,7,1)
    t.label('window_capture_done')
