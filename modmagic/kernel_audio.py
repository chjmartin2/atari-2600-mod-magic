"""Early-CALLFN scanline kernels with repeated 20-column scopes or blank video.

These schedules preserve all 262 DAC writes. Timing limits include total extra
CALLFN stall, not merely the Thumb routine's zero-wait instruction estimate.
"""
from build_demo import Kernel
from .kernel_fast import model_timing


def assemble(simple=False):
    k=Kernel(); e=k.emit; label=k.label; branch=k.target
    def load(value): e(0xa9,value)
    def store(reg): e(0x85,reg)
    def sync(): store(2)
    def audio(): load(6); store(0x19)
    def arm(name):
        label(name+'_arm'); load(255); e(0x8d,0xf3,0x1f)
    def loop(name,count,visible=False):
        e(0xa2,count); label(name); sync(); audio()
        if visible and simple:
            # All three registers are ready before visible pixels begin.
            # CTRLPF=0 repeats these 20 columns in the right half.
            for stream,reg in ((0,13),(1,14),(2,15),(7,8)):
                load(stream); store(reg)
        arm(name); e(0xca); branch(0xd0,name)

    e(0x78,0xd8,0xa2,0xff,0x9a,0xa9,0)
    label('clear'); e(0x95,0,0xca); branch(0xd0,'clear')
    load(8); store(0x19); arm('initialize')
    e(0xa5,0x80,0x8d,0xf2,0x1f)
    label('frame')
    sync(); audio(); e(0xa2,2,0x86,1,0x86,0); arm('sync0')
    sync(); audio(); arm('sync1')
    sync(); audio(); arm('sync2')
    sync(); audio(); e(0xa5,0x80,0xa2,0,0x86,0); arm('sync3')
    loop('vblank',36)
    e(0xa5,0x80); store(1)
    loop('visible',192,True)
    sync(); audio(); e(0xa2,2,0x86,1); arm('overscan0')
    loop('overscan',29); branch(0x4c,'frame')
    return bytes(k.finish()),dict(k.labels)


def kernel(simple=False): return assemble(simple)[0]


def verify_timing(latency=0,simple=False):
    events=model_timing(latency,assembler=lambda:assemble(simple))
    starts=[c for c,r,v,_ in events if r==0 and v==2]
    ends=[c for c,r,v,_ in events if r==0 and v==0 and c>starts[0]]
    audio=[c for c,r,_,_ in events if r==0x19][1:]
    assert set(b-a for a,b in zip(audio,audio[1:]))=={76},'Nonuniform DAC writes'
    assert set(c%76 for c in audio)=={5},'DAC phase'
    assert set(b-a for a,b in zip(starts,starts[1:]))=={262*76},'Frame length'
    assert all(b-a==3*76 for a,b in zip(starts,ends)),'VSYNC length'
    first,second=starts[:2]
    frame=[ev for ev in events if first-8<=ev[0]<second-8]
    assert sum(r==0x19 for _,r,_,_ in frame)==262
    assert sum(r==0x1ff3 for _,r,_,_ in frame)==262
    if simple:
        pf=[(c%76,r,v) for c,r,v,_ in frame if r in (13,14,15)]
        assert pf==[(phase,reg,stream) for _ in range(192)
                    for phase,reg,stream in ((10,13,0),(15,14,1),(20,15,2))]
    return dict(scanlines=262,audio_writes=262,callback_count=262,dac_interval_cycles=76,
                kernel_bytes=len(kernel(simple)),display='simple' if simple else 'none')


def uniform_limit(simple=False):
    for delay in range(76):
        try: verify_timing(delay,simple)
        except AssertionError: return delay-1
    raise AssertionError('No deadline found')


def callback_limits(simple=False, *, stacked=False):
    """Modeled bounds, including every frame-transition call."""
    if stacked:
        # Sync lines, vertical blank, picture and overscan respectively.
        return (53, 61, 61, 51) + (49,) * 36 + (36,) * 192 + (54,) * 30
    return (36 if simple else 49,)*262
