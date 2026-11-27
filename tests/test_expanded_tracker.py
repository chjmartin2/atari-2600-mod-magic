"""Execute tracker code fetching live instrument data across the original ROM limit."""
from dataclasses import replace
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from build_demo import POINTERS
from modmagic.arm_player import TABLE
from modmagic.convert import SampleSettings, _build_rom, plan_rom, render_result
from modmagic.kernel_scope96 import callback_limits
from modmagic.mixer_fast import RAM
from modmagic.module import Module, Sample, Timeline, Voice
from modmagic.presets import scope96
from modmagic.tracker import expand_seed, rom_budget
from modmagic.z_cartridge import read_cartridge_bytes
from verify_demo import Arm


def expanded_fixture(path, cap):
    """Play a high-address tone, then reference each distinct filler packet."""
    high=cap*1024-14000
    filler=[]
    rng=np.random.default_rng(73)
    while high:
        n=min(60000,high)
        filler.append(Sample('filler',rng.integers(-32,33,n,dtype=np.int8),64,0,n,n))
        high-=n
    tone=np.rint(np.sin(2*np.pi*np.arange(32)/32)*110).astype(np.int8)
    sample=Sample('high tone',tone,64,0,0,len(tone))
    other=Sample('',np.zeros(0,dtype=np.int8),0,0,0,0)
    modules=filler+[sample]+[other]*(30-len(filler))
    mod=Module(path,'High address tracker',modules,[0],[])
    lead=Voice(len(filler)+1,440*len(tone),64,1)
    silent=Voice()
    backing=Voice(1,2000,8,1)
    ticks=[(0.,(lead,backing,silent,silent))]
    for idx in range(len(filler)):
        ticks.append((5.+idx*.05,(Voice(idx+1,3000,8,1),silent,silent,silent)))
    timeline=Timeline(ticks,[],6.,[],[])
    cfg=replace(scope96(),cartridge_target='tracker',size_kib=cap,auto_fit=False,filter=False)
    opts=[SampleSettings(bits=8) for _ in mod.samples]
    plan=plan_rom(mod,timeline,cfg,opts)
    result=_build_rom(mod,timeline,cfg,plan)
    pointer,=struct.unpack_from('<I',result.rom,TABLE+16*(len(filler)+1))
    return mod,timeline,cfg,result,pointer


class ExpandedTrackerTests(unittest.TestCase):
    def test_high_rom_instrument_drives_real_thumb_output(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'address.mod'
            path.write_bytes(b'tracker sample address regression')
            for cap in (64,100,512):
                with self.subTest(cap=cap):
                    mod,timeline,cfg,result,pointer=expanded_fixture(path,cap)
                    self.assertGreater(pointer,(cap-8)*1024)
                    self.assertEqual(len(result.rom),cap*1024)
                    saved=read_cartridge_bytes(result.rom,result.report,mod,timeline,cfg)
                    preview=render_result(saved)
                    arm=Arm(result.rom)
                    arm.run()
                    audio_pointer=POINTERS+6*4
                    limits=callback_limits()
                    codes=set()
                    for pos,expected in enumerate(np.r_[0,preview[:524]]):
                        stream=arm.read(audio_pointer,4)
                        address=RAM+(stream>>16)
                        a,b=arm.read(address,1),arm.read(address+1,1)
                        codes.add(a+b)
                        self.assertEqual((a+b-16)*1750,int(expected))
                        arm.write(audio_pointer,stream+(2<<16),4)
                        if limits[pos%262]: arm.run()
                    self.assertGreater(len(codes),4)
                    altered=bytearray(result.rom)
                    altered[pointer:pointer+32]=bytes(32)
                    changed=dict(result.report,rom_sha256=hashlib.sha256(altered).hexdigest())
                    muted=read_cartridge_bytes(bytes(altered),changed,mod,timeline,cfg)
                    self.assertLess(np.abs(render_result(muted)[:524]).max(),np.abs(preview[:524]).max()/3)

    def test_expansion_preserves_verified_addresses_and_rejects_wrong_playback(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'address.mod'
            path.write_bytes(b'tracker seed')
            mod,timeline,cfg,result,_=expanded_fixture(path,32)
            new=replace(cfg,size_kib=64)
            expanded=expand_seed(result,new)
            self.assertEqual(expanded.rom[:len(result.rom)],result.rom)
            read_cartridge_bytes(expanded.rom,expanded.report,mod,timeline,new)
            with self.assertRaises(ValueError): expand_seed(result,replace(new,gain=1.5))
            with self.assertRaises(ValueError): rom_budget(replace(new,size_kib=513))
