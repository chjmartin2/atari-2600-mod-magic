"""Execute the Thumb queue and check the two ordered TIA writes at every line."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from build_demo import INCREMENTS, POINTERS
from modmagic.audio import FPS, sample_rate
from modmagic.convert import SampleSettings, Settings, convert, render_result
from modmagic.kernel_scope96 import callback_limits
from modmagic.mixer_fast import RAM, SOLID_AUDIO, VISUAL
from modmagic.module import Module, Sample, Timeline, Voice
from validation.verify_fast import TrackedArm


class DualVolumeArmTests(unittest.TestCase):
    def test_section_cache_fallback_at_scope_graphics_boundary(self):
        from modmagic import mixer_fast
        player=SimpleNamespace(section_trace=True)
        for size,expected_flags in ((0x980,[True]),(0x984,[True,False])):
            with self.subTest(size=size):
                def emit(*args,section_cache,**kwargs):
                    return bytes(size if section_cache else size-108)
                with patch.object(mixer_fast,'_mixer',side_effect=emit) as assembler:
                    code=mixer_fast.mixer(player,display_mode='scope96',dual_volume=True)
                self.assertEqual([c.kwargs['section_cache'] for c in assembler.call_args_list],expected_flags)
                self.assertEqual(player.section_cache_enabled,len(expected_flags)==1)
                self.assertLessEqual(len(code),0x980)
        with patch.object(mixer_fast,'_mixer',side_effect=ValueError('unrelated layout error')) as assembler:
            with self.assertRaisesRegex(ValueError,'unrelated layout error'):
                mixer_fast.mixer(player,display_mode='scope96',dual_volume=True)
            self.assertEqual(assembler.call_count,1)

    def test_emitted_pair_matches_signed_mix_and_feedback_across_wraps(self):
        values=np.r_[np.arange(-128,128, dtype=np.int16),1,-1,127,-128,1,-1,0].astype(np.int8)
        sample=Sample('all levels',values,64,0,0,len(values))
        empty=Sample('',np.zeros(0,np.int8),0,0,0,0)
        voice=Voice(1,sample_rate(),64,1)
        timeline=Timeline([(0.,(voice,)*4)],[],2/FPS,[],[])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'levels.mod'
            path.write_bytes(b'dual-volume ARM verification')
            mod=Module(path,'all levels',[sample]+[empty]*30,[0],[])
            for dither in (False,True):
                with self.subTest(dither=dither):
                    settings=Settings(display_mode='scope96',channel_scopes=False,spectrum=False,
                                      output_dither=dither,dual_volume=True,filter=False,gain=2)
                    result=convert(mod,timeline,settings,[SampleSettings(bits=8) for _ in mod.samples])
                    raw=render_result(result,raw_mix=True)
                    self.assertGreater(raw.max(),14*512)
                    self.assertLess(raw.min(),-16*512)
                    arm=TrackedArm(result.rom,result.report['arm_bytes'])
                    arm.ram[:]=b'\xa5'*len(arm.ram)
                    arm.run()
                    levels=set()
                    carry=256 if dither else 0
                    limits=callback_limits()
                    for pos,source in enumerate(np.r_[0,np.tile(raw,3)]):
                        adjusted=int(source)+carry
                        code=max(0,min(30,(adjusted//512)+16))
                        if dither and pos: carry=adjusted%512
                        levels.add(code)
                        a=POINTERS+6*4
                        pointer=arm.read(a,4)
                        first=RAM+(pointer>>16)
                        self.assertEqual(arm.read(INCREMENTS+6*4,4),256)
                        self.assertGreaterEqual(first,SOLID_AUDIO)
                        self.assertLess(first,SOLID_AUDIO+511)
                        self.assertEqual(first%2,0)
                        self.assertEqual((arm.read(first,1),arm.read(first+1,1)),(code//2,(code+1)//2),pos)
                        arm.write(a,pointer+2*(1<<16),4)
                        if limits[pos%262]:
                            arm.run()
                            self.assertGreaterEqual(arm.read(VISUAL+32,4),1)
                            self.assertLessEqual(arm.read(VISUAL+32,4),96)
                    self.assertEqual(levels,set(range(31)))
