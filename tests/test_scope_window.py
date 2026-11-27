"""Window duration, signed averaging, buffer swaps and unchanged emitted audio."""
from dataclasses import replace
import unittest
import numpy as np
import test_fast_audio
from modmagic.convert import Settings,SampleSettings,convert,render_result
from modmagic.presets import single_scope
from modmagic.mixer_fast import STATE,BUFFER_STRIDE,RAM
from modmagic.scope_window import counts,trace,VALUES,RAM as WINDOW_RAM
from verify_demo import Arm


def signed(value):return value-(1<<32) if value&(1<<31) else value


class ScopeWindowTests(unittest.TestCase):
    def setUp(self):
        self.fixture=test_fast_audio.FastAudioTests();self.fixture.setUp()
        self.mod=self.fixture.make_module()
    def tearDown(self):self.fixture.tearDown()

    def test_exact_capture_buckets_and_swap_deadlines(self):
        for ms,total in ((5,78),(10,157),(17,267),(20,314),(25,392)):
            sizes=counts(ms);self.assertEqual(sum(sizes),total);self.assertEqual(len(sizes),20)
            result=convert(self.mod,self.fixture.timeline(),replace(single_scope(),scope_window_ms=ms),
                           [SampleSettings(bits=8) for _ in self.mod.samples])
            arm=Arm(result.rom);arm.ram[:]=b'\xa5'*8192;arm.run()
            reference=render_result(result);history=[];swaps=[];last=arm.read(STATE+8,4)
            # Enough cycles to cross song restart and many display refreshes.
            for i in range(len(reference)+524):
                arm.run()
                self.assertEqual((arm.read(result.report['audio_address'],1)-8)*3500,int(reference[i%len(reference)]))
                pos=i%524
                if pos==0:history=[]
                if pos<total:
                    history.append(sum(signed(arm.read(STATE+4*(7+4*c),4)) for c in range(4)))
                if pos==total-1:
                    self.assertEqual(arm.read(WINDOW_RAM+8,4),20)
                    offset=0
                    for column,n in enumerate(sizes):
                        expected=(sum(history[offset:offset+n])*round(4096/n))>>12
                        self.assertEqual(signed(arm.read(VALUES+4*column,4)),expected)
                        offset+=n
                current=arm.read(STATE+8,4)
                if current!=last:
                    swaps.append(i+1);last=current
                    self.assertEqual(arm.read(WINDOW_RAM+8,4),0)
                    front=BUFFER_STRIDE-current
                    self.assertTrue(any(arm.read(RAM+front+j,1) for j in range(576)))
            self.assertTrue(swaps);self.assertTrue(all(p%524==0 for p in swaps))

    def test_filtered_mixed_codecs_match_audio_reference(self):
        timeline=replace(self.fixture.timeline(),filter_events=[(0,True),(.08,False),(.12,True)])
        options=[SampleSettings(bits=8) for _ in self.mod.samples]
        options[0]=SampleSettings(bits=8,codec='vq16')
        options[1]=SampleSettings(bits=8,codec='native',quality_db=6)
        for ms in (5,10,20,25):
            result=convert(self.mod,timeline,replace(single_scope(),scope_window_ms=ms),options)
            self.fixture.run_audio(result,15734)
            self.assertLessEqual(result.report['arm_bytes'],2048)

    def test_unsupported_window_layouts_are_rejected(self):
        for change in (dict(scope_window_ms=4),dict(scope_window_ms=26),dict(scope_window_ms=10.5),dict(channel_scopes=True),dict(display_mode='full'),
                       dict(mixer_rate=7867),dict(spectrum=True),dict(visual_fps=60),dict(diagnostic_grid=True)):
            settings=replace(single_scope(),scope_window_ms=10)
            with self.assertRaises(ValueError):
                convert(self.mod,self.fixture.timeline(),replace(settings,**change),
                        [SampleSettings(bits=8) for _ in self.mod.samples])

    def test_raw_preview_matches_dac_and_displayed_pixels(self):
        for ms in (5,10,17,20,25):
            result=convert(self.mod,self.fixture.timeline(),replace(single_scope(),scope_window_ms=ms),
                           [SampleSettings(bits=8) for _ in self.mod.samples])
            raw=render_result(result,raw_mix=True)
            np.testing.assert_array_equal((np.clip((raw>>10)+8,0,15)-8)*3500,render_result(result))
            arm=Arm(result.rom);arm.run()
            for _ in range(524):arm.run()
            front=BUFFER_STRIDE-arm.read(STATE+8,4)
            from modmagic.mixer_fast import scope_layout
            ys=trace(raw,ms);previous=ys[0]
            for (offset,bit,*_),y in zip(scope_layout(4,False,True,True),ys):
                actual=[row for row in range(192) if arm.read(RAM+front+offset+row,1)&bit]
                self.assertEqual(actual,list(range(min(previous,y),max(previous,y)+1)))
                previous=y


if __name__=='__main__':unittest.main()
