from dataclasses import asdict, replace
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.convert import Prepared, Result, Settings, render_result
from modmagic import z_render


class RenderTests(unittest.TestCase):
    @staticmethod
    def fixture(dither,led,rate):
        wave=np.tile(np.array([127,127,-128,-128,78,-41],np.int16),53)
        def sample(values,loop):
            return Prepared(values,values.astype(np.int8).tobytes(),loop,8,1)
        sm=[sample(np.zeros(1,np.int16),1),sample(wave,25),sample(wave[::-1],len(wave))]
        events=[(0,{c:(1,64,1,46031+c*270,0) for c in range(4)}),
                (3,{0:(2,64,1,131077,21<<16),1:(1,0,0,83342,0)}),
                (6,{0:(2,16,0,0,0),1:(1,16,1,133654,(len(wave)-2)<<16)}),
                (10,{c:(1,64,1,65536,0) for c in range(4)})]
        settings=Settings(output_dither=dither,mixer_rate=rate)
        report=dict(samples_per_frame=262 if rate==15734 else 131,settings=asdict(settings),
                    led_filter=led,filter_events=[(0,False),(2,True),(11,False),(15,True),(17,False)])
        return Result(bytes(32768),sm,events,20,report,[]),settings

    @unittest.skipUnless(z_render._library(),'Optional native mixer is unavailable')
    def test_complete_native_wave_matches_portable_preview_and_clip_count(self):
        renderer=z_render._NativeRenderer(z_render._library())
        for rate in (7867,15734):
            for dither in (True,False):
                for led in (True,False):
                    for dual in ((False,True) if rate==15734 else (False,)):
                        with self.subTest(dither=dither,led=led,rate=rate,dual=dual):
                            result,settings=self.fixture(dither,led,rate)
                            result.report['settings']['dual_volume']=dual
                            control=replace(result,report=result.report.copy())
                            np.testing.assert_array_equal(renderer(result),render_result(control))
                            self.assertEqual(result.report['clipped_output_percent'],control.report['clipped_output_percent'])
                            self.assertGreater(control.report['clipped_output_percent'],0)
                            np.testing.assert_array_equal(renderer.raw(result),render_result(control,raw_mix=True))
                            np.testing.assert_array_equal(renderer.pcm8(result),
                                z_render.volume_dac(dual).pcm8(render_result(control),validate=True))

    @unittest.skipUnless(z_render._library(),'Optional native mixer is unavailable')
    def test_changed_events_and_sample_geometry_rebuild_the_schedule(self):
        result,settings=self.fixture(True,True,15734)
        render=z_render.make_renderer()
        render(result)
        result.events[0][1][1]=(2,63,1,75211,17<<16)
        result.prepared[1]=replace(result.prepared[1],loop_start=0,pcm=result.prepared[1].pcm[:-71])
        np.testing.assert_array_equal(render(result),render_result(result))

    def test_missing_native_library_uses_portable_preview(self):
        with patch.object(z_render,'_library',return_value=None):
            self.assertIs(z_render.make_renderer(),render_result)

    @unittest.skipUnless(z_render._library(),'Optional native mixer is unavailable')
    def test_absent_pcm8_accelerator_retains_both_volume_modes(self):
        with patch.object(z_render,'_pcm8_kernel',return_value=None):
            for dual in (True,False):
                sample,_=self.fixture(True,True,15734)
                sample.report['settings']['dual_volume']=dual
                np.testing.assert_array_equal(z_render.make_renderer()(sample),render_result(sample))


if __name__=='__main__':
    unittest.main()
