"""Preset preserves audio choices and optimized scopes avoid unused streams."""
from dataclasses import asdict, replace
import unittest
import numpy as np
import test_fast_audio
from modmagic.convert import Settings,SampleSettings,convert,render_result
from modmagic.presets import single_scope, scope96
from modmagic.gui import App
from modmagic.mixer_fast import RAM,BUFFER_STRIDE
from build_demo import POINTERS,INCREMENTS
from verify_demo import Arm


class SingleScopePresetTests(unittest.TestCase):
    def test_global_stop_pauses_scope_and_reopening_resumes_it(self):
        app=App();app.withdraw()
        self.addCleanup(app.close)
        app.select_rate(1)
        app.apply_single_scope()
        app.scope_demo=np.arange(512,dtype=np.int32)
        app.open_scope_preview()
        view=app.scope_preview
        timer=view.timer
        self.assertTrue(timer)
        app.stop()
        self.assertIsNone(view.timer)
        self.assertNotIn(timer,app.tk.call('after','info'))
        app.open_scope_preview()
        self.assertIs(app.scope_preview,view)
        self.assertTrue(view.timer)
        view.transport.invoke()
        self.assertIsNone(view.timer)
        view.close()

    def test_existing_audio_choices_survive_preset_and_serialization(self):
        original=Settings(gain=1.7,start=.2,end=1.2,auto_fit=False,filter=False,
                          loop=False,event_codec='legacy',mixer_rate=7867)
        preset=single_scope(original)
        for key in ('gain','start','end','auto_fit','filter','loop','event_codec'):
            self.assertEqual(getattr(preset,key),getattr(original,key))
        self.assertEqual(Settings(**asdict(preset)),preset)
        self.assertEqual(original.mixer_rate,7867)
        self.assertEqual(preset.mixer_rate,15734)
        self.assertFalse(preset.channel_scopes or preset.spectrum or preset.diagnostic_grid)
        self.assertTrue(preset.master_scope and preset.cycle)
        self.assertEqual(preset.theme,'Rainbow')
        self.assertEqual(preset.display_mode,'simple')
        self.assertEqual(preset.visual_fps,30)
        # Older project fields keep their original missing-field defaults.
        self.assertEqual(Settings(**{'gain':1}).display_mode,'full')

    def test_gui_defaults_and_preset_button_preserve_instruments(self):
        app=App();app.withdraw()
        try:
            self.assertEqual(app.settings(),replace(scope96(),
                                                   auto_fit=False,output_dither=True,trace_depth=1,normalize_mod=True,
                                                    reference_mode='openmpt48'))
            app.select_rate(1)
            app.options=[SampleSettings(codec='native',bits=8,quality_db=18,gain=.8),SampleSettings(bits=4,divide=3,locked=True)]
            saved=[asdict(o) for o in app.options]
            app.gain.set(1.3);app.filtered.set(False);app.fit.set(False)
            app.start.set(.1);app.end.set(.3)
            app.display_mode.set('Full display');app.channel_scopes.set(True)
            app.master_scope.set(False);app.theme.set('Black and White')
            app.cycle.set(False);app.visual_fps.set(60)
            app.apply_single_scope()
            self.assertEqual([asdict(o) for o in app.options],saved)
            result=app.settings()
            self.assertEqual(result,single_scope(result))
            self.assertEqual((result.gain,result.filter,result.auto_fit,result.start,result.end),(1.3,False,False,.1,.3))
        finally:app.close()

    def test_unused_planes_and_streams_stay_untouched_during_playback(self):
        fixture=test_fast_audio.FastAudioTests();fixture.setUp()
        try:
            mod=fixture.make_module();timeline=fixture.timeline()
            opts=[SampleSettings(bits=8) for _ in range(31)]
            result=convert(mod,timeline,single_scope(),opts)
            control=convert(mod,timeline,Settings(display_mode='none'),opts)
            np.testing.assert_array_equal(render_result(result),render_result(control))
            arm=Arm(result.rom);arm.run()
            unused=[RAM+buffer+576+i for buffer in (0,BUFFER_STRIDE) for i in range(576)]
            for address in unused:arm.write(address,0xa5,1)
            for stream in (3,4,5):
                arm.write(POINTERS+4*stream,0x12345678,4)
                arm.write(INCREMENTS+4*stream,0x12345678,4)
            for _ in range(262*8):arm.run()
            self.assertTrue(all(arm.read(address,1)==0xa5 for address in unused))
            for stream in (3,4,5):
                self.assertEqual(arm.read(POINTERS+4*stream,4),0x12345678)
                self.assertEqual(arm.read(INCREMENTS+4*stream,4),0x12345678)
        finally:fixture.tearDown()


if __name__=='__main__':unittest.main()
