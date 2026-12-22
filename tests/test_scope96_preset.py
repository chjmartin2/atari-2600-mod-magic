"""The converter starts in the sprite layout and exports it through normal settings."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import test_fast_audio
from modmagic.convert import Settings, SampleSettings, convert, render_result, save_result
from modmagic.gui import App
from modmagic.presets import scope96


class Scope96PresetTests(unittest.TestCase):
    def test_preset_preserves_audio_and_color_choices(self):
        original = Settings(gain=1.7, filter=False, auto_fit=False, output_dither=True,
                            start=.2, end=1.2, loop=False, event_codec='legacy',
                            theme='Black and White', brightness=2, cycle=False,
                            scope_gain=8, scope_window_ms=10, mixer_rate=7867)
        preset = scope96(original)
        for name in ('gain','filter','auto_fit','output_dither','start','end','loop',
                     'event_codec','theme','brightness','cycle','scope_gain'):
            self.assertEqual(getattr(preset,name),getattr(original,name))
        self.assertEqual(preset.display_mode,'scope96')
        self.assertEqual(preset.mixer_rate,15734)
        self.assertFalse(preset.channel_scopes or preset.spectrum or preset.diagnostic_grid)
        self.assertTrue(preset.master_scope)
        self.assertEqual(preset.scope_window_ms,0)
        self.assertEqual(Settings(**json.loads(json.dumps(asdict(preset)))),preset)
        self.assertEqual(original.mixer_rate,7867)

    def test_gui_default_preset_and_normal_export(self):
        app = App(); app.withdraw()
        self.addCleanup(app.close)
        self.assertEqual(app.settings(),replace(scope96(),auto_fit=False,output_dither=True,normalize_mod=True,
                                                      trace_depth=1,reference_mode='openmpt48'))
        # Compare the kernels with identical instrument data and no sample refitting.
        app.select_rate(1)
        app.reference_mode.set('native8')
        app.options=[SampleSettings(bits=8,gain=.8,locked=True)]
        original_options=[asdict(option) for option in app.options]
        app.display_mode.set('Full display'); app.channel_scopes.set(True)
        app.master_scope.set(False); app.rom_spectrum.set(True)
        app.gain.set(1.3); app.filtered.set(False); app.theme.set('Black and White')
        app.cycle.set(False); app.output_dither.set(False)
        app.apply_scope96()
        settings=app.settings()
        self.assertEqual(settings,scope96(settings))
        self.assertTrue(settings.dual_volume)
        self.assertEqual([asdict(option) for option in app.options],original_options)
        self.assertEqual((settings.gain,settings.filter,settings.theme,settings.cycle,
                          settings.output_dither),(1.3,False,'Black and White',False,False))
        self.assertTrue(app.channel_scopes_check.instate(['disabled']))
        self.assertTrue(app.master_scope_check.instate(['disabled']))
        self.assertIn('96-point mixed scope',app.output_description.get())

        fixture=test_fast_audio.FastAudioTests(); fixture.setUp()
        self.addCleanup(fixture.tearDown)
        mod=fixture.make_module(); timeline=fixture.timeline()
        options=[SampleSettings(bits=8) for _ in mod.samples]
        result=convert(mod,timeline,settings,options)
        app.dual_volume.set(False)
        single=convert(mod,timeline,app.settings(),options)
        control=convert(mod,timeline,replace(app.settings(),display_mode='none'),options)
        np.testing.assert_array_equal(render_result(single),render_result(control))
        np.testing.assert_array_equal(render_result(result,raw_mix=True),render_result(control,raw_mix=True))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'converter.bin'
            save_result(result,path)
            report=json.loads(path.with_suffix('.json').read_text())
            self.assertEqual(len(path.read_bytes()),32768)
            self.assertEqual(report['settings']['display_mode'],'scope96')
            self.assertEqual(report['player_scope_points'],96)
            self.assertEqual(report['audio_output_levels'],31)
            self.assertFalse(report['spectrum'] or report['channel_scopes'])
            self.assertTrue(report['master_scope'])

