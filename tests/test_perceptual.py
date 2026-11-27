from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.convert import Settings
from modmagic.module import read_mod, sequence
from modmagic.perceptual import distance_pcm8, score_render
from modmagic.song_snr import SongReference


class PerceptualTests(unittest.TestCase):
    def test_dac_steps_share_original_pcm_scale(self):
        steps = np.arange(-8, 8, dtype=np.int16)
        ref = SimpleNamespace(full_mix_values=steps * 16, rate=15734.26)
        with patch('modmagic.perceptual.distance_pcm8', return_value=0.) as distance:
            self.assertEqual(score_render(ref, steps * 3500), 0.)
        original, candidate, rate = distance.call_args.args
        np.testing.assert_array_equal(candidate, original)
        self.assertEqual(rate, 15734.26)
        with self.assertRaises(ValueError):
            score_render(ref, steps * 3499)

    def test_excerpt_reference_is_a_slice_of_the_continuous_full_mix(self):
        mod = read_mod(Path(__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod')
        timeline = sequence(mod)
        full = SongReference(mod, timeline, Settings())
        for start, end in ((0., .1), (.205, .405), (timeline.duration - .12, 0.)):
            settings = replace(Settings(), start=start, end=end)
            excerpt = SongReference(mod, timeline, settings)
            size = len(excerpt.values)
            offset = min(round(start * full.rate), len(full.values) - size)
            np.testing.assert_array_equal(excerpt.full_mix_values, full.values[offset:offset+size])

    def test_native_scorer_identical_and_different_signals(self):
        rate = 15734.26
        times = np.arange(8000) / rate
        source = (80 * np.sin(2 * np.pi * 440 * times)).astype(np.int8)
        changed = (80 * np.sin(2 * np.pi * 880 * times)).astype(np.int8)
        for warp in (False, True):
            try:
                self_score = distance_pcm8(source, source, rate, time_warp=warp)
            except RuntimeError as error:
                if 'Cannot load' in str(error) and not (Path(__file__).resolve().parents[1] /
                        'native/zimtohrli/zimtohrli.dll').is_file():
                    self.skipTest(str(error))
                raise
            self.assertAlmostEqual(self_score, 0., places=6)
            self.assertGreater(distance_pcm8(source, changed, rate, time_warp=warp), self_score)

    def test_rejects_different_lengths_before_scoring(self):
        with self.assertRaisesRegex(ValueError, 'same duration'):
            distance_pcm8(np.zeros(30, np.int8), np.zeros(29, np.int8), 7867.13)

    def test_export_saves_opt_in_dtw_and_keeps_rom_if_dtw_memory_is_short(self):
        from modmagic.gui import App
        mod = read_mod(Path(__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod')
        app = App()
        self.addCleanup(app.close)
        app.withdraw()
        app.select_rate(1)
        app.reference_mode.set('native8')
        app.loaded((mod, sequence(mod)))
        app.end.set(.25)

        def run_build(description, build, done, **kwargs):
            done(build(lambda *args: None))

        with TemporaryDirectory() as temp, patch('modmagic.gui.ROOT', Path(temp)), patch.object(app, 'work', run_build):
            def exported():
                app.build_rom(standard_z=False)
                self.assertEqual(app.output_path.stat().st_size, 32768)
                return json.loads(app.output_path.with_suffix('.json').read_text())

            report = exported()
            self.assertIsInstance(report['song_zimtohrli_distance'], float)
            self.assertNotIn('song_zimtohrli_dtw_distance', report)
            app.zimtohrli_dtw.set(True)
            report = exported()
            self.assertIsInstance(report['song_zimtohrli_dtw_distance'], float)
            with patch('modmagic.perceptual._dtw_memory_budget', return_value=0):
                report = exported()
            self.assertIsNone(report['song_zimtohrli_dtw_distance'])
            self.assertIsInstance(report['song_zimtohrli_distance'], float)
            self.assertTrue(any('time-warp matrix' in warning for warning in report['warnings']))
