from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np

from modmagic.convert import Settings, SampleSettings, convert, render_result
from modmagic.module import read_mod, sequence
from modmagic.presets import scope96
from modmagic.dac import volume_dac
from modmagic.z_render import make_renderer


class NormalizationTests(unittest.TestCase):
    def test_fitted_song_uses_full_dac_range_in_both_renderers(self):
        mod = read_mod(Path(__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod')
        timeline = sequence(mod)
        for settings in (Settings(mixer_rate=7867), scope96(), replace(scope96(),output_dither=True)):
            with self.subTest(rate=settings.mixer_rate, dither=settings.output_dither):
                settings = replace(settings, end=.5, gain=.3, normalize_mod=True)
                result = convert(mod, timeline, settings, [SampleSettings() for _ in mod.samples])
                grid = volume_dac(settings.dual_volume)
                pcm = render_result(result)
                self.assertEqual((int(pcm.min()),int(pcm.max())),
                                 (grid.minimum*grid.preview_step, grid.maximum*grid.preview_step))
                np.testing.assert_array_equal(make_renderer()(result), pcm)

    def test_silence_stays_silent(self):
        mod = read_mod(Path(__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod')
        result = convert(mod, sequence(mod), replace(scope96(),end=.2,normalize_mod=True),
                         [SampleSettings(mute=True) for _ in mod.samples])
        self.assertIsNone(result.report['normalization'])
        self.assertFalse(np.any(make_renderer()(result)))
