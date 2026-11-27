"""Visual gain must enlarge all five traces without changing mixed audio."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from build_demo import AUDIO, RAM, scope_layout, scope_masks
from modmagic.module import Module, Sample, Voice, Timeline
from modmagic.convert import Settings, SampleSettings, convert, FPS
from verify_demo import Arm


class ScopeGainTests(unittest.TestCase):
    def test_original_demo_masks_stay_unchanged(self):
        # Default remains 1x for the separate embedded-score demo.
        self.assertEqual(scope_masks(), scope_masks(1))
        for base, amplified in zip(scope_layout(), scope_layout(4)):
            self.assertEqual(base[:4], amplified[:4])
            self.assertEqual(base[4] - 2, amplified[4])
            self.assertEqual(base[5:], amplified[5:])
        with self.assertRaises(ValueError):
            scope_masks(3)

    def test_all_five_arm_traces_scale_and_clip_without_audio_change(self):
        self.assertEqual(Settings().scope_gain, 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'scope-fixture.mod'
            path.write_bytes(b'constant signal scope regression')
            blank = Sample('', np.zeros(0, dtype=np.int8), 0, 0, 0, 0)
            for amplitude in (32, 112):
                sample = Sample('constant', np.full(64, amplitude, dtype=np.int8), 64, 0, 0, 64)
                mod = Module(path, 'scope regression', [sample] + [blank] * 30, [0], [])
                timeline = Timeline([(0, (Voice(1, 500, 64, 1),) * 4)], [], 3 / FPS, [], [])
                outputs = []
                for gain in (1, 2, 4, 8):
                    result = convert(mod, timeline, Settings(mixer_rate=7867, scope_gain=gain, filter=False),
                                     [SampleSettings() for _ in range(31)])
                    arm = Arm(result.rom)
                    arm.run()
                    audio = []
                    for _ in range(131):
                        arm.run()
                        audio.append(arm.read(AUDIO, 1))
                    outputs.append(audio)
                    pointer = arm.read(0x40000098, 4) >> 16
                    # Constant signals need no slew. Test the rendered pixels, not
                    # merely the scaling table: the master and four voices all move.
                    for offset, bit, voice, center, _, radius, first in scope_layout():
                        if not first:
                            continue
                        contribution = amplitude * 16 * (4 if voice == 0 else 1)
                        denominator = 512 if voice == 0 else 256
                        target = max(center - radius, center - contribution * gain // denominator)
                        pixels = [y for y in range(center - radius, center + radius + 1)
                                  if arm.read(RAM + pointer + offset + y, 1) & bit]
                        self.assertEqual(pixels, [target], (amplitude, gain, voice))
                for audio in outputs[1:]:
                    self.assertEqual(audio, outputs[0], 'Scope gain changed the sound')


if __name__ == '__main__':
    unittest.main()
