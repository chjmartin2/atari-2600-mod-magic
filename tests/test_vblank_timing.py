import hashlib
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from modmagic.event_detail import PROFILES, apply_profile
from modmagic.module import Timeline, Voice, read_mod, sequence
from modmagic.presets import scope96
from modmagic.song_snr import SongReference


class VBlankTimingTests(unittest.TestCase):
    path = Path(__file__).resolve().parents[1] / 'examples/Popular/Klisje Paa Klisje - Walkman.mod'

    def test_verified_source_traverses_all_orders_and_renders_the_native_reference(self):
        song = read_mod(self.path)
        timeline = sequence(song)
        self.assertTrue(song.vblank_timing)
        self.assertEqual([row[1:] for row in timeline.rows[:2]], [(0, 0, 0), (0, 0, 1)])
        self.assertAlmostEqual(timeline.rows[1][0], .22)
        self.assertEqual(timeline.rows[-1][1:], (92, 60, 63))
        self.assertEqual(len(timeline.ticks), 31879)
        self.assertAlmostEqual(timeline.duration, 637.58)  # libopenmpt's single traversal
        values = SongReference(song, timeline, scope96()).full_mix_values.astype(np.int8)
        self.assertEqual(len(values), round(timeline.duration * 315_000_000 / (88 * 228 * 262)) * 262)
        self.assertEqual(hashlib.sha256(values[:4096]).hexdigest(),
                         '2e52abc45934291a9c9085d2a80933bbf4be9de5a24a5442af29b3e578538383')
        self.assertEqual(hashlib.sha256(values[-4096:]).hexdigest(),
                         '58dec8de8de3cc70de73eafcf1b22b6f8185fe046b78d375631c2920ae2fdbaa')

    def test_source_identity_explicit_limit_and_legacy_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / 'renamed.mod'
            data = bytearray(self.path.read_bytes())
            copy.write_bytes(data)
            self.assertTrue(read_mod(copy).vblank_timing)
            data[20] ^= 1  # Change only a sample name. File and song titles stay identical.
            copy.write_bytes(data)
            self.assertFalse(read_mod(copy).vblank_timing)
        original = read_mod(self.path)
        short = sequence(original, max_seconds=1)
        self.assertTrue(any('capped' in message for message in short.warnings))
        legacy = sequence(replace(original, vblank_timing=False))
        self.assertTrue(any('600' in message for message in legacy.warnings))

    def test_control_profiles_preserve_every_onset_offset_and_gate_edge(self):
        source = [Voice(1, 4000, 32, 1), Voice(1, 4200, 20, 1), Voice(1, 4150, 0, 1),
                  Voice(1, 4321, 1, 1), Voice(2, 8123, 17, 2, 256), Voice(2, 8400, 7, 2)]
        timeline = Timeline([(i / 50, (v,) * 4) for i, v in enumerate(source)],
                            [(0., 0, 0, 0), (.06, 0, 0, 1)], .12, [], [])
        for profile in PROFILES:
            with self.subTest(profile=profile):
                result = apply_profile(timeline, profile)
                actual = [voices[0] for _, voices in result.ticks]
                self.assertEqual([t for t, _ in result.ticks], [t for t, _ in timeline.ticks])
                self.assertEqual([(v.sample, v.trigger, v.offset, bool(v.volume)) for v in source],
                                 [(v.sample, v.trigger, v.offset, bool(v.volume)) for v in actual])
                self.assertEqual([actual[i] for i in (0, 4)], [source[i] for i in (0, 4)])
                self.assertEqual(result.duration, timeline.duration)


if __name__ == '__main__':
    unittest.main()
