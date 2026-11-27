"""Children's event-budget regression and shared-record decoder boundaries."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from build_demo import AUDIO
from modmagic.arm_player import EVENTS
from modmagic.convert import Settings, SampleSettings, convert, prepare, render_result, FPS
from modmagic.module import Module, Sample, Voice, Timeline, read_mod, sequence
from verify_demo import Arm


def synthetic_module(path):
    path.write_bytes(b'shared event dictionary regression')
    blank = Sample('', np.zeros(0, dtype=np.int8), 0, 0, 0, 0)
    samples = []
    for index in range(4):
        pcm = np.rint(100 * np.sin(np.arange(2048) * 2 * np.pi / (37 + index * 7))).astype(np.int8)
        samples.append(Sample(f'voice {index}', pcm, 64, 0, 128, 2048))
    return Module(path, 'dictionary boundaries', samples + [blank] * 27, [0], [])


def dictionary_packet_stats(rom):
    """Inspect wire coverage; audio correctness is checked by executing the ARM."""
    start, count = struct.unpack_from('<II', rom, EVENTS)
    assert count & 0x80000000
    pos = start
    hits = literals = offsets = 0
    masks = set()
    while rom[pos]:
        wait = rom[pos]
        pos += 1 + (2 if wait == 255 else 0)
        mask = rom[pos]
        masks.add(mask)
        pos += 1
        for channel in range(4):
            if not (mask & (1 << channel)):
                continue
            token = rom[pos]
            pos += 1
            if token != 255:
                hits += 1
            else:
                literals += 1
                offset = bool(rom[pos] & 128)
                offsets += offset
                pos += 4 + (2 if offset else 0)
    return hits, literals, offsets, masks


class ChildrenTests(unittest.TestCase):
    def test_all_integer_divisors_and_hard_sixteen_limit(self):
        pcm = np.rint(100 * np.sin(np.arange(4096) * 2 * np.pi / 128)).astype(np.int8)
        sample = Sample('divisor range', pcm, 64, 0, len(pcm), len(pcm))
        for divisor in range(1, 17):
            prepared = prepare(sample, SampleSettings(divide=divisor))
            self.assertEqual(len(prepared.pcm), (len(pcm) + divisor - 1) // divisor)
            self.assertEqual(prepared.divide, divisor)
        for divisor in (-1, 0, 17, 32, 2.5):
            with self.assertRaises(ValueError, msg=f'Invalid divisor {divisor} accepted'):
                prepare(sample, SampleSettings(divide=divisor))

    def test_full_children_fits_without_divisors_above_sixteen(self):
        path = Path(__file__).resolve().parents[1] / 'examples' / 'CHILDREN.MOD'
        if not path.exists():
            self.skipTest('Local Children MOD not installed')
        mod = read_mod(path)
        timeline = sequence(mod)
        self.assertAlmostEqual(timeline.duration, 243.66, places=3)
        result = convert(mod, timeline, Settings(mixer_rate=7867), [SampleSettings() for _ in range(31)])
        self.assertLessEqual(result.report['used_bytes'], 32768)
        self.assertLess(result.report['event_bytes'], 19834)
        self.assertAlmostEqual(result.report['duration'], 243.66, delta=.02)
        self.assertTrue(all(1 <= option.divide <= 16 for option in result.sample_settings))
        used = {voice.sample for _, voices in timeline.ticks for voice in voices if voice.sample and voice.volume}
        for sid in used:
            if np.any(mod.samples[sid - 1].pcm):
                self.assertTrue(np.any(result.prepared[sid].pcm), f'Sample {sid} became silent')
        self.assertEqual({channel for _, changes in result.events for channel in changes}, {0, 1, 2, 3})

    def test_dictionary_literals_offsets_wide_pitches_and_wrap(self):
        with tempfile.TemporaryDirectory() as directory:
            mod = synthetic_module(Path(directory) / 'synthetic.mod')
            voices = [Voice(ch + 1, 2048 + 256 * ch, 64, 1, 7 if ch == 0 else 0) for ch in range(4)]
            ticks = [(0, tuple(voices))]
            serial = [1] * 4
            offset = 7
            for index in range(258):
                # A unique pitch each frame forces two-byte pitch-table indices.
                # Offset changes and retriggers exercise literal records; the other
                # voices repeatedly reuse a small vocabulary of dictionary states.
                if index % 17 == 0:
                    serial[0] += 1
                    offset = (index * 3 + 7) % 512
                voices[0] = Voice(1, 2055 + index * 7, 64 if index % 2 else 32, serial[0], offset)
                for ch in (1, 2):
                    if index % (ch + 1) == 0:
                        serial[ch] += 1
                        sid = 1 + (index // (ch + 1)) % 4
                        voices[ch] = Voice(sid, (2048, 3072, 4096, 2560)[sid - 1], 32 + (index % 2) * 32, serial[ch])
                # These are volume-only changes: the sample must not restart.
                voices[3] = Voice(4, 2816, (0, 16, 32, 64)[index % 4], 1)
                ticks.append(((270 + index) / FPS, tuple(voices)))
            timeline = Timeline(ticks, [], (270 + 259) / FPS, [], [])
            options = [SampleSettings(divide=3) for _ in range(31)]
            result = convert(mod, timeline, Settings(mixer_rate=7867, filter=False, gain=4, event_codec='legacy'), options)
            packet_start, tagged_count = struct.unpack_from('<II', result.rom, EVENTS)
            self.assertTrue(tagged_count & 0x80000000, 'Fixture must exercise dictionary decoding')
            self.assertGreater(tagged_count & 0x7fffffff, 256)
            self.assertEqual(result.rom[packet_start], 255)
            self.assertEqual(struct.unpack_from('<H', result.rom, packet_start + 1)[0], 270)
            hits, literals, offsets, masks = dictionary_packet_stats(result.rom)
            self.assertGreater(hits, 0)
            self.assertGreater(literals, 0)
            self.assertGreater(offsets, 0)
            self.assertTrue(any(mask != 15 for mask in masks))
            reference = render_result(result)
            expected = np.concatenate((reference, reference[:131 * 3]))
            arm = Arm(result.rom)
            arm.run()
            for index, sample in enumerate(expected):
                arm.run()
                self.assertEqual((arm.read(AUDIO, 1) - 8) * 3500, int(sample), f'sample {index}')

    def test_unrepeated_updates_keep_compact_delta_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            mod = synthetic_module(Path(directory) / 'synthetic.mod')
            ticks = [(index / FPS, (Voice(1, 2048 + index * 13, 64, 1), Voice(), Voice(), Voice())) for index in range(40)]
            timeline = Timeline(ticks, [], 41 / FPS, [], [])
            result = convert(mod, timeline, Settings(mixer_rate=7867, filter=False), [SampleSettings() for _ in range(31)])
            tagged_count = struct.unpack_from('<I', result.rom, EVENTS + 4)[0]
            self.assertFalse(tagged_count & 0x80000000, 'Dictionary overhead should not grow a slide-only stream')
            reference = render_result(result)
            arm = Arm(result.rom)
            arm.run()
            for index, sample in enumerate(reference):
                arm.run()
                self.assertEqual((arm.read(AUDIO, 1) - 8) * 3500, int(sample), f'sample {index}')


if __name__ == '__main__':
    unittest.main()
