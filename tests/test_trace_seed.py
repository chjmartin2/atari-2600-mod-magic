"""Check shared placement and the actual Trace24 addresses it produces."""
import unittest

import numpy as np

from modmagic import trace_codec as codec
from modmagic.trace_seed import Motifs, WavePool, preferred_offsets, stride_runs
from modmagic.trace_optimizer import Training


class TraceSeedTests(unittest.TestCase):
    def test_overlap_preserves_two_source_runs_in_the_same_window(self):
        values = np.random.default_rng(4).integers(-128, 128, size=64, dtype=np.int16)
        waves = np.stack((values[:48], values[16:]))
        motifs = Motifs(waves, np.zeros(0, np.int32), np.array([2., 1.]), np.zeros((3, 2, 2)))
        plain = WavePool()
        np.testing.assert_array_equal(plain.place(motifs, 0, 64, overlap=False, learn=False), [0, -1])
        pool = WavePool()
        np.testing.assert_array_equal(pool.place(motifs, 0, 64, learn=False), [0, 16])
        self.assertEqual(np.count_nonzero(pool.layers > 1), 32)
        np.testing.assert_array_equal(pool.waveform[:64], values)

    def test_graph_records_a_shared_legal_skip(self):
        edges = np.zeros((3, 2, 2))
        edges[0, 0, 1] = 3
        waves = np.array([np.arange(48)-60, np.arange(48)+60], np.int16)
        motifs = Motifs(waves, np.zeros(0, np.int32), np.array([2., 1.]), edges)
        pool = WavePool()
        a, b = pool.place(motifs, 0, 128)
        learned = preferred_offsets(pool.joins)
        skip = (b-a-codec.RUN) & codec.POOL_MASK
        self.assertIn(skip, learned[0])
        self.assertEqual(pool.joins[0, skip], 3)
        self.assertTrue(all(len(set(row)) == 8 for row in learned))

    def test_double_stride_decodes_two_interleaved_runs(self):
        waves = np.array([np.arange(48)-60, np.arange(48)+60], np.int16)
        motifs = Motifs(waves, np.zeros(0, np.int32), np.array([2., 1.]), np.zeros((3, 2, 2)))
        pool = WavePool()
        anchors = pool.place(motifs, 0, 96, stride=2)
        np.testing.assert_array_equal(anchors, [0, 1])
        np.testing.assert_array_equal(pool.waveform[:96:2], waves[0])
        np.testing.assert_array_equal(pool.waveform[1:96:2], waves[1])
        codes = anchors | (codec.DOUBLE_MODE << 20)
        decoded = codec.decode_blocks(pool.waveform, codec.DEFAULT_SKIPS, codes,
                                      codec.EXTENDED_TRANSFORMS, extended=True)
        np.testing.assert_array_equal(decoded[:, :48], waves*5 >> 4)

    def test_half_stride_uses_twenty_five_stored_knots(self):
        wave = np.rint(np.linspace(-20, 20, 48)).astype(np.float32)
        targets = np.tile(wave, (1, 4))
        result = stride_runs(Training(targets, np.ones_like(targets)), 4, half=True)
        self.assertEqual(result.waves.shape, (1, 25))
        pool = WavePool()
        anchor = pool.place(result, 0, 25)[0]
        decoded = codec.decode_blocks(pool.waveform, codec.DEFAULT_SKIPS,
                                      np.array([anchor | (codec.HALF_MODE << 20)]),
                                      codec.EXTENDED_TRANSFORMS, extended=True)
        self.assertLessEqual(np.max(np.abs(decoded[0, :48]-wave)), 2)


if __name__ == '__main__':
    unittest.main()
