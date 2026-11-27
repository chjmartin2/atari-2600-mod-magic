"""Check the numerical passage screen and coupled Trace24 graft."""
from types import SimpleNamespace
import unittest

import numpy as np

from modmagic import trace_codec as codec, trace_optimizer
from validation.compare_trace_transform_menus import ALL_MODES, FLAT_MODES
from validation.optimize_trace_dither_snr import Trial, WINDOW, band_bins
from validation.polish_trace_passages import PASSAGE_FRAMES, PassageScorer, Targets, graft


class TracePassagePolishTests(unittest.TestCase):
    def test_passage_screen_matches_full_fft_at_both_ends(self):
        rng = np.random.default_rng(2600)
        reference = rng.integers(-70, 71, 43567, dtype=np.int16)
        audio = rng.integers(-8, 8, len(reference), dtype=np.int16)
        objective = SimpleNamespace(mixer=SimpleNamespace(reference=reference),
                                    bins=band_bins(15734.26),
                                    window=np.sin(np.pi*(np.arange(WINDOW)+.5)/WINDOW))
        scorer = PassageScorer(objective)
        errors = scorer.energies(16*audio-reference)
        for index, first in enumerate(scorer.passages):
            self.assertEqual(scorer.score(audio, index), float(errors[first:first+PASSAGE_FRAMES].sum()))
        usable = np.flatnonzero(scorer.audible)
        energy = np.add.reduceat(errors, scorer.passages)
        order = usable[np.argsort(-(energy[usable]/scorer.passage_signal[usable]))]
        visited = np.zeros_like(scorer.audible)
        for expected in order:
            self.assertEqual(scorer.worst(errors, visited), expected)
            visited[expected] = True
        self.assertIsNone(scorer.worst(errors, visited))

    def test_graft_changes_one_run_and_reconnects_both_neighbors(self):
        targets = np.arange(codec.BLOCK, dtype=np.float32).reshape(1, -1) - 100
        source = trace_optimizer.Training(targets, np.ones_like(targets))
        code = FLAT_MODES[-1] << 20 | 12
        state = Trial(np.zeros(codec.POOL_SIZE, np.int16), np.asarray(codec.DEFAULT_SKIPS),
                      np.array([code], np.int32))
        changed = graft(state, source, 0, 1, 1000, code)
        new = codec.addresses(changed.codes, changed.skips)[0, ::codec.RUN]
        np.testing.assert_array_equal(new, [12, 1000, 108, 156])
        decoded = codec.decode_blocks(changed.pool, changed.skips, changed.codes, ALL_MODES, extended=True)
        np.testing.assert_array_equal(decoded[0, 48:96], targets[0, 48:96])
        self.assertTrue(all(len(set(offsets)) == 8 for offsets in changed.skips))

    def test_cached_selector_decode_preserves_partial_blocks_and_instruments(self):
        blank = SimpleNamespace(pcm=np.zeros(1, np.int16))
        first = SimpleNamespace(pcm=np.zeros(codec.BLOCK + 7, np.int16))
        second = SimpleNamespace(pcm=np.zeros(codec.BLOCK - 11, np.int16))
        mixer = SimpleNamespace(native=[blank, first, blank, second], used=[1, 3], spans=np.array([0, 2, 3]))
        targets = Targets(mixer, 3, 15734.26)
        pool = np.random.default_rng(1).integers(-128, 128, codec.POOL_SIZE, dtype=np.int16)
        skips = np.array(codec.DEFAULT_SKIPS)
        mode = FLAT_MODES[-1] << 20
        old = Trial(pool, skips, np.array([mode, mode+128, mode+256]))
        new = Trial(pool, skips, np.array([mode, mode+321, mode+510]))

        def full(state):
            blocks = codec.decode_blocks(pool, skips, state.codes, ALL_MODES, extended=True).astype(np.int16)
            return np.concatenate((blank.pcm, blocks[:2].ravel()[:len(first.pcm)],
                                   blank.pcm, blocks[2, :len(second.pcm)]))

        np.testing.assert_array_equal(targets.selector_samples(full(old), old, new), full(new))


if __name__ == '__main__':
    unittest.main()
