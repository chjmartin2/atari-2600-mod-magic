"""Checks for the Sample Score instrument search and packed ARM playback model."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.encore_arm.score_bank import assemble, prepare
from modmagic.encore_arm.score_optimize import allocations, decode, optimize, rate_choices


class ScoreSearchTests(unittest.TestCase):
    def test_global_trade(self):
        rows = [[(1, 5, 2), (4, 0, 1)], [(2, 8, 2), (4, 0, 1)]]
        self.assertEqual(next(allocations(rows, 6)), (2, 1))
        self.assertEqual(list(allocations(rows, 2)), [])

    def test_effort(self):
        self.assertIn(8/7, rate_choices(2, 2))
        self.assertIn(16/11, rate_choices(3, 2))
        self.assertNotIn(16/11, rate_choices(1, 2))

    def test_fractional_tail(self):
        sample = SimpleNamespace(pcm=np.arange(1030).astype(np.int8))
        weight = np.zeros(1030)
        weight[-1] = 1
        div = 8/5
        ds, _, _, maps, chunks = prepare(SimpleNamespace(samples=[sample]), [], [weight], [div])
        self.assertEqual(len(chunks), 1)
        _, steps, addresses, _ = assemble([(0, 0, 1, 20, 1029*4, 65536)], ds, maps)
        self.assertEqual(steps, [40960])
        self.assertEqual(addresses, [round(1029*4/div) % 512])

    def test_decode_phase_packet_edge_and_extended_wait(self):
        # Last point of a packet is held, then the next packet starts.
        chunks = [(bytes([0x11])*64, 0), (bytes([0x22])*64, 0)]
        seq = [(0, 0, 1, 64, 510, 32768), (140, 0, 0, 0, 0, 0)]
        controls = assemble(seq, [1,1], [None,[0,128]])
        bank = ([], [], [0,2,-3]+[0]*13, [], chunks, *controls)
        out = decode(bank, 2300, 1024)
        self.assertEqual(out[:3].tolist(), [2,-3,-3])
        self.assertTrue(np.all(out[257:]==0))

    def test_mixed_voices_and_clipping(self):
        chunks = [(bytes([0x21])*64, 0)]
        seq = [(0, c, 1, 64, 2, 0) for c in range(4)] + [(8,c,0,0,0,0) for c in range(4)]
        controls = assemble(seq, [1,1], [None,[0]])
        bank = ([], [], [0,10,2]+[0]*13, [], chunks, *controls)
        out = decode(bank, 160, 1024)
        self.assertTrue(np.all(out[:128]==15))
        self.assertTrue(np.all(out[128:]==0))

    def test_no_search_when_full_rate_or_quick(self):
        for depth, divisor in [(0,2), (3,1)]:
            base = ([1,divisor],None,None,None,[],b'')
            with patch('modmagic.encore_arm.score_optimize.render') as render:
                fit, log = optimize(None,None,0,base,depth,0,None,None)
                render.assert_not_called()
                self.assertIs(fit, base)
                self.assertEqual(log['selected'], 0)

    def test_lower_z_alone_cannot_replace_the_anchor(self):
        from modmagic.encore_arm.score_optimize import evaluate
        ref = np.arange(1000, dtype=np.float32)
        pcm = np.ones(len(ref), dtype=np.int8)
        trials = [(pcm, 500, [2], 11), (pcm, 480, [1], 11)]
        with patch('modmagic.pareto_space.ParetoSpace') as space, \
             patch('modmagic.z_scoring.StandardSongScorer') as z, \
             patch('modmagic.musical_detail.DetailWatch') as watch:
            space.return_value.song_errors.side_effect = [((1.,1.,1.,1.),1), ((2.,1.,1.,1.),1)]
            z.return_value.__enter__.return_value.score.side_effect = [.5,.1]
            watch.return_value.preserves.return_value = True
            log = {}
            self.assertEqual(evaluate(ref, {}, trials, None, log), 0)
            self.assertEqual(log['lowest_z'], 1)

    def test_attack_veto(self):
        from modmagic.encore_arm.score_optimize import evaluate
        ref = np.arange(1000, dtype=np.float32)
        pcm = np.ones(len(ref), dtype=np.int8)
        trials = [(pcm, 500, [2], 11), (pcm, 510, [1], 11)]
        with patch('modmagic.pareto_space.ParetoSpace') as space, \
             patch('modmagic.z_scoring.StandardSongScorer') as z, \
             patch('modmagic.musical_detail.DetailWatch') as watch:
            space.return_value.song_errors.return_value = ((1.,1.,1.,1.),1)
            z.return_value.__enter__.return_value.score.side_effect = [.5,.1]
            watch.return_value.preserves.return_value = False
            self.assertEqual(evaluate(ref, {}, trials, None, {}), 0)
