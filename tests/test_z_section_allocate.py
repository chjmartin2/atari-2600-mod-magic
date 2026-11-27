from dataclasses import asdict, replace
from itertools import product
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.convert import Prepared, Result, Settings, render_result
from modmagic.dac import DUAL
from modmagic.flex_trace import FORMAT, bytes_for_codes, decode_blocks
from modmagic.section_trace import SectionBook
from modmagic.z_encoder import _books, _pages, _seed_bank, _with_pages
from modmagic.z_section_allocate import _occurrence_windows, _select_pages, combine_section_curves, section_context_proposals


class SampleDifference:
    """Small deterministic scorer for the context/packing integration test."""
    def __init__(self, pcm, rate):
        self.pcm = pcm.astype(float)

    def score(self, candidate):
        return np.mean(np.abs(self.pcm-candidate)) / 128

    def close(self):
        pass


class SectionAllocationTests(unittest.TestCase):
    def test_knapsack_matches_enumeration_and_handles_an_impossible_cap(self):
        costs = [[2,6,9],[3,8],[2,7,11]]
        scores = [[.1,-.2,-.25],[.2,-.55],[.45,-.3,-.45]]
        for cap in (4,7,12,15,19,28):
            valid = [sum(scores[i][v] for i,v in enumerate(p))
                     for p in product(*(range(len(row)) for row in costs))
                     if sum(costs[i][v] for i,v in enumerate(p))<=cap]
            chosen = _select_pages(costs,scores,cap)
            if valid:
                self.assertAlmostEqual(sum(scores[i][v] for i,v in enumerate(chosen)),min(valid))
            else:
                self.assertIsNone(chosen)

    def source_case(self):
        n = 1669
        bank = _seed_bank(np.random.default_rng(42).integers(-85,86,2048,dtype=np.int16))
        book = _books(bank)[48]
        unity = book.geometry.gains.index((16,)*4)
        codes = (48*np.arange((n+47)//48,dtype=np.uint32)) | np.uint32(unity << book.geometry.mode_shift)
        wave = decode_blocks(book,codes).ravel()[:n]
        original = decode_blocks(book,codes+3).ravel()[:n]
        packet = Prepared(wave,bytes_for_codes(book.geometry,codes),n,FORMAT,1,SectionBook(bank,48))
        settings = Settings(dual_volume=True,mixer_rate=15734,output_dither=False)
        zero = Prepared(np.array([0],np.int16),b'\0',1,8,1)
        events = [(0,{0:(1,52,1,65536,0)}),(64,{0:(1,48,1,65536,0)})]
        meta = dict(samples_per_frame=64,settings=asdict(settings),used_bytes=32768)
        result = Result(b'',[zero,packet],events,112,meta,[])
        ref = DUAL.pcm8(render_result(replace(result,prepared=[zero,replace(packet,pcm=original)])))
        return packet,original,result,settings,ref

    def test_mixed_context_allocation_exact_byte_cap_and_decoding(self):
        packet,source,result,settings,reference = self.source_case()
        windows = _occurrence_windows(result,1,len(reference),15734,3)
        self.assertEqual({i for a,b,i in windows},{0,1,2})
        self.assertTrue(all(0<=a<b<=len(reference) for a,b,i in windows))
        self.assertEqual(_occurrence_windows(replace(result,events=[]),1,len(reference),15734,3),[])
        stats = {}
        curve = {}
        with patch('modmagic.z_section_allocate.StandardSongScorer',SampleDifference):
            options = list(section_context_proposals(packet,source,1,result,settings,reference,15734,
                                                     stats=stats,rate_curve=curve))
        self.assertTrue(options)
        self.assertEqual(stats['pages'],3)
        self.assertEqual(stats['mixed_windows'],len(windows))
        self.assertEqual(stats['unseen_pages'],0)
        self.assertIs(curve['original'],packet)
        anchor = min(value for sm,value in curve['options'] if len(sm.packed)<=len(packet.packed))
        self.assertTrue(all(sm is packet or value<=anchor+.01*max(.1,abs(anchor)) for sm,value in curve['options']))
        before = DUAL.pcm8(render_result(result))
        baseline = np.abs(reference.astype(float)-before).mean()
        errors = []
        for _, candidate in options:
            audit = stats['proposals'][hashlib.sha256(candidate.packed).hexdigest()]
            self.assertEqual(audit['played_pages'],3)
            self.assertGreater(audit['predicted_gain'],0)
            self.assertLessEqual(len(candidate.packed),len(packet.packed))
            self.assertEqual(candidate.trace_book.pool,packet.trace_book.pool)
            self.assertEqual(candidate.loop_start,packet.loop_start)
            replay = _with_pages(candidate,_pages(candidate))
            np.testing.assert_array_equal(replay.pcm,candidate.pcm)
            out = DUAL.pcm8(render_result(replace(result,prepared=[result.prepared[0],candidate])))
            errors.append(np.abs(reference.astype(float)-out).mean())
        self.assertLess(min(errors),baseline)

    def test_joint_budget_allows_mutual_improvement_and_respects_reserved_space(self):
        original,_,_,_,_ = self.source_case()
        small = replace(original,packed=original.packed[:-12])
        large = replace(original,packed=original.packed+b'x'*10)
        curves = {1:dict(original=original,options=[(original,0.),(small,-.1)],played_pages=3),
                  2:dict(original=original,options=[(original,0.),(large,-.11)],played_pages=3)}
        result = combine_section_curves(curves)
        self.assertIs(result[1],small)
        self.assertIs(result[2],large)
        self.assertEqual(list(combine_section_curves(curves,reserve_bytes=8)),[1])
        upgrades = {sid: dict(row, options=[(original, 0.), (large, -.11)]) for sid,row in curves.items()}
        self.assertEqual(combine_section_curves(upgrades), {})
        self.assertEqual(combine_section_curves(upgrades, available_bytes=20), {1: large, 2: large})
        self.assertEqual(combine_section_curves({1:curves[1]}),{})
        with self.assertRaises(ValueError):
            combine_section_curves(curves,reserve_bytes=-1)

    def test_unknown_and_unheard_instruments_skip_the_search(self):
        packet,source,result,settings,reference = self.source_case()
        with patch('modmagic.z_section_allocate._page_options',side_effect=AssertionError):
            self.assertEqual(list(section_context_proposals(result.prepared[0],source,0,result,settings,reference,15734)),[])
            self.assertEqual(list(section_context_proposals(packet,source,1,replace(result,events=[]),settings,reference,15734)),[])
        with self.assertRaises(ValueError):
            list(section_context_proposals(packet,source[:-1],1,result,settings,reference,15734))


if __name__=='__main__':
    unittest.main()
