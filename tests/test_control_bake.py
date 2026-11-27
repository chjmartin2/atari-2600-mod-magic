from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from modmagic.audio import FPS
from modmagic.control_bake import baked_proposals
from modmagic.convert import Prepared, Result, SampleSettings, render_result
from modmagic.module import Module, Sample, Timeline, Voice
from modmagic.presets import scope96
from modmagic.z_export import CartridgeBuilder


def packet(points, loop):
    pcm = np.asarray(points, dtype=np.int16)
    return Prepared(pcm, pcm.astype(np.int8).tobytes(), loop, 8, 1)


def example(points, loop, rows, frames, spf=262):
    silence = packet([0], 1)
    bank = [silence, packet(points, loop), *([silence] * 30)]
    initial = {ch:(0, 0, 1, 0, 0) for ch in range(4)}
    initial.update(rows[0])
    events = [(0, initial)] + sorted((f, changes) for f, changes in rows.items() if f)
    return Result(bytes(32768), bank, events, frames, dict(samples_per_frame=spf, settings={}),
                  [SampleSettings(bits=8) for _ in bank[1:]])


def pack_pair(base, proposal):
    path = Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod'
    samples = [Sample(str(i), s.pcm, 64, 0, s.loop_start, len(s.pcm)) for i,s in enumerate(base.prepared[1:])]
    mod = Module(path, 'baked controls', samples, [0], [])
    tl = Timeline([(0., (Voice(1,1000,64,1), Voice(), Voice(), Voice()))], [], base.frames/FPS, [], [])
    builder = CartridgeBuilder(mod, tl, scope96(), compact=True)
    before = builder.build_events(base.prepared,base.sample_settings,base.events,base.frames)
    after = builder.build_events(proposal.prepared,proposal.options,proposal.events,base.frames)
    return before, after


class BakedControlsTests(unittest.TestCase):
    def test_baked_offset_loop_and_muted_phase_match_and_save_actual_rom_bytes(self):
        # The third frame must resume the original phase after advancing in silence.
        points = np.tile(np.array([-64,32,80,-16], dtype=np.int16), 750)
        rows = {}
        for start in (0, 3, 6, 9):
            rows[start] = {0:(1,16,1,35791,2998 << 16)}
            rows[start+1] = {0:(1,0,0,47429,0)}
            rows[start+2] = {0:(1,8,0,77101,0)}
        base = example(points, 2996, rows, 12)
        p = next(p for p in baked_proposals(base) if p.exact)
        self.assertEqual(p.kind, 'baked controls')
        self.assertEqual([f for f, row in p.events if 0 in row], [0,3,6,9])
        self.assertTrue(all(row[0][0] == 1 for _, row in p.events if 0 in row))
        before, packed = pack_pair(base,p)
        self.assertLess(packed.report['used_bytes'], before.report['used_bytes'])
        np.testing.assert_array_equal(render_result(packed, raw_mix=True), render_result(before, raw_mix=True))
        self.assertEqual(packed.report['rom_bytes'], 32768)

    def test_partial_rewrite_takes_an_unused_unlocked_slot_and_keeps_later_original_use(self):
        rows = {}
        for start in range(0,24,3):
            rows[start] = {0:(1,16,1,32768,0)}
            rows[start+1] = {0:(1,7,0,12000,0)}
            rows[start+2] = {0:(1,14,0,44117,0)}
        rows[0][1] = (2,0,1,0,0)  # Used even with zero gain.
        rows[24] = {0:(1,11,1,32768,0)}
        base = example(np.full(70,32), 0, rows, 30)
        base.sample_settings[2] = replace(base.sample_settings[2],locked=True)
        p = next(p for p in baked_proposals(base) if p.exact)
        self.assertIs(base.prepared[1], p.prepared[1])
        self.assertEqual(dict(p.events)[0][0][0], 4)
        self.assertEqual(dict(p.events)[0][1], rows[0][1])
        self.assertEqual(dict(p.events)[24][0], rows[24][0])
        rewritten = replace(base, events=p.events, prepared=p.prepared)
        np.testing.assert_array_equal(render_result(rewritten, raw_mix=True), render_result(base, raw_mix=True))
        before, packed = pack_pair(base,p)
        self.assertEqual(dict(packed.events)[0][0][0],4)
        np.testing.assert_array_equal(render_result(packed, raw_mix=True), render_result(before, raw_mix=True))
        base.sample_settings[1:] = [replace(o,locked=True) for o in base.sample_settings[1:]]
        self.assertFalse(list(baked_proposals(base)))

    def test_no_cut_across_untriggered_switch_to_another_sample(self):
        rows = {0:{0:(1,16,1,32768,0)},1:{0:(1,7,0,15000,0)},2:{0:(1,14,0,44117,0)},
                3:{0:(2,8,0,16000,0)},4:{0:(1,10,1,32768,0)}}
        base = example(np.full(1000,32), 0, rows, 7, spf=16)
        self.assertFalse(list(baked_proposals(base)))
