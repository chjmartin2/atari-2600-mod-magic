from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from modmagic.audio import FPS
from modmagic.convert import Prepared, Result, SampleSettings, render_result
from modmagic.module import Module, Sample, Timeline
from modmagic.presets import scope96
from modmagic.sample_regions import region_proposals
from modmagic.z_export import CartridgeBuilder
from modmagic.z_refine_cues import _voice_runs


def fixture(points, changes, frames, *, loop=None):
    silence = Prepared(np.zeros(1, dtype=np.int16), bytes(1), 1, 8, 1)
    packet = Prepared(points, points.astype(np.int8).tobytes(), len(points) if loop is None else loop, 8, 1)
    bank = [silence, packet, *([silence] * 30)]
    options = [SampleSettings(bits=8, codec='pcm') for _ in range(31)]
    initial = {ch:(0,0,1,0,0) for ch in range(4)}
    initial.update(changes[0])
    events = [(0, initial), *[(f, v) for f,v in sorted(changes.items()) if f]]
    base = Result(bytes(32768), bank, events, frames, dict(samples_per_frame=262, settings={},
                  free_bytes=0, filter_events=[]), options)
    samples = [Sample(str(i), p.pcm, 64, 0, p.loop_start if p.loop_start<len(p.pcm) else 0,
                      len(p.pcm) if p.loop_start<len(p.pcm) else 0) for i,p in enumerate(bank[1:],1)]
    path = Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod'
    timeline = Timeline([], [], frames/FPS, [], [])
    return Module(path,'regions',samples,[],[]), timeline, base


class SampleRegionsTests(unittest.TestCase):
    def test_two_note_offsets_compact_to_real_cartridge_with_identical_output(self):
        rng = np.random.default_rng(742)
        mod,timeline,base = fixture(rng.integers(-127,128,4096,dtype=np.int16), {
            0:{0:(1,18,1,32768,256<<16)}, 2:{0:(1,0,0,20000,0)},
            3:{0:(1,13,0,49152,0)}, 5:{0:(1,30,1,29011,2304<<16)}}, 9)
        proposal = next(region_proposals(mod,scope96(),base))
        self.assertEqual(proposal.kind, 'unreachable regions')
        self.assertEqual(dict(proposal.events)[0][0][-1],0)
        self.assertLess(dict(proposal.events)[5][0][-1], 2304<<16)
        builder = CartridgeBuilder(mod,timeline,scope96(),compact=True)
        old = builder.build_events(base.prepared,base.sample_settings,base.events,base.frames)
        new = builder.build_events(proposal.prepared,proposal.options,proposal.events,base.frames)
        self.assertLess(new.report['used_bytes'],old.report['used_bytes']-2000)
        np.testing.assert_array_equal(render_result(new,raw_mix=True),render_result(old,raw_mix=True))
        base.sample_settings[0] = replace(base.sample_settings[0], locked=True)
        self.assertFalse(list(region_proposals(mod,scope96(),base)))

    def test_two_rate_packet_preserves_attack_and_loop_at_legal_voice_boundaries(self):
        rng = np.random.default_rng(32)
        points = np.full(8192, 32, dtype=np.int16)
        points[:990] = rng.integers(-110,111,990)
        mod,timeline,base = fixture(points,{0:{0:(1,24,1,65536,0)},
            12:{0:(1,8,0,32768,0)}, 41:{0:(1,16,1,65536,4102<<16)}},75,loop=4096)
        choice = next(p for p in region_proposals(mod,scope96(),base) if p.kind=='two-rate sample')
        builder = CartridgeBuilder(mod,timeline,scope96(),compact=True)
        packed = builder.build_events(choice.prepared,choice.options,choice.events,base.frames)
        self.assertLess(len(choice.prepared[1].packed)+len(choice.prepared[2].packed),len(points)-1024)
        trace = _voice_runs(packed.events,packed.prepared,262,base.frames*262)[0]
        self.assertEqual([r.sid for r in trace][:2],[1,2])
        actual = render_result(packed,raw_mix=True)
        expected = render_result(base,raw_mix=True)
        np.testing.assert_array_equal(actual[:990],expected[:990])
        np.testing.assert_array_equal(actual[262*12:], expected[262*12:])
