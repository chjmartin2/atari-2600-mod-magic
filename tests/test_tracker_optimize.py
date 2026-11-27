from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from modmagic.convert import Prepared, SampleSettings, convert, convert_optimized, prepare, schedule_voice_events
from modmagic.module import read_mod, sequence
from modmagic.packed_events import canonical, read_rewrite
from modmagic.presets import scope96
from modmagic.tracker_optimize import _allocations, _blank, _cue_packets, _encore_precision_trials, _read_weights
from modmagic.z_cartridge import read_cartridge_bytes


class TrackerSampleFitTests(unittest.TestCase):
    def test_encore_precision_restores_only_unlocked_instrument_with_held_offset(self):
        mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        timeline=sequence(mod)
        voices=timeline.ticks[0][1]
        held=(replace(voices[0],offset=8,volume=32),*voices[1:])
        timeline=replace(timeline,ticks=[(0,voices),(.1,held)])
        settings=replace(scope96(),cartridge_target='tracker',size_kib=64,end=.35)
        options=[SampleSettings(bits=4,divide=4,locked=sid!=2) for sid in range(1,32)]
        packets=[_blank()]+[prepare(s,o,settings.filter) if len(s.pcm) else _blank()
                            for s,o in zip(mod.samples,options,strict=True)]
        events,frames=schedule_voice_events(timeline,packets,settings)
        self.assertNotEqual(events,canonical(events))
        seed=SimpleNamespace(report={'tracker_source_packets':True},prepared=packets,
                             events=canonical(events),frames=frames,sample_settings=options)
        results=list(_encore_precision_trials(mod,timeline,settings,options,lambda:seed,lambda *_:None))
        self.assertTrue(results)
        for _,candidate in results:
            self.assertEqual(candidate.frames,frames)
            self.assertLess(candidate.prepared[2].divide,4)
            for sid in range(len(packets)):
                if sid!=2:
                    self.assertIs(candidate.prepared[sid],packets[sid])

    def test_standalone_converter_accepts_only_the_original_hardware_target(self):
        for target in ('encore', 'tracker', 'encore-tracker'):
            for reference in ('native8', 'openmpt48'):
                settings=replace(scope96(), cartridge_target=target, reference_mode=reference)
                for build in (convert, convert_optimized):
                    with self.subTest(target=target, reference=reference, build=build.__name__):
                        with self.assertRaisesRegex(ValueError,'original Harmony'):
                            build(None,None,settings,[])

    def test_read_histogram_tracks_offsets_muted_motion_and_independent_channels(self):
        settings=scope96()
        packet=Prepared(np.arange(16,dtype=np.int16),bytes(range(16)),16,8,1)
        silent=Prepared(np.zeros(1,np.int16),b'\x80',1,8,1)
        events=[(0,{0:(1,2,1,65536,6<<16),1:(1,3,1,65536,8<<16),
                    2:(1,0,1,65536,0)}),(1,{2:(1,4,0,65536,0)})]
        weights=_read_weights(events,2,[silent,packet],settings,None)[1]
        expected=np.zeros(16); expected[6:]+=4; expected[8:]+=9
        np.testing.assert_array_equal(weights,expected)

    def test_cue_repairs_do_not_restore_ended_or_silent_instruments(self):
        one=Prepared(np.zeros(10,np.int16),bytes(10),10,8,1)
        repeating=replace(one,loop_start=2)
        target=SimpleNamespace(frames=4,prepared=[one,one,repeating,repeating],
              events=[(0,{0:(1,10,1,65536,0),1:(2,10,1,65536,0),2:(3,0,1,65536,0)})])
        selected=_cue_packets(target,dict(start_sample=300,end_sample=302),scope96())
        self.assertEqual(selected,{2})

    def test_allocator_rom_reopens_from_real_sample_bank_and_controls(self):
        mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        timeline=sequence(mod)
        settings=replace(scope96(),cartridge_target='tracker',size_kib=64,end=.35)
        options=[SampleSettings() for _ in mod.samples]
        options[0]=replace(options[0],locked=True,bits=4,divide=2)
        result=next(_allocations(mod,timeline,settings,options,None,65536))[1]
        self.assertEqual(len(result.rom),65536)
        self.assertEqual(result.sample_settings[0],options[0])
        self.assertLess(result.report['event_bytes'],result.frames*262)
        events,_,frames=read_rewrite(result.rom,result.report)
        self.assertEqual((events,frames),(canonical(result.events),result.frames))
        recovered=read_cartridge_bytes(result.rom,result.report,mod,timeline,settings)
        for expected,decoded in zip(result.prepared,recovered.prepared,strict=True):
            np.testing.assert_array_equal(expected.pcm,decoded.pcm)
            self.assertEqual(expected.loop_start,decoded.loop_start)
