"""Joint rewrites preserve real voice timing and produce encodable sample banks."""
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from modmagic.audio import FPS
from modmagic.convert import Prepared, Result, SampleSettings, render_result
from modmagic.joint_rewrite import _prefix, joint_proposals
from modmagic.module import Module, Sample, Timeline, Voice
from modmagic.presets import scope96
from modmagic.section_trace import SectionBook
from modmagic.z_export import CartridgeBuilder
from validation.trace_region_formats import PAGE, decode_pages, pack_pages, pcm_bytes


def pcm(values, loop=None):
    points = np.asarray(values, dtype=np.int16)
    return Prepared(points,points.astype(np.int8).tobytes(),len(points) if loop is None else loop,8,1)


def example(packets, events, frames, *, spf=16, locked=()):
    silence = pcm([0])
    bank = [silence, *packets] + [silence]*(31-len(packets))
    options = [SampleSettings(bits=8,locked=(s in locked)) for s in range(1,32)]
    initial = {ch:(0,0,1,0,0) for ch in range(4)}
    initial.update(events[0])
    rows = [(0,initial), *sorted((f,cs) for f,cs in events.items() if f)]
    return Result(bytes(32768),bank,rows,frames,dict(samples_per_frame=spf, settings={},
                  filter_events=[]),options)


def selection(base, kind, sid=1):
    return next(p for p in joint_proposals(base) if p.kind==kind and sid in p.instruments)


def raw(base, edit=None):
    return render_result(replace(base,events=edit.events,prepared=edit.prepared) if edit else base, raw_mix=True)


class JointRewriteTests(unittest.TestCase):
    def test_cross_sample_region_applies_real_offset_at_every_trigger(self):
        rng = np.random.default_rng(1234)
        donor = rng.integers(-100,100,512,dtype=np.int16)
        source = donor[51:211]
        base = example([pcm(source),pcm(donor)],{
            0:{0:(1,16,1,42063,0),1:(2,4,1,16384,0)},
            4:{0:(1,7,0,65536,0)},9:{0:(1,16,1,81123,13<<16)}},24,locked=(2,))
        p = selection(base,"shared region")
        self.assertTrue(p.exact)
        self.assertEqual(dict(p.events)[0][0][-1],51<<16)
        self.assertEqual(dict(p.events)[9][0][-1],64<<16)
        self.assertEqual(p.prepared[1].packed,base.prepared[2].packed[:211])
        self.assertIs(p.prepared[2],base.prepared[2])
        np.testing.assert_array_equal(raw(base,p),raw(base))
        self.assertEqual(dict(base.events)[0][0][-1],0)

    def test_split_emits_a_legal_retrigger_and_preserves_held_pitch_and_gain(self):
        rng = np.random.default_rng(444)
        tail = rng.integers(-128,127,448,dtype=np.int16)
        attack = rng.integers(-70,71,56,dtype=np.int16)
        base = example([pcm(np.r_[attack,tail]),pcm(tail)], {
            0:{0:(1,16,1,65536,0),1:(2,1,1,65536,0)},
            8:{0:(1,3,0,32768,0)},19:{0:(1,0,0,65536,0)},23:{0:(1,16,0,65536,0)},
            26:{0:(1,12,1,65536,3<<16)},35:{0:(1,14,1,65536,67<<16)}},54,locked=(2,))
        p = selection(base,"split shared sustain")
        rows = dict(p.events)
        self.assertEqual(rows[4][0],(2,16,1,65536,8<<16))
        self.assertEqual(rows[8][0][0:3],(2,3,0))
        self.assertEqual(rows[35][0],(2,14,1,65536,11<<16))
        self.assertLess(len(p.prepared[1].packed),len(base.prepared[1].packed))
        np.testing.assert_array_equal(raw(base,p),raw(base))

    def test_perfect_loop_with_offset_is_an_exact_rewrite(self):
        pattern = np.array([-96,-48,0,48,96,48,0,-48])
        packet = pcm(np.r_[np.arange(32),np.tile(pattern,48)],32)
        base = example([packet],{0:{0:(1,12,1,49152,0)},8:{0:(1,8,1,13107,160<<16)}},60)
        p = selection(base,"loop sustain")
        self.assertTrue(p.exact)
        self.assertLess(len(p.prepared[1].pcm),len(packet.pcm)//2)
        self.assertLess(dict(p.events)[8][0][-1],len(p.prepared[1].pcm)<<16)
        np.testing.assert_array_equal(raw(base,p),raw(base))

    def test_one_shot_sustain_uses_frame_envelope_then_cuts_the_loop(self):
        pattern = np.tile([-72,-36,0,36,72,36,0,-36],96)
        pattern[640:] //= 2
        base = example([pcm(pattern)],{0:{0:(1,16,1,65536,0)}},60)
        p = selection(base,"loop and gain envelope")
        self.assertFalse(p.exact)
        levels = [record[0][1] for _,record in p.events if 0 in record]
        self.assertIn(8,levels)
        self.assertEqual(levels[-1],0)
        np.testing.assert_array_equal(raw(base,p),raw(base))

    def test_finished_note_can_drop_controls_but_a_muted_live_loop_advances(self):
        rng = np.random.default_rng(222)
        base = example([pcm(rng.integers(-99,99,48)),pcm([5,-3]*32,8)],{
            0:{0:(1,12,1,65536,0),1:(2,0,1,39873,0)},
            4:{0:(1,16,0,98304,0),1:(2,0,0,65536,0)},
            5:{0:(1,0,0,60000,0),1:(2,12,0,65536,0)},8:{0:(1,8,1,49152,0)}},17)
        p = selection(base,"remove finished-note controls")
        self.assertNotIn(0,dict(p.events)[4])
        self.assertEqual(dict(p.events)[4][1],dict(base.events)[4][1])
        np.testing.assert_array_equal(raw(base,p),raw(base))

    def test_rewrite_reaches_actual_packer_and_decoder(self):
        rng = np.random.default_rng(909)
        tail = rng.integers(-120,120,2200,dtype=np.int16)
        front = rng.integers(-90,90,370,dtype=np.int16)
        base = example([pcm(np.r_[front,tail]),pcm(tail)],{
            0:{0:(1,16,1,65536,0),1:(2,2,1,65536,0)}},20,spf=262,locked=(2,))
        filename = Path(__file__).resolve().parents[1]/"examples/Mod-Magic-Demo.mod"
        samples = [Sample(str(i),p.pcm,64,0,0,0) for i,p in enumerate(base.prepared[1:],1)]
        song = Module(filename,"Test",samples,[],[])
        timeline = Timeline([(0.,(Voice(1,16000.,64,1,0),Voice(2,16000.,8,1,0),Voice(),Voice()))],
                            [],base.frames/FPS,[],[])
        builder = CartridgeBuilder(song,timeline,scope96(),compact=True)
        p = selection(base,"split shared sustain")
        packed = builder.build_events(p.prepared,p.options,p.events,base.frames)
        self.assertEqual(len(packed.rom),32768)
        self.assertEqual(packed.events[1][1][0][0],2)
        np.testing.assert_array_equal(raw(packed),raw(base))

    def test_scaled_copy_can_use_existing_packet_and_change_gain(self):
        rng = np.random.default_rng(17)
        wave = rng.integers(-25,26,160,dtype=np.int16)
        base = example([pcm(wave*2),pcm(wave)],{0:{0:(1,14,1,65536,0),1:(2,5,1,65536,0)}},15,locked=(2,))
        p = selection(base,"shared region")
        self.assertEqual(dict(p.events)[0][0][1],28)
        np.testing.assert_array_equal(raw(base,p),raw(base))

    def test_variable_section_prefix_rebuilds_its_directory_and_partial_last_page(self):
        original = np.tile(np.arange(-128,128,dtype=np.int16),8)
        chunks = [original[i:i+PAGE] for i in range(0,len(original),PAGE)]
        data = pack_pages([7]*len(chunks),[pcm_bytes(chunk,8) for chunk in chunks])
        source = Prepared(original,data,len(original),28,2,SectionBook(bytes(2160),0))
        shorter = _prefix(source,PAGE+87,PAGE+12)
        self.assertEqual(shorter.loop_start,PAGE+12)
        np.testing.assert_array_equal(decode_pages(shorter.packed,len(shorter.pcm),{}),original[:PAGE+87])

    def test_two_original_slots_can_use_two_offsets_of_the_same_donor(self):
        rng = np.random.default_rng(611)
        donor = rng.integers(-100,100,700,dtype=np.int16)
        base = example([pcm(donor[32:150]),pcm(donor[172:311]),pcm(donor)],{
            0:{0:(1,8,1,34567,0),1:(2,16,1,65536,0),2:(3,4,1,11111,0)}},30,locked=(3,))
        proposals = list(joint_proposals(base))
        p = next(row for row in proposals if row.kind=="paired regions")
        self.assertTrue(p.exact)
        self.assertEqual(sorted(p.instruments),[1,2])
        self.assertEqual([row.exact for row in proposals],sorted([row.exact for row in proposals],reverse=True))
        np.testing.assert_array_equal(raw(base,p),raw(base))

    def test_half_speed_waveform_reuse_updates_pitch_and_offset(self):
        rng = np.random.default_rng(333)
        donor = rng.integers(-60,61,120,dtype=np.int16)
        base = example([pcm(np.repeat(donor,2)),pcm(donor)],{
            0:{0:(1,16,1,73728,0),1:(2,5,1,65536,0)},4:{0:(1,9,1,65536,8<<16)}},22,locked=(2,))
        p = selection(base,"shared region")
        self.assertEqual(dict(p.events)[0][0][3],36864)
        self.assertEqual(dict(p.events)[4][0][4],4<<16)
        np.testing.assert_array_equal(raw(base,p),raw(base))

    def test_untriggered_change_of_sample_and_locked_instruments_are_respected(self):
        rng = np.random.default_rng(77)
        wave = rng.integers(-100,100,200,dtype=np.int16)
        base = example([pcm(wave[:130]),pcm(wave)],{
            0:{0:(1,12,1,16384,0)},4:{0:(2,14,0,16384,0)}},15,locked=(2,))
        self.assertFalse(list(joint_proposals(base)))
