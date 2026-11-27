from dataclasses import replace
import struct
import unittest
from unittest.mock import patch

import numpy as np

from modmagic import trace_codec
from modmagic.arm_player import TABLE
from modmagic.convert import Prepared, SampleSettings, convert
from modmagic.openmpt_banks import _fixed_trace_edits, _patch_packet, new_banks
from modmagic.presets import single_scope
from modmagic.z_cartridge import _packets
import test_fast_audio


class FittedTraceBankTests(unittest.TestCase):
    def test_fixed_trace_variants_use_their_own_decoder_and_keep_the_bank(self):
        rng = np.random.default_rng(918)
        pool = rng.integers(-110,111,2048,dtype=np.int8).tobytes()
        target = rng.integers(-127,128,574,dtype=np.int16).astype(np.float32)
        for fmt in trace_codec.TRACE_FORMATS:
            with self.subTest(fmt=fmt):
                transformed = fmt!=trace_codec.FORMAT
                transforms = trace_codec.EXTENDED_TRANSFORMS if fmt==trace_codec.EXTENDED_FORMAT else trace_codec.TRANSFORMS
                bank = trace_codec.make_book(pool,trace_codec.DEFAULT_SKIPS,transforms if transformed else None)
                packed = bank+trace_codec.pack_codes(np.array([15<<20,0,14<<20],np.int32))
                flags = dict(transformed=transformed,extended=fmt==trace_codec.EXTENDED_FORMAT,
                             half_stride=fmt==trace_codec.HALF_STRIDE_FORMAT)
                packet = Prepared(trace_codec.decode(packed,len(target),**flags),packed,len(target),fmt,1)
                proposals = list(_fixed_trace_edits(packet,target,None))
                self.assertTrue(proposals)
                for _,edit in proposals:
                    self.assertEqual(edit.packed[:len(bank)],bank)
                    self.assertEqual(len(edit.packed),len(packed))
                    np.testing.assert_array_equal(edit.pcm,trace_codec.decode(edit.packed,len(target),**flags))

    def test_only_unlocked_fitted_streams_change_in_the_shared_rom(self):
        fixture = test_fast_audio.FastAudioTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        mod, timeline = fixture.make_module(),fixture.timeline()
        cfg = replace(single_scope(),auto_fit=False,trace_sections=False,filter=False)
        opts = [SampleSettings(bits=8) for _ in mod.samples]
        opts[0] = replace(opts[0],codec='traceflex',trace_pool=256,trace_points=64,trace_width=2)
        opts[1] = replace(opts[1],codec='trace24')
        opts[2] = replace(opts[0],locked=True)
        opts[3] = replace(opts[1],mute=True)
        rng = np.random.default_rng(22)
        bank = trace_codec.make_book(rng.integers(-100,100,2048,dtype=np.int8).tobytes(),
                                     trace_codec.DEFAULT_SKIPS,trace_codec.TRANSFORMS)
        with patch('modmagic.mixed_trace.song_book',return_value=bank), patch(
                'modmagic.mixed_trace.encode',side_effect=lambda b,s,f: bytes(3*((len(s)+191)//192))):
            base = convert(mod,timeline,cfg,opts)
        self.assertFalse(list(new_banks(mod,timeline,cfg,base)))
        proposals = list(new_banks(mod,timeline,cfg,base,fitted_trace=True,trace_only=True))
        self.assertEqual({int(label.split()[1]) for label,_ in proposals},{1,2})
        for label,edit in proposals:
            sid = int(label.split()[1])
            actual = _packets(edit.rom,edit.report,edit.sample_settings)
            start = struct.unpack_from('<I',edit.rom,TABLE+16*sid)[0]
            size = len(base.prepared[sid].packed)-(len(bank) if sid==2 else 0)
            self.assertEqual(len(edit.rom),32768)
            self.assertEqual(edit.rom[:start],base.rom[:start])
            self.assertEqual(edit.rom[start+size:],base.rom[start+size:])
            self.assertNotEqual(edit.prepared[sid].packed,base.prepared[sid].packed)
            for index,(old,parsed) in enumerate(zip(base.prepared,actual)):
                expected = edit.prepared[index] if index==sid else old
                np.testing.assert_array_equal(parsed.pcm,expected.pcm)
            if sid==1:
                # Make an additional instrument point to this exact selector
                # stream and descriptor. Editing only one alias must fail.
                aliased = bytearray(base.rom)
                aliased[TABLE+48:TABLE+64] = aliased[TABLE+16:TABLE+32]
                prepared = list(base.prepared)
                prepared[3] = prepared[1]
                self.assertIsNone(_patch_packet(replace(base,rom=bytes(aliased),prepared=prepared),
                                                sid,edit.prepared[sid],None))
