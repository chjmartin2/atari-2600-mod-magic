from dataclasses import asdict,replace
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from modmagic.arm_player import EVENTS,TABLE
from modmagic.convert import Prepared,SampleSettings,convert,render_result,save_result
from modmagic.module import read_mod,sequence
from modmagic.presets import scope96
from modmagic.shared_vq import layout
from modmagic.section_trace import SectionBook
from modmagic.flex_trace import FORMAT as FLEX_FORMAT
from modmagic.z_cartridge import _sample,matching_cartridge,read_cartridge


class SavedCartridgeTests(unittest.TestCase):
    def test_cached_section_decodes_follow_rom_edits_and_return_independent_samples(self):
        rom = bytearray(32768)
        pool = bytes([4])*2048 + bytes(48) + bytes([16])*64
        book = SectionBook(pool, 48)
        rom[0x3000:0x3000+len(pool)] = pool
        rom[0x2800:0x2820] = book.descriptor(0x3000)
        struct.pack_into('<4I', rom, TABLE, 0x4000, 48 << 16, 48 << 16, (3 << 30) | 0x2800)
        def read():
            return _sample(rom, 0, {'codec': 'section-trace'}, SampleSettings()).pcm
        first = read()
        self.assertTrue(np.all(first == 4))
        first[0] = 55
        self.assertEqual(read()[0], 4)
        rom[0x3000] = 17
        self.assertEqual(read()[0], 17)
        rom[0x4000] = 1
        self.assertEqual(read()[0], 4)

    def test_section_pool_does_not_alias_an_odd_pcm_address(self):
        rng=np.random.default_rng(106)
        pool=rng.bytes(2160)
        source=b'\xff'+pool
        pcm=np.frombuffer(source,dtype=np.int8).astype(np.int16)
        large=Prepared(pcm,source,len(pcm),8,1)
        section=Prepared(pcm[:1],bytes(3),1,FLEX_FORMAT,1,SectionBook(pool,48))
        image=layout([large,section],339,kernel_bytes=950,compact_scope96=True)
        self.assertEqual(image.flex_pools[pool]%2,0)
        self.assertNotEqual(image.flex_pools[pool],image.pointers[0][0]+1)

    def test_shared_vq_and_native_dictionary_have_distinct_decoder_tags(self):
        bank = bytes(range(256))
        pcm = np.zeros(16,dtype=np.int16)
        native = Prepared(pcm,bank+b'\x00\x00',16,256,1)
        vq = Prepared(pcm,bank+b'\x01',16,16,1)
        for compact in (False,True):
            with self.subTest(compact=compact):
                image=layout([native,vq],64,compact_scope96=compact)
                self.assertTrue(image.tagged)
                self.assertEqual(image.pointers[0][1],256)
                self.assertEqual(image.pointers[1][1],(1<<30)|image.books[bank])
                self.assertFalse(layout([vq],64,compact_scope96=compact).tagged)

    def test_nested_storage_in_verified_gaps_matches_each_logical_sample(self):
        rng=np.random.default_rng(26)
        values=rng.integers(-128,128,920,dtype=np.int16)
        packets=[Prepared(a,a.astype(np.int8).tobytes(),len(a),8,1)
                 for a in (values,values[4:212],values[:2],-values)]
        image=layout(packets,15600,compact_scope96=True,kernel_bytes=950,scope_table_end=TABLE)
        rom=bytearray(32768)
        for at,block in image.blobs:
            rom[at:at+len(block)]=block
        for sample,(at,_) in zip(packets,image.pointers):
            self.assertEqual(rom[at:at+len(sample.packed)],sample.packed)
        self.assertEqual(image.pointers[1][0],image.pointers[0][0]+4)
        self.assertTrue(all(at in (0x800,0x1400) for at,_ in image.blobs))
        self.assertEqual(image.end,(EVENTS+15600+3)&~3)

    def test_resume_uses_matching_bin_json_and_rejects_other_settings(self):
        path=Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod'
        mod=read_mod(path)
        tl=sequence(mod)
        cfg=replace(scope96(),end=.4,output_dither=True)
        options=[SampleSettings(bits=8) for _ in mod.samples]
        options[0]=SampleSettings(codec='vq16',bits=8,force_codec=True)
        options[1]=SampleSettings(bits=4)
        base=convert(mod,tl,cfg,options)
        original=[asdict(o) for o in options]
        base.report.update(encoder_objective='zimtohrli-presence',encoder_requested_samples=original)
        with tempfile.TemporaryDirectory() as directory:
            dest=Path(directory)/'saved.bin'
            save_result(base,dest)
            legacy=dict(base.report,settings=dict(base.report['settings']))
            for key in ('cartridge_target','size_kib'):
                del legacy['settings'][key]
            dest.with_suffix('.json').write_text(json.dumps(legacy))
            restored=matching_cartridge(dest,mod,tl,cfg,original)
            self.assertEqual(base.rom,restored.rom)
            self.assertEqual(base.events,restored.events)
            self.assertEqual([p.packed for p in base.prepared],[p.packed for p in restored.prepared])
            np.testing.assert_array_equal(render_result(base),render_result(restored))
            self.assertEqual(matching_cartridge(dest,mod,tl,replace(cfg,trace_depth=(cfg.trace_depth+1)%4),original).rom,base.rom)
            self.assertIsNone(matching_cartridge(dest,mod,tl,replace(cfg,gain=1.5),original))
            wrong=dict(base.report,rom_sha256='different')
            dest.with_suffix('.json').write_text(json.dumps(wrong))
            self.assertIsNone(matching_cartridge(dest,mod,tl,cfg,original))
            with self.assertRaises(ValueError):
                read_cartridge(dest,mod,tl,cfg)
