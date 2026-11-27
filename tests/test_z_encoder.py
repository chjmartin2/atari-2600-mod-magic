"""Regression checks for mixed-song vetoes, legal packing, and codec edits."""
from dataclasses import replace
import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.convert import Prepared, Result, SampleSettings, Settings, prepare
from modmagic import z_encoder as encoder
from modmagic.flex_trace import Book, Geometry
from validation.trace_region_formats import decode_pages


def pcm(value, size=8):
    return Prepared(np.full(size,value,np.int16),bytes([value])*size,size,8,1)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.options=[SampleSettings(bits=8),SampleSettings(bits=8)]
        self.sources=[SimpleNamespace(pcm=p.pcm,loop_start=0,loop_end=0) for p in (pcm(8),pcm(16))]
        self.mod=SimpleNamespace(samples=self.sources)
        self.timing=SimpleNamespace(ticks=[(0,[SimpleNamespace(sample=i,volume=32) for i in (1,2)])])
        self.settings=Settings(trace_sections=False)

    @staticmethod
    def build(prepared, options):
        used=32752+sum(len(p.packed) for p in prepared[1:])
        if used>32768:
            raise encoder.CandidateDoesNotFit('No room for the candidate')
        digest=hashlib.sha256(b''.join(p.packed for p in prepared)).digest()
        return Result(digest.ljust(32768,b'\0'),prepared,[],8,{'used_bytes':used},options)

    def run_search(self, proposals, evaluate, on_incumbent=None):
        seed=self.build([pcm(0),pcm(8),pcm(16)],self.options)
        with patch.object(encoder,'_sample_edits',proposals):
            outcome=encoder.optimize_z(self.mod,self.timing,self.settings,seed,
                                       build=self.build,evaluate=evaluate,depth=4,on_incumbent=on_incumbent)
        self.assertNotIn('z_optimization',seed.report)
        return seed,outcome,outcome.report['z_optimization']

    def test_full_mix_can_veto_an_apparent_passage_improvement(self):
        def proposals(mod,sid,settings,sample,opt,bank,depth):
            if sid==1:
                yield 'Attack edit',pcm(32),opt
        def evaluate(result,stage,ids):
            if result.prepared[1].packed[0]==32:
                return .1 if ids else .3
            return .2
        incumbents=[]
        seed,outcome,record=self.run_search(proposals,evaluate,
            lambda trial,ids=():incumbents.append((ids,trial.prepared[1].packed[0])))
        self.assertEqual(incumbents,[((),8),((1,),8),((1,),32)])
        self.assertEqual(outcome.rom,seed.rom)
        self.assertEqual(record['starting_distance'],record['distance'])
        self.assertTrue(record['trials'][0]['selected_locally'])
        self.assertFalse(record['trials'][0]['accepted_whole'])
        self.assertEqual(record['whole_evaluations'],2)

    def test_pair_saves_bytes_to_fund_an_otherwise_rejected_upgrade(self):
        def proposals(mod,sid,settings,sample,opt,bank,depth):
            if sid==1:
                yield 'Donor',pcm(3,4),opt
            if sid==2:
                yield 'Upgrade',pcm(17,12),opt
        def evaluate(result,stage,ids):
            values=tuple(p.packed[0] for p in result.prepared[1:])
            return {(3,16):.3,(3,17):.1,(8,16):.2}[values]
        _,outcome,record=self.run_search(proposals,evaluate)
        self.assertEqual(record['distance'],.1)
        self.assertEqual(record['occupied_bytes'],32768)
        self.assertEqual(tuple(p.packed[0] for p in outcome.prepared[1:]),(3,17))
        self.assertFalse(next(t for t in record['trials'] if t['proposal']=='Upgrade')['feasible'])
        self.assertTrue(next(t for t in record['trials'] if t['stage']=='allocation')['accepted_whole'])

    def test_shared_dictionary_protects_every_consumer(self):
        p=encoder._vq_seed(pcm(17,64))
        result=Result(b'',[pcm(0),p,p],[],0,{},self.options)
        self.assertEqual(encoder._bank_groups(result,{1}),[])
        self.assertEqual(encoder._bank_groups(result,{1,2})[0][2],(1,2))
        result.sample_settings=[self.options[0],replace(self.options[1],trace_reuse=True)]
        self.assertEqual(encoder._bank_groups(result,{1,2}),[])

    def test_introducing_a_section_adapts_compatible_held_descriptors_losslessly(self):
        wave=np.arange(-64,64,dtype=np.int16)
        bank=encoder._seed_bank(wave)
        trace=encoder._trace_seed(pcm(16,128),bank)
        book=Book(Geometry(2048,192,3),bank[:2048],encoder._books(bank)[192].skips)
        old=replace(trace,trace_book=book)
        options=[self.options[0],replace(self.options[1],locked=True)]
        initial=Result(bytes(32768),[pcm(0),old,old],[],0,{'used_bytes':12000},options)
        def proposals(mod,sid,settings,sample,opt,seed_bank,depth):
            yield 'Section descriptor',trace,opt
        def build(prepared,opts):
            self.assertIsInstance(prepared[2].trace_book,encoder.SectionBook)
            self.assertEqual(prepared[2].packed,old.packed)
            np.testing.assert_array_equal(prepared[2].pcm,old.pcm)
            return replace(initial,rom=bytes([1])*32768,prepared=prepared,sample_settings=opts)
        with patch.object(encoder,'_sample_edits',proposals):
            result=encoder.optimize_z(self.mod,self.timing,self.settings,initial,build=build,
                                      evaluate=lambda r,*_: .1 if r.rom[0] else .2)
        self.assertEqual(result.report['z_optimization']['distance'],.1)
        self.assertIs(initial.prepared[2].trace_book,book)

    def test_literal_section_can_round_trip_with_final_partial_page(self):
        wave=np.resize(np.arange(-120,120,dtype=np.int16),1193)
        source=SimpleNamespace(pcm=wave,loop_start=0,loop_end=0)
        opt=SampleSettings(bits=8,codec='pcm')
        current=prepare(source,opt)
        bank=encoder._seed_bank(wave)
        trace=encoder._trace_seed(current,bank)
        original_bytes=trace.packed
        proposals=list(encoder._section_edits(SimpleNamespace(samples=[source]),1,self.settings,
                                               trace,opt,4))
        self.assertIn('Page 1 to PCM8',[label for label,_,_ in proposals])
        self.assertIn('Page 2 to PCM4',[label for label,_,_ in proposals])
        for _,proposal,settings in proposals:
            self.assertEqual(settings.codec,'traceflex')
            self.assertEqual(settings.divide,1)
            self.assertEqual(len(proposal.pcm),len(wave))
            decoded=decode_pages(proposal.packed,len(wave),encoder._books(bank))
            np.testing.assert_array_equal(decoded,proposal.pcm)
        self.assertEqual(original_bytes,trace.packed)

    def test_native_alternate_reports_literal_codec_and_preserves_native_lock(self):
        opt=SampleSettings(bits=8,codec='native')
        mod=self.mod
        trial=list(encoder._sample_edits(mod,1,self.settings,pcm(0),opt,None,1))
        self.assertEqual((trial[0][1].bits,trial[0][2].codec,trial[0][2].divide),(8,'pcm',1))
        self.assertFalse(list(encoder._sample_edits(mod,1,self.settings,pcm(0),
                                                    replace(opt,force_codec=True),None,1)))


if __name__=='__main__':
    unittest.main()
