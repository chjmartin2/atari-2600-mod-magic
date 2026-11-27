from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from modmagic.encore_arm.fit import PhysicalFit
from modmagic.encore_arm.pack import BANK_HEADER_BYTES, BANK_SIZE, EncoreCapacityError, _split_packets
from modmagic.encore_arm.placement import coaccess_order
from modmagic.tracker_optimize import _repack_budgets


class EncoreRateRepackTests(unittest.TestCase):
    def test_coaccess_layout_shares_sectors_and_stores_each_fragment_once(self):
        bank=bytearray(BANK_SIZE)
        first=BANK_HEADER_BYTES//128
        payload=b''.join(bytes([i])*128 for i in [1,2,3,4,5,6,7,8,1])
        bank[BANK_HEADER_BYTES:BANK_HEADER_BYTES+len(payload)]=payload
        groups=[(first+i,) for i in range(9)]
        groups+=20*[(first+8,first+4,first+2,first+6),(first+1,first+3,first+5,first+7)]
        order=coaccess_order(bank,groups)
        end,mapping=_split_packets(bank,[(BANK_HEADER_BYTES,)],[payload],order)
        self.assertEqual(end-BANK_HEADER_BYTES,1024)
        self.assertEqual(mapping[8],mapping[0])
        self.assertEqual(len({mapping[i]//4 for i in [0,2,4,6]}),1)
        self.assertEqual(len({mapping[i]//4 for i in [1,3,5,7]}),1)
        self.assertEqual(payload,b''.join(bank[i*128:(i+1)*128] for i in mapping))

    def test_quick_tries_larger_playable_bank_before_freezing_low_budget_baseline(self):
        def candidate(size):
            return size,SimpleNamespace(report={'rom_sha256':size})
        sustained=set()
        first=None
        for size,_ in _repack_budgets(429056,7680,0,candidate,sustained):
            if size<=16384:
                sustained.add(size)
                if first is None:
                    first=size
        self.assertEqual(first,16384)

    def test_quick_recovers_playable_budget_between_unsuccessful_coarse_probes(self):
        tried=[]
        sustained=set()
        def candidate(size):
            tried.append(size)
            return size,SimpleNamespace(report={'rom_sha256':size})
        for size,_ in _repack_budgets(196608,8192,0,candidate,sustained):
            if size==131072:
                sustained.add(size)
        self.assertIn(8192,tried)
        self.assertLess(tried.index(8192),tried.index(131072))
        self.assertEqual(sustained,{131072})
        self.assertEqual(len(set(tried)),len(tried))

    def test_fragments_share_bytes_across_instruments_and_keep_partial_tail(self):
        bank = bytearray(BANK_SIZE)
        a, b = b'a'*128, b'b'*128
        first = BANK_HEADER_BYTES//128
        used, mapping = _split_packets(bank, [(BANK_HEADER_BYTES,), (BANK_HEADER_BYTES+512,)],
                                       [a+b, b+b'x'], [first+4,first,first+5])
        self.assertEqual(mapping[:2], [first+1,first])
        self.assertEqual(mapping[4:], [first,first+2])
        self.assertEqual(bank[BANK_HEADER_BYTES:BANK_HEADER_BYTES+384], b+a+b'x'+bytes(127))
        self.assertEqual(used, BANK_HEADER_BYTES+512)

    def test_slow_card_failure_is_retried_and_cannot_be_saved(self):
        with TemporaryDirectory() as tmp:
            fit = PhysicalFit(Path(tmp),'2x',524,None,32,None)
            fit.enforce_timing = True
            def compile_bank(bank,progress):
                fit.selected = bank.report['rom_sha256']
                fit.artifacts = ({'bank':'BANK.BIN','sample_layout':'linear','placement':{
                    'nominal':{'missed_pairs':0},'slow_card':{'missed_pairs':int(fit.selected=='a')}}},
                    b'player',b'bank')
            a,b = (SimpleNamespace(report={'rom_sha256':key},frames=60) for key in 'ab')
            output=Path(tmp)/'test.CU'
            with patch('modmagic.encore_arm.fit.check_layout'), patch.object(fit,'compile',compile_bank), \
                 patch.object(fit,'check_timing',return_value={'passed':True,'status':'Measured'}) as verify:
                self.assertFalse(fit.accepts(a,None,link=True))
                with self.assertRaisesRegex(EncoreCapacityError,'slower sector reads'):
                    fit.save(a,output,None)
                self.assertFalse(output.exists())
                self.assertTrue(fit.accepts(b,None,link=True))
                report=fit.save(b,output,None)
                self.assertEqual(report['rate_optimization']['selected'],'b')
                verify.assert_called_once_with(b,None)
