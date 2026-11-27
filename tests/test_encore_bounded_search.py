from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from modmagic.convert import Prepared
from modmagic.encore_search import search
from modmagic.progress import Cancelled


class EncoreBoundedSearchTests(unittest.TestCase):
    def run_search(self,depth=0,checkpoint=lambda *_: None):
        ids=tuple(range(1,16))
        packets=[Prepared(np.ones(n,np.int16),bytes(n),n,8,1) for n in [1,*([24]*14),40000]]
        events=[(i,{0:(sid,16,1,10,0)}) for i,sid in enumerate(ids)]
        base=SimpleNamespace(prepared=packets,frames=16,events=events)
        def trial(factors):
            key=tuple(sorted(factors.items()))
            return SimpleNamespace(report={'rom_sha256':str(key)},key=key)
        planner=SimpleNamespace(base=base,source=dict(zip(ids,packets[1:])),eligible_ids=ids,trial=trial)
        def score(key,*,stop_on_veto):
            self.assertTrue(stop_on_veto)
            return dict(guard_vetoes=['attack'] if key==((1,2),) else [],z=.2)
        cmp=SimpleNamespace(count=524,physical_encore=True,scorer=SimpleNamespace(workers=3,gpu_name='test'),
                            measure_recording=score)
        known={}
        def commit(bank,label,value):
            self.assertFalse(value['guard_vetoes'])
            row=dict(whole_z=value['z'],guard_vetoes=[])
            known[bank.report['rom_sha256']]=row
            return row
        with patch('modmagic.encore_search.record_cartridge',side_effect=lambda bank,*a,**kw:bank.key):
            return search(planner,cmp,lambda bank:True,known,commit,.4,depth,checkpoint)

    def test_quick_capacity_and_cue_pruning(self):
        a=self.run_search()
        self.assertTrue(a['complete'])
        self.assertLessEqual(len(a['trials']),7)
        self.assertEqual(a['pruned']['instruments outside probe capacity'],1)
        self.assertEqual(a['pruned']['failed cue guard before whole-song scoring'],1)
        self.assertTrue(all(r['factors'].get(15,1)==1 for r in a['trials']))
        self.assertFalse(any(r['factors']=={1:4} for r in a['trials']))

    def test_parallel_results_are_committed_in_order(self):
        a=self.run_search(1)
        b=self.run_search(1)
        self.assertEqual(a['trials'],b['trials'])
        self.assertLessEqual(len(a['trials']),a['proposal_limit'])
        self.assertGreater(len(a['trials']),7)

    def test_cancel_propagates(self):
        def stop(*_): raise Cancelled()
        with self.assertRaises(Cancelled): self.run_search(checkpoint=stop)

    def test_deadline_retains_submitted_candidates(self):
        from modmagic.joint_optimize import SearchTimeUp
        def stop_before_third(fraction,message):
            if message.completed>=2: raise SearchTimeUp()
        audit=self.run_search(checkpoint=stop_before_third)
        self.assertFalse(audit['complete'])
        self.assertEqual(len(audit['trials']),2)

    def test_failed_links_return_verified_anchor_at_probe_limit(self):
        from unittest.mock import Mock
        from modmagic.tracker_optimize import _timed_interpolation_winner
        originals={k:SimpleNamespace(report={'rom_sha256':k}) for k in ('a','b','c')}
        rows={k:dict(rom_sha256=k,whole_z=i,guard_vetoes=[]) for i,k in enumerate(originals)}
        fit=Mock(sustained={'c'},rejections={})
        fit.accepts.return_value=False
        fit.check_timing.return_value={'passed':True}
        audit=dict(trials=[])
        fallback=(originals['c'],rows['c'],('verified player','verified bank'))
        chosen,_=_timed_interpolation_winner(None,audit,rows,originals,fit,None,fallback=fallback,link_limit=1)
        self.assertIs(chosen,fallback[0])
        self.assertEqual(fit.artifacts,fallback[2])
        self.assertEqual(fit.accepts.call_count,1)
        self.assertTrue(audit['timing_probe_limit_reached'])
