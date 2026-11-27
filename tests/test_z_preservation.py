from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from modmagic.convert import Prepared,SampleSettings,Settings
from modmagic.z_cartridge import _pack_streams
from modmagic.z_context import ZRenderScorer
from modmagic.z_restart import restart_options


class PreservationTests(unittest.TestCase):
    def test_a_shrinking_instrument_cannot_pay_for_improvements_elsewhere(self):
        wave=np.array([1,-2,3,-4],np.int16)
        before=Prepared(wave,b'1234',4,8,1)
        after=replace(before,packed=b'12',pcm=wave*2)
        a=SimpleNamespace(prepared=[None,before,before])
        b=SimpleNamespace(prepared=[None,after,before])
        scorer=ZRenderScorer.__new__(ZRenderScorer)
        scorer._segments={1:(),2:()}
        scorer.presence_details=lambda r:{0:.1,1:.2,2:.4} if r is a else {0:.05,1:.21,2:.15}
        self.assertFalse(scorer.preserves(a,b))
        scorer.presence_details=lambda r:{0:.1,1:.2,2:.4} if r is a else {0:.05,1:.19,2:.15}
        self.assertTrue(scorer.preserves(a,b))
        b.prepared[1]=replace(after,pcm=np.full(4,2,dtype=np.int16))
        self.assertFalse(scorer.preserves(a,b))

    def test_stale_held_control_start_gets_one_retry_with_manual_settings_intact(self):
        user=SampleSettings(bits=4,divide=4,normalize=True,gain=1.25,trim=128,priority=2.)
        lock=replace(user,locked=True)
        muted=replace(user,mute=True)
        pcm=np.array([1,-1],np.int16)
        packet=Prepared(pcm,b'12',2,4,4)
        seed=SimpleNamespace(report={'event_approximation':{'profile':'row-exact'},
                            'sample_analysis':[{'sample':1,'stored_points':2}]},
                            sample_settings=[user,lock,muted],prepared=[None,packet,packet,packet])
        opts=restart_options(seed,Settings(),225,.02,.0199)
        self.assertEqual(opts,[replace(user,bits=8,divide=1),lock,muted])
        self.assertIsNone(restart_options(seed,Settings(),225,.02,.01))
        seed.report['z_restart']={'attempted':True,'depth':1}
        self.assertIsNone(restart_options(seed,Settings(),30,.02,.0199))

    def test_region_packing_can_exchange_which_packet_occupies_a_small_gap(self):
        sizes=(8,6,5,4,2)
        holes=((100,110),(200,207),(300,308))
        locations=_pack_streams(sizes,holes)
        self.assertIsNotNone(locations)
        spans=sorted((a,a+n) for a,n in zip(locations,sizes))
        self.assertTrue(all(any(lo<=a<b<=hi for lo,hi in holes) for a,b in spans))
        self.assertTrue(all(b<=c for (_,b),(c,_) in zip(spans,spans[1:])))
        self.assertIsNone(_pack_streams(sizes+(1,),holes))
