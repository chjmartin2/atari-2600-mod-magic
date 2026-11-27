import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from modmagic.convert import SampleSettings, Settings, plan_rom
from modmagic.fit import Candidate, fit_cartridge, frontier
from modmagic.openmpt_fit import _slice_bank, plan_bank
from modmagic.openmpt_output import at_playback_rate, record_cartridge
from modmagic.z_render import make_renderer
import test_optimize


class MasterFitTests(unittest.TestCase):
    def test_tonal_guard_respects_the_alternative_packet_byte_cost(self):
        def packet(size,z,tone,veto):
            return Candidate(SampleSettings(),size,dict(score=z,openmpt_values=[.1,.1,tone,1.,z],
                cue_guard_vetoes=[dict(role='tone')] if veto else []))
        safe=packet(20,.2,1.,False)
        loses_voice=packet(20,.1,3.,True)
        tiny=packet(10,.3,3.,True)
        self.assertEqual(frontier([safe,loses_voice,tiny]),[safe,tiny])

    def test_lower_resolution_master_can_select_lower_resolution_packet_at_2x(self):
        mod,timeline,options=test_optimize.OptimizeTests().fixture()
        settings=Settings(reference_mode='openmpt48',auto_fit=False,dual_volume=True,display_mode='scope96')
        low=list(options)
        low[0]=replace(low[0],bits=4)
        plan=plan_rom(mod,timeline,settings,low,True,sections=False)
        target=record_cartridge(plan_bank(timeline,settings,plan[0],plan[2],plan[3]),samples_per_frame=524)
        proof=dict(normalized_pcm_sha256='synthetic-test-source')
        with tempfile.TemporaryDirectory() as directory:
            mod.path=Path(directory)/'fixture.mod'
            mod.path.write_bytes(mod.samples[0].pcm.tobytes())
            for objective in ('zimtohrli-presence','zimtohrli','full','audible'):
                with self.subTest(objective=objective),patch('modmagic.openmpt_reference.load_reference',return_value=(target,proof)):
                    events=[]
                    fitted,report,bank=fit_cartridge(mod,timeline,settings,options,formats={('pcm',4),('pcm',8)},
                        max_divide=1,quality='best fit',playback_spf=524,objective=objective,
                        on_candidate=events.append,return_bank=True)
                    self.assertEqual(fitted[0].bits,4)
                    self.assertEqual(report['openmpt48_fit']['output_samples_per_frame'],524)
                    self.assertEqual(report['instruments'][0]['openmpt_values'],[0.]*5)
                    self.assertEqual(report['song_total_snr_db'],float('inf'))
                    np.testing.assert_array_equal(target,record_cartridge(bank,samples_per_frame=524))
                    points=[e for e in events if 'values' in e]
                    self.assertEqual({p['scope'] for p in points},{'fit:1','song'})
                    self.assertTrue(all(p['metric_set']=='openmpt48' for p in points))
                    self.assertTrue(any(p['values'][-1]>0 for p in points if p['scope']=='fit:1'))

    def test_mid_song_seek_matches_continuous_mixer_at_each_cadence(self):
        mod,timeline,options=test_optimize.OptimizeTests().fixture(loop=True)
        settings=Settings(auto_fit=False,dual_volume=True,display_mode='scope96')
        plan=plan_rom(mod,timeline,settings,options,True,sections=False)
        base=plan_bank(timeline,settings,plan[0],plan[2],plan[3])
        renderer=make_renderer()
        for spf in (131,262,524):
            for encore in (False,True):
                bank=at_playback_rate(base,spf,physical_encore=encore)
                continuous=renderer(bank)
                for first in (1,3,6,8):
                    with self.subTest(spf=spf,encore=encore,first=first):
                        excerpt=_slice_bank(bank,first,bank.frames)
                        np.testing.assert_array_equal(continuous[first*spf:],renderer(excerpt))
