"""Mixed cue phase continuity, policy constraints and verified whole-song acceptance."""
from dataclasses import asdict,replace
import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.convert import Prepared,Result,SampleSettings,Settings,render_result,schedule_voice_events
from modmagic.dac import DUAL
from modmagic.module import Timeline,Voice
from modmagic.z_encoder import CandidateDoesNotFit
from modmagic.z_refine import Edit, _proposals, _feedback_pcm4, _fidelity_branch, _fixed_points, refine_z
from modmagic.z_refine_cues import CueMix,changed_ticks,cue_spans
from modmagic.z_refine_vq import refit_shapes
from modmagic import sample_codec


def packet(values,loop=None):
    values=np.asarray(values,np.int16)
    return Prepared(values,values.astype(np.int8).tobytes(),len(values) if loop is None else loop,8,1)


class CueTests(unittest.TestCase):
    def test_pcm4_feedback_represents_faint_signal_without_changing_storage(self):
        source=np.full(125,6,np.int16)
        sm=replace(packet(source),bits=4)
        ordinary=_fixed_points(sm,source.astype(float))
        revised=_fixed_points(sm,_feedback_pcm4(source))
        self.assertFalse(ordinary.pcm.any())
        self.assertEqual(len(ordinary.packed),len(revised.packed))
        self.assertLess(abs(revised.pcm.mean()-source.mean()),2.)
        self.assertEqual(set(revised.pcm),{0,16})
        self.assertFalse(_feedback_pcm4(np.zeros(125)).any())

    def test_repeated_tracker_state_compression_preserves_excerpt_and_retriggers(self):
        v = Voice(1, 5000, 30, 1, 0)
        snapshots = [(v, Voice(), Voice(), Voice())]*4
        snapshots += [(replace(v, trigger=2), *snapshots[0][1:])]*3
        snapshots += [(replace(v, trigger=2, offset=3), *snapshots[0][1:])]*4
        timeline = Timeline([(i*.004, voices) for i, voices in enumerate(snapshots)], [], .05, [], [])
        reduced = changed_ticks(timeline)
        self.assertEqual(len(reduced.ticks),3)
        for start in (0., .009, .017):
            opts = Settings(start=start)
            prepared = [packet([0]), packet(np.arange(50), 10)]
            self.assertEqual(schedule_voice_events(reduced, prepared, opts),
                             schedule_voice_events(timeline, prepared, opts))

    def test_skipped_prefix_keeps_loop_and_one_shot_phase(self):
        opts=Settings(output_dither=False,dual_volume=True,mixer_rate=15734)
        prepared=[packet([0]),packet(np.arange(-10,30)*3,19),packet(np.arange(40,-20,-6))]
        events=[(0,{0:(1,61,1,134815,3<<16),1:(2,21,1,65210,0)}),
                (8,{0:(1,32,0,90154,0),1:(1,24,0,61983,0)}),
                (37,{0:(2,31,1,50110,0)}),(43,{0:(1,32,0,70111,0)})]
        meta={'samples_per_frame':64,'settings':asdict(opts)}
        base=Result(b'',prepared,events,64,meta,[])
        spans=((2,111),(510,750),(1595,2151),(2371,3500))
        mapped=CueMix(1,prepared,events,spans,base,opts)
        for sm in (prepared[1],packet(prepared[1].pcm//2,19)):
            changed=[prepared[0],sm,prepared[2]]
            exact=DUAL.pcm8(render_result(replace(base,prepared=changed)))
            for (a,b),clip in zip(spans,mapped.pcm8(sm)):
                np.testing.assert_array_equal(exact[a:b],clip)

    def test_anchors_include_sustained_instrument_and_clamp_excerpt(self):
        groups=cue_spans([(0.,.5),(.1,.3),(4.,12.)],1000,100.,limit=6)
        self.assertIn((784,884),groups)
        self.assertTrue(all(0<=a<b<=1000 for a,b in groups))
        self.assertEqual(cue_spans([(0.,.2)],7,100.,limit=6),((0,7),))


class FakeScores:
    original=np.zeros(100,np.int8)
    rate=100.
    _segments={1:((0.,1.),),2:((0.,1.),)}
    def __init__(self,distances):
        self.distances=distances
    @staticmethod
    def key(result):
        return tuple(int(p.pcm[0]) for p in result.prepared[1:])
    def __call__(self,result,*ignored):
        return self.distances[self.key(result)][0]
    def presence(self,result):
        return self.distances[self.key(result)][1]
    @staticmethod
    def presence_accepts(candidate,before):
        return candidate<=before
    def preserves(self,before,after):
        return self.presence(after)<=self.presence(before)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.opts=[SampleSettings(bits=8),SampleSettings(bits=8)]
        self.s=[packet([0]),packet([4]*8),packet([5]*8)]
        self.mod=SimpleNamespace(samples=[SimpleNamespace(pcm=x.pcm,loop_start=0,loop_end=0) for x in self.s[1:]])
        self.tl=SimpleNamespace()
        self.settings=Settings()
    def build(self,ps,opts):
        used=32752+sum(len(p.packed) for p in ps[1:])
        if used>32768:raise CandidateDoesNotFit('Too large')
        digest=hashlib.sha256(b''.join(p.packed for p in ps)).digest()
        return Result(digest.ljust(32768,b'\0'),ps,[],1,{'used_bytes':used},opts)
    def run_with(self,by_sid,evaluate):
        inc=self.build(self.s,self.opts)
        with patch('modmagic.z_refine._screen',side_effect=lambda *args:by_sid[args[5]]):
            out=refine_z(self.mod,self.tl,self.settings,inc,build=self.build,evaluate=evaluate)
        return inc,out
    def test_both_guards_and_locked_options(self):
        self.opts[1]=replace(self.opts[1],locked=True)
        first=Edit(1,self.opts[0],packet([7]*8),0,rank=-1)
        second=Edit(1,self.opts[0],packet([8]*8),0)
        scores=FakeScores({(4,5):(.1,.1),(7,5):(.09,.11),(8,5):(.12,.09)})
        inc,out=self.run_with({1:([first,second],[])},scores)
        self.assertEqual(inc.rom,out.rom)
        self.assertEqual(out.report['z_refinement']['presence_vetoes'],1)
        self.assertNotIn('z_refinement',inc.report)
        self.assertIs(out.sample_settings[1],self.opts[1])
    def test_pair_can_fit_and_improve_when_individual_recipient_overflows(self):
        up=Edit(1,self.opts[0],packet([7]*12),4,rank=-.5)
        donate=Edit(2,self.opts[1],packet([9]*4),-4,rank=.1)
        scores=FakeScores({(4,5):(.1,.1),(7,9):(.08,.08),(4,9):(.11,.12)})
        _,out=self.run_with({1:([up],[]),2:([donate],[donate])},scores)
        self.assertEqual(FakeScores.key(out),(7,9))
        self.assertEqual(out.report['used_bytes'],32768)
        self.assertEqual(out.report['song_zimtohrli_dtw_distance'],.08)

    def test_silent_source_gets_an_independent_audition_before_joint_edits(self):
        self.s[1]=packet([0]*8)
        self.mod.samples[0]=SimpleNamespace(pcm=np.full(8,70),loop_start=0,loop_end=0)
        native=replace(packet([9]*8),bits=4)
        rescue=Edit(1,replace(self.opts[0],bits=4,gain=1.125),native,0)
        other=Edit(2,self.opts[1],packet([8]*8),0,rank=-.15)
        scores=FakeScores({(0,5):(.10,.10),(9,5):(.08,.08),(9,8):(.09,.09)})
        _,out=self.run_with({1:([rescue],[]),2:([other],[])},scores)
        self.assertEqual(FakeScores.key(out),(9,5))
        audit=out.report['z_refinement']
        self.assertEqual(audit['silent_instruments'],[1])
        self.assertEqual(audit['accepted'][0]['stage'],'restore silent instrument')

    def test_collective_section_allocation_retries_packed_overflow_and_keeps_curves_transient(self):
        def screen(*args):
            args[-1][args[5]]={'private_curve':object()}
            return [],[]
        bigger={1:packet([7]*12),2:packet([9]*8)}
        fits={1:packet([7]*8),2:packet([9]*8)}
        scores=FakeScores({(4,5):(.10,.10),(7,9):(.08,.09)})
        with patch('modmagic.z_refine._screen',side_effect=screen), \
                patch('modmagic.z_section_allocate.combine_section_curves',side_effect=[bigger,fits]) as plan:
            result=refine_z(self.mod,self.tl,self.settings,self.build(self.s,self.opts),
                            build=self.build,evaluate=scores)
        self.assertEqual([call.kwargs['reserve_bytes'] for call in plan.mock_calls],[0,64])
        self.assertEqual(FakeScores.key(result),(7,9))
        self.assertEqual(result.report['z_refinement']['infeasible_builds'],1)
        self.assertNotIn('private_curve',json.dumps(result.report))
    def test_nonpower_divisor_and_rate_gain_search_respect_codec(self):
        sm=packet(np.resize(np.array([-112,112],np.int16),1200))
        self.mod.samples[0]=SimpleNamespace(pcm=sm.pcm,loop_start=0,loop_end=0)
        opts=[replace(self.opts[0],codec='pcm',force_codec=True,divide=6),self.opts[1]]
        seed=Result(b'',[self.s[0],replace(sm,divide=6),self.s[2]],[],1,{},opts)
        edits=list(_proposals(self.mod,self.tl,self.settings,seed,1,True,1,None))
        self.assertTrue(all(e.option.force_codec and e.option.codec=='pcm' for e in edits))
        self.assertTrue(any(e.sample.divide==5 for e in edits))
        self.assertTrue(any((e.sample.divide,e.option.gain,e.sample.bits)==(1,1.125,4) for e in edits))

    def test_second_allocation_path_preserves_a_cost_donor(self):
        # The cheapest first-instrument path temporarily loses 1% in whole Z.
        # It alone can fit the second change, which improves the final song.
        opts=[SampleSettings(bits=8),SampleSettings(bits=8)]
        state=self.build(self.s,opts)
        donate=Edit(1,opts[0],packet([6]*4),-4)
        receive=Edit(2,opts[1],packet([7]*12),4)
        scores=FakeScores({(4,5):(.20,.1),(6,5):(.202,.1),(6,7):(.185,.09)})
        stats=dict(starting_distance=.20,starting_presence=.1,build_attempts=0,
                   infeasible_builds=0,presence_vetoes=0,whole_proposals=0,
                   whole_proposal_limit=0,trials=[],accepted=[])
        winner,z,p=_fidelity_branch(self.mod,state,(state,.2,.1),{1:[donate],2:[receive]},
                                    self.build,scores,stats,None,1)
        self.assertEqual(FakeScores.key(winner),(6,7))
        self.assertEqual((z,p),(.185,.09))

    def test_fixed_geometry_vq_refits_preserve_selectors_or_dictionary(self):
        # A final partial codeword exercises the encoder's odd sample length.
        pcm=np.rint(72*np.sin(np.arange(117)*.3)).astype(np.int16)
        raw=sample_codec.encode(pcm.astype(np.int8).tobytes())
        sm=Prepared(sample_codec.decode(raw,len(pcm)),raw,51,16,3)
        fitted=_fixed_points(sm,pcm.astype(float)*.85)
        self.assertEqual(fitted.packed[:256],raw[:256])
        candidates=list(refit_shapes(sm,pcm))
        self.assertTrue(candidates)
        for label,p in candidates:
            self.assertEqual((p.loop_start,p.divide,len(p.packed)),(51,3,len(raw)))
            self.assertEqual(p.packed[256:],raw[256:])
            self.assertEqual(p.packed[:16],raw[:16])
            np.testing.assert_array_equal(p.pcm,sample_codec.decode(p.packed,len(pcm)))
