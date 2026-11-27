from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from modmagic.module import Module,Sample,Timeline,Voice
from modmagic.convert import Settings,SampleSettings,prepare,compile_events,plan_rom
from modmagic.playback_analysis import PlaybackAnalysis,prepare_for_song,indices,rewritten_sample_snr
from modmagic.audio import sample_rate,samples_per_frame,FPS
from modmagic.sample_codec import encode_weighted,decode


class PlaybackTests(unittest.TestCase):
    def test_rewritten_snr_attributes_a_split_note_to_original_voice_even_when_it_borrows_another_instrument(self):
        from modmagic.convert import Result, schedule_voice_events
        from modmagic.workbench_jobs import build_audio
        from unittest.mock import Mock, patch
        samples = [Sample('original', np.full(64, 40, dtype=np.int8), 64, 0, 0, 64),
                   Sample('donor', np.full(64, 20, dtype=np.int8), 64, 0, 0, 64)]
        mod = Module(Path('alias.mod'), 'alias', samples, [0], [])
        voices = (Voice(1, 2000, 64, 1), Voice(2, 3000, 64, 1), Voice(), Voice())
        timeline = Timeline([(0, voices)], [], 1., [], [])
        settings = Settings(auto_fit=False)
        options = [SampleSettings(bits=8), SampleSettings(bits=8)]
        packets = [prepare(s, o, reference=True) for s, o in zip(samples, options)]
        packets.insert(0, prepare(samples[0], replace(options[0], mute=True)))
        events, frames = schedule_voice_events(timeline, packets, settings)
        cut = frames // 2
        _, gain, _, step, _ = events[0][1][0]
        changes = {0: (2, gain * 2, 1, step, 6 << 16)}
        # Rewrite only channel zero. Channel one still plays the donor's original notes.
        chosen = Result(b'', packets, [*events, (cut, changes)], frames,
                        {'joint_event_schedule': 1, 'sample_analysis': [{'sample': 1}, {'sample': 2}]},
                        [replace(options[0], gain=.5), options[1]])
        self.assertEqual(rewritten_sample_snr(mod, timeline, settings, options, chosen),
                         {1: np.inf, 2: np.inf})
        changes[0] = (2, gain, 1, step, 6 << 16)
        expected = 10 * np.log10(4 * frames / (frames - cut))
        scores = rewritten_sample_snr(mod, timeline, settings, options, chosen)
        self.assertAlmostEqual(scores[1], expected)
        self.assertEqual(scores[2], np.inf)
        # The normal export job must use the requested source gain and the packed schedule.
        with patch('modmagic.convert.convert_optimized', return_value=chosen), \
                patch('modmagic.z_render.make_renderer', return_value=lambda r: r.prepared[1].pcm):
            built, _ = build_audio(mod, timeline, settings, options, Path('alias.bin'), chosen,
                                   None, False, None, False, progress=Mock())
        first, donor = built.report['sample_analysis']
        self.assertAlmostEqual(first['snr_db'], expected)
        self.assertFalse(first['snr_exact'])
        self.assertTrue(donor['snr_exact'])
        self.assertIsNone(donor['snr_db'])

    def test_batch_snr_matches_normal_fidelity_with_loops_offsets_and_muted_advancement(self):
        from modmagic.convert import Result, schedule_voice_events
        mod, timeline, options = self.fixture(loop=True)
        settings = Settings(start=.067, end=.31)
        changes = [replace(options[0], bits=4, divide=3), options[1]]
        analysis = PlaybackAnalysis(mod, timeline, settings, options, 0)
        packets = [analysis.base[0], prepare(mod.samples[0], changes[0]), prepare(mod.samples[1], changes[1])]
        events, frames = schedule_voice_events(timeline, packets, settings)
        actual = rewritten_sample_snr(mod, timeline, settings, options, Result(b'', packets, events, frames, {}, changes))
        prior = analysis.fidelity(changes[0], packets[1])['snr_db']
        self.assertAlmostEqual(actual[1], prior)

    def fixture(self,loop=False):
        pcm=np.rint(95*np.sin(np.arange(512)*.17)).astype(np.int8)
        samples=[Sample('tone',pcm,64,0,128 if loop else 512,512),
                 Sample('other',np.ones(320,dtype=np.int8)*30,64,0,320,320)]
        mod=Module(Path('trace.mod'),'trace',samples,[0],[])
        def voices(sid,freq,vol,trig,offset=0):
            return (Voice(sid,freq,vol,trig,offset),Voice(1,2400,37,1),Voice(),Voice())
        timeline=Timeline([(0,voices(1,8000,64,1)),(.03,voices(1,6000,0,1)),
            (.07,voices(1,12000,64,1)),(.09,voices(1,12000,64,2,120)),
            (.12,voices(2,3000,64,2)),(.15,voices(1,4200,64,2)),
            (.17,voices(1,3300,44,3,510)),(.2,voices(1,1600,64,4,900)),
            (.23,voices(1,1500,64,5))],[],.4,[],[])
        return mod,timeline,[SampleSettings(bits=8) for _ in samples]

    def oracle(self,analysis,option):
        base=list(analysis.base);base[1]=prepare(analysis.source,option,analysis.settings.filter)
        _,events,frames=compile_events(analysis.timeline,base,analysis.settings)
        changes=dict(events);spf=samples_per_frame(analysis.settings)
        output=np.zeros((4,frames*spf));hist=np.zeros(len(base[1].pcm))
        state=[(0,0,0)]*4;phase=[0]*4
        for f in range(frames):
            for ch,(sid,gain,trig,step,offset) in changes.get(f,{}).items():
                state[ch]=(sid,gain,step)
                if trig:phase[ch]=offset
            for t in range(spf):
                for ch,(sid,gain,step) in enumerate(state):
                    sm=base[sid];end=len(sm.pcm)<<16;loop=sm.loop_start<<16
                    while phase[ch]>=end and loop<end:phase[ch]-=end-loop
                    if phase[ch]<end:
                        if sid==1:
                            index=phase[ch]>>16;hist[index]+=gain*gain
                            output[ch,f*spf+t]=int(sm.pcm[index])*gain
                        phase[ch]+=step
                    if loop==end:phase[ch]=min(end,phase[ch])
        return hist,output

    def test_exact_maps_and_error_pairing_match_scalar_player(self):
        for loop in (False,True):
            for rate in (7867,15734):
                for start,end in ((0,0),(.067,.31)):
                    mod,tl,opts=self.fixture(loop)
                    settings=Settings(auto_fit=False,mixer_rate=rate,start=start,end=end)
                    analysis=PlaybackAnalysis(mod,tl,settings,opts,0)
                    for divisor in (1,3,7):
                        option=replace(opts[0],divide=divisor,bits=4)
                        sm,chunks,weights=analysis.trace(option)
                        expected,b=self.oracle(analysis,option)
                        np.testing.assert_array_equal(weights,expected)
                        _,a=self.oracle(analysis,analysis.reference_option)
                        candidate=analysis.prepared(option);error=0
                        for (pa,sa,ga,pb,sb,gb,n,attack),repeat in chunks.items():
                            ia,va=indices(pa,sa,n,analysis.reference);ib,vb=indices(pb,sb,n,sm)
                            x=analysis.reference.pcm[ia].astype(float)*ga*va
                            y=candidate.pcm[ib].astype(float)*gb*vb
                            error+=float((x-y)@(x-y))*repeat
                        self.assertEqual(error,float(np.sum((a-b)**2)))

    def test_rare_low_note_adds_previously_unread_points(self):
        mod,_,opts=self.fixture();settings=Settings(auto_fit=False)
        rate=sample_rate(settings)
        def voices(freq,trig):return (Voice(1,freq,64,trig),Voice(),Voice(),Voice())
        fast=Timeline([(0,voices(rate*2,1))],[],.1,[],[])
        rare=Timeline([(0,voices(rate*2,1)),(.08,voices(rate/2,2))],[],.1,[],[])
        w1=PlaybackAnalysis(mod,fast,settings,opts,0).trace(opts[0])[2]
        w2=PlaybackAnalysis(mod,rare,settings,opts,0).trace(opts[0])[2]
        self.assertFalse(np.any(w1[1::2]));self.assertTrue(np.any(w2[1::2]))

    def test_weighted_vq_ignores_unheard_values_and_is_deterministic(self):
        rng=np.random.default_rng(3);a=rng.integers(-128,128,4096,dtype=np.int8)
        w=np.zeros(4096,dtype='<f4');w[::2]=1
        b=a.copy();b[1::2]=rng.integers(-128,128,2048,dtype=np.int8)
        encoded=encode_weighted(a.tobytes(),w.tobytes())
        self.assertEqual(encoded,encode_weighted(b.tobytes(),w.tobytes()))
        self.assertEqual(len(decode(encoded,4096)),4096)
        encode_weighted.cache_clear()
        self.assertEqual(encoded,encode_weighted(a.tobytes(),w.tobytes()))

    def test_export_and_audition_share_weighted_preparation(self):
        from modmagic.sample_preview import audition
        mod,tl,opts=self.fixture();settings=Settings(auto_fit=False)
        opts[0]=replace(opts[0],codec='vq16',vq_usage=True)
        prepared=prepare_for_song(mod,tl,settings,opts,0)
        plan=plan_rom(mod,tl,settings,opts,True)
        self.assertEqual(prepared.packed,plan[0][1].packed)
        preview=audition(mod.samples[0],opts[0],atari=True,prepared=prepared)
        self.assertEqual(preview[2].packed,plan[0][1].packed)

    def test_excerpt_restores_tail_in_preview_and_export(self):
        mod,tl,opts=self.fixture();settings=Settings(auto_fit=False,start=.09,end=.3)
        opts[0]=replace(opts[0],codec='vq16',vq_usage=True,tail_limit=240)
        prepared=prepare_for_song(mod,tl,settings,opts,0)
        plan=plan_rom(mod,tl,settings,opts,True)
        self.assertEqual(len(prepared.pcm),512)
        self.assertEqual(prepared.packed,plan[0][1].packed)

    def test_fidelity_uses_the_cartridge_packet_geometry(self):
        mod,tl,opts=self.fixture()
        analysis=PlaybackAnalysis(mod,tl,Settings(auto_fit=False),opts,0)
        shortened=replace(opts[0],divide=3,tail_limit=180)
        packet=analysis.prepared(shortened)
        analysis.trace(opts[0])
        expected=analysis.fidelity(shortened,packet)
        actual=analysis.fidelity(opts[0],packet)
        self.assertEqual(actual,expected)
        self.assertEqual(actual['stored_points'],len(packet.pcm))

    def test_silence_immediate_stop_and_unheard_damage(self):
        mod,tl,opts=self.fixture();settings=Settings(auto_fit=False)
        empty=Timeline([],[],0,[],[],stopped=True)
        analysis=PlaybackAnalysis(mod,empty,settings,opts,0)
        self.assertEqual(analysis.fidelity(opts[0])['used_points'],0)
        # An unheard tail must not penalize otherwise identical played audio.
        tl=replace(tl,ticks=tl.ticks[:1],duration=1/FPS)
        analysis=PlaybackAnalysis(mod,tl,settings,opts,0)
        p=analysis.prepared(opts[0]);p.pcm[analysis.trace(opts[0])[2]==0]=127
        self.assertEqual(analysis.fidelity(opts[0],p)['played_error'],0)

    def test_filter_retains_neighbors_even_when_not_directly_read(self):
        mod,tl,opts=self.fixture();settings=Settings(auto_fit=False)
        mod.samples[0].pcm[:]=0;mod.samples[0].pcm[1]=127
        rate=sample_rate(settings)
        tl=Timeline([(0,(Voice(1,rate*4,64,1),Voice(),Voice(),Voice()))],[],.04,[],[])
        analysis=PlaybackAnalysis(mod,tl,settings,opts,0)
        self.assertEqual(analysis.trace(opts[0])[2][1],0)
        option=replace(opts[0],divide=4)
        self.assertGreater(analysis.prepared(option).pcm[0],0)
        self.assertEqual(mod.samples[0].pcm[1],127)

    def test_large_source_can_be_analyzed_but_not_exported_at_full_rate(self):
        mod,tl,opts=self.fixture();settings=Settings(auto_fit=False)
        mod.samples[0]=Sample('long',np.tile(mod.samples[0].pcm,140),64,0,71680,71680)
        opts[0]=replace(opts[0],divide=2,codec='vq16',vq_usage=True)
        analysis=PlaybackAnalysis(mod,tl,settings,opts,0)
        self.assertEqual(len(analysis.reference.pcm),71680)
        self.assertEqual(len(analysis.prepared(opts[0]).pcm),35840)
        with self.assertRaisesRegex(ValueError,'65,535'):
            prepare(mod.samples[0],replace(opts[0],divide=1,codec='pcm'))


if __name__=='__main__':unittest.main()
