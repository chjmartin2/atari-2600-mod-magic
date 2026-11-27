"""Song-aware cuts must preserve every audible use, including silent advance."""
from dataclasses import asdict, replace
from pathlib import Path
import unittest
import numpy as np

from modmagic.module import Module, Sample, Timeline, Voice
from modmagic.convert import Settings, SampleSettings, Prepared, Result, prepare, compile_events, render_result
from modmagic.optimize import find_tail_limit, optimize_sample, quality_metrics
from build_demo import SAMPLE_RATE


class OptimizeTests(unittest.TestCase):
    def fixture(self,loop=False):
        pcm=np.rint(105*np.sin(np.arange(4096)*2*np.pi/173)).astype(np.int8)
        sample=Sample('long tone',pcm,64,0,3000 if loop else 4096,4096)
        blank=Sample('',np.zeros(0,dtype=np.int8),0,0,0,0)
        mod=Module(Path('synthetic.mod'),'tail test',[sample]+[blank]*30,[0],[])
        def voices(freq,vol,trigger,offset=0):
            return (Voice(1,freq,vol,trigger,offset),Voice(),Voice(),Voice())
        timeline=Timeline([(0,voices(5000,64,1)),(.03,voices(2000,0,1)),
            (.07,voices(12000,64,1)),(.09,voices(12000,64,2,120)),
            (.12,voices(7000,0,2,120)),(.14,voices(9000,64,2,120))],[],.18,[],[])
        return mod,timeline,[SampleSettings(bits=8) for _ in range(31)]

    def render(self,mod,timeline,options,settings=None):
        settings=settings or Settings(mixer_rate=7867, auto_fit=False)
        prepared=[Prepared(np.zeros(1,dtype=np.int16),b'\x88',1,4,1)]+[
            prepare(s,o,settings.filter) for s,o in zip(mod.samples,options)]
        _,events,frames=compile_events(timeline,prepared,settings)
        return render_result(Result(b'',prepared,events,frames,{},[]))

    def test_safe_cut_preserves_filtered_audio_across_all_divisors(self):
        mod,timeline,options=self.fixture()
        cutoff=find_tail_limit(mod,timeline,0,options)
        self.assertLess(cutoff,4096)
        self.assertGreater(cutoff,750,'Must include data reached after silent advance and offset retrigger')
        for divisor in range(1,17):
            before=[replace(o,divide=divisor) for o in options]
            after=[replace(o) for o in before]; after[0].tail_limit=cutoff
            np.testing.assert_array_equal(self.render(mod,timeline,before),self.render(mod,timeline,after),err_msg=f'/{divisor}')

    def test_positive_quiet_volume_and_changed_pitch_preserve_tail(self):
        mod,_,options=self.fixture()
        timeline=Timeline([(0,(Voice(1,8000,0,1),Voice(),Voice(),Voice())),
            (.2,(Voice(1,8000,1,1),Voice(),Voice(),Voice()))],[],.3,[],[])
        cutoff=find_tail_limit(mod,timeline,0,options)
        self.assertGreater(cutoff,2300,'Quiet volume must count even when low master gain rounds it to zero')
        after=[replace(o) for o in options]; after[0].tail_limit=cutoff
        np.testing.assert_array_equal(self.render(mod,timeline,options,Settings(mixer_rate=7867, gain=4)),self.render(mod,timeline,after,Settings(mixer_rate=7867, gain=4)))

    def test_preserved_loop_is_not_trimmed(self):
        mod,timeline,options=self.fixture(loop=True)
        self.assertEqual(find_tail_limit(mod,timeline,0,options),4096)
        proposal=optimize_sample(mod,timeline,Settings(mixer_rate=7867),options,0)
        self.assertEqual(proposal.option.tail_limit,0)
        self.assertTrue(proposal.option.preserve_loop)

    def test_proposal_preserves_source_and_options_and_uses_integer_divisors(self):
        mod,timeline,options=self.fixture(); source=mod.samples[0].pcm.copy()
        original=[asdict(o) for o in options]
        proposal=optimize_sample(mod,timeline,Settings(mixer_rate=7867),options,0)
        self.assertTrue(proposal.changed)
        self.assertLess(proposal.after_bytes,proposal.before_bytes)
        self.assertLessEqual(proposal.option.divide,16)
        self.assertGreater(proposal.option.tail_limit,0)
        self.assertEqual([asdict(o) for o in options],original)
        np.testing.assert_array_equal(mod.samples[0].pcm,source)
        self.assertIn('spectral_error',proposal.quality)

    def test_excerpt_does_not_create_song_specific_tail_cut(self):
        mod,timeline,options=self.fixture()
        proposal=optimize_sample(mod,timeline,Settings(mixer_rate=7867, start=.07,end=.15),options,0)
        self.assertEqual(proposal.option.tail_limit,0)
        self.assertTrue(any('Excerpt' in reason for reason in proposal.reasons))

    def test_repeated_optimize_does_not_accumulate_quality_loss(self):
        mod,timeline,options=self.fixture()
        first=optimize_sample(mod,timeline,Settings(mixer_rate=7867),options,0)
        self.assertGreater(first.option.divide,1)
        options[0]=first.option
        again=optimize_sample(mod,timeline,Settings(mixer_rate=7867),options,0)
        self.assertEqual(again.option,first.option)
        self.assertFalse(again.changed)

    def test_short_loop_rejects_unplayable_divisor(self):
        mod,_,options=self.fixture(loop=True)
        mod.samples[0]=Sample('steady loop',np.full(80,100,dtype=np.int8),64,0,63,80)
        timeline=Timeline([(0,(Voice(1,16*SAMPLE_RATE,64,1),Voice(),Voice(),Voice()))],[],.1,[],[])
        proposal=optimize_sample(mod,timeline,Settings(mixer_rate=7867),options,0)
        self.assertLess(proposal.option.divide,16,'/16 would have a one-point loop and one-point step')
        options[0]=proposal.option
        self.render(mod,timeline,options)  # compile_events validates the loop bound

    def test_quality_detects_equal_energy_different_timbre(self):
        n=np.arange(4096)
        a=np.rint(100*np.sin(2*np.pi*n/64)).astype(np.int16)
        b=np.rint(100*np.sin(2*np.pi*n/32)).astype(np.int16)
        metrics=quality_metrics(Prepared(a,b'',4096,8,1),Prepared(b,b'',4096,8,1))
        self.assertAlmostEqual(metrics['rms_ratio'],1,places=2)
        self.assertGreater(metrics['spectral_error'],1)
        self.assertGreater(metrics['signal_error'],1)


if __name__=='__main__': unittest.main()
