import unittest
import numpy as np
from modmagic.module import Sample, Timeline, Voice, CLOCK
from modmagic.convert import SampleSettings, Prepared, Result, Settings, prepare, render_result, schedule_voice_events
from modmagic.sample_preview import audition, sample_info
from modmagic.audio import FPS
from build_demo import SAMPLE_RATE


class SamplePreviewTests(unittest.TestCase):
    def sample(self,loop=False):
        pcm=np.rint(np.sin(np.arange(2048)*2*np.pi/60)*120).astype(np.int8)
        return Sample('audition',pcm,64,0,512 if loop else 2048,2048)

    def test_one_shot_preserves_duration_after_downsampling(self):
        sample=self.sample()
        original,rate,_,_=audition(sample,SampleSettings())
        for divide in (1,2,3,5,7,8,15,16):
            pcm,hz,prepared,info=audition(sample,SampleSettings(divide=divide),atari=True,mixer_rate=7867)
            self.assertEqual(hz,round(SAMPLE_RATE))
            self.assertLess(abs(len(pcm)/hz-len(original)/rate),.001)
            self.assertEqual(info['explicitly_trimmed'],0)
            self.assertEqual(info['loop_tail_removed'],0)

    def test_atari_audition_matches_isolated_rom_reference(self):
        sample=self.sample(loop=True)
        for bits,codec in ((4,'pcm'),(8,'pcm'),(8,'vq16')):
            pcm,rate,p,_=audition(sample,SampleSettings(bits=bits,codec=codec),atari=True,mixer_rate=7867)
            step=round(CLOCK/428/p.divide/SAMPLE_RATE*65536)
            silent=Prepared(np.zeros(1,dtype=np.int16),b'\x88',1,4,1)
            events=[(0,{0:(1,16,1,step,0)})]
            result=Result(b'', [silent,p], events, (len(pcm)+130)//131, {'output_rate':SAMPLE_RATE,'samples_per_frame':131}, [])
            np.testing.assert_array_equal(pcm,render_result(result)[:len(pcm)])
            self.assertLess(abs(len(pcm)/rate-3),.001)

    def test_processed_loop_matches_cartridge_mixer_at_each_physical_rate(self):
        # Finetune +3 and divisor /2 make the half-rate pitch word round
        # differently on the two cartridges. Play long enough to cross the
        # loop seam many times and expose even a one-bit pitch-word error.
        sample=Sample('loop', np.random.default_rng(19).integers(-128,128,256,dtype=np.int8),
                      volume=57,finetune=3,loop_start=78,loop_end=194)
        options=SampleSettings(bits=8,divide=2)
        duration=24/FPS
        frequency=CLOCK/428*2**(sample.finetune/96)
        voices=(Voice(1,frequency,sample.volume,1),Voice(),Voice(),Voice())
        timeline=Timeline([(0.,voices)],[],duration,[],[])
        silent=Prepared(np.zeros(1,np.int16),b'\0',1,8,1)
        instrument=prepare(sample,options)
        for target,clock,count,phase_bits,dual,dither in (
                ('Original 0.5x',7867,131,16,False,False),
                ('Original 1x',15734,262,16,True,True),
                ('Original 2x',15734,524,17,True,True),
                ('Encore 0.5x',15734,131,15,True,False),
                ('Encore 1x',15734,262,16,True,False),
                ('Encore 2x',15734,524,17,True,False)):
            with self.subTest(target=target):
                settings=Settings(mixer_rate=clock,dual_volume=dual,output_dither=dither)
                events,frames=schedule_voice_events(timeline,[silent,instrument],settings)
                report=dict(samples_per_frame=count,phase_bits=phase_bits,output_rate=count*FPS,
                            settings=dict(dual_volume=dual,output_dither=dither))
                cartridge=Result(b'',[silent,instrument],events,frames,report,[])
                pcm,hz,_,_=audition(sample,options,atari=True,mixer_rate=clock,playback_spf=count,
                                    dual_volume=dual,output_dither=dither,loop_seconds=duration)
                self.assertEqual(hz,round(count*FPS))
                self.assertEqual(len(pcm),24*count)
                np.testing.assert_array_equal(pcm,render_result(cartridge))

    def test_output_rate_changes_neither_one_shot_duration_nor_the_original_audition(self):
        sample=self.sample()
        options=SampleSettings(bits=8)
        original,source_hz,_,_=audition(sample,options)
        for count in (131,262,524):
            with self.subTest(updates_per_frame=count):
                source,rate,_,_=audition(sample,options,playback_spf=count)
                np.testing.assert_array_equal(source,original)
                self.assertEqual(rate,source_hz)
                processed,rate,_,_=audition(sample,options,atari=True,playback_spf=count)
                self.assertEqual(rate,round(count*FPS))
                expected=len(sample.pcm)/(CLOCK/428)
                self.assertLess(abs(len(processed)/(count*FPS)-expected),1/(count*FPS))

    def test_original_audition_honors_loop_endpoint(self):
        pcm=np.zeros(128,dtype=np.int8); pcm[64:]=100
        sample=Sample('tail only',pcm,64,0,16,64)
        original,rate,_,_=audition(sample,SampleSettings(),loop_seconds=.1)
        self.assertTrue(np.all(original==0),'Bytes after loop end must never be auditioned')
        self.assertEqual(len(original),round(.1*rate))

    def test_silence_warning_distinguishes_quantization_from_source(self):
        sample=Sample('quiet',np.ones(128,dtype=np.int8),64,0,128,128)
        options=SampleSettings(bits=4,divide=1)
        info=sample_info(sample,prepare(sample,options),options)
        self.assertTrue(info['prepared_silent']); self.assertFalse(info['source_silent'])
        options.bits=8
        self.assertFalse(sample_info(sample,prepare(sample,options),options)['prepared_silent'])

    def test_trim_loop_tail_and_mute_are_explicit(self):
        sample=self.sample()
        option=SampleSettings(trim=1024)
        info=sample_info(sample,prepare(sample,option),option)
        self.assertEqual(info['explicitly_trimmed'],1024)
        sample.loop_start=256;sample.loop_end=1024
        option=SampleSettings()
        info=sample_info(sample,prepare(sample,option),option)
        self.assertEqual(info['loop_tail_removed'],1024)
        pcm,_,_,info=audition(sample,SampleSettings(mute=True),atari=True,mixer_rate=7867)
        self.assertTrue(info['muted']);self.assertTrue(np.all(pcm==0))

if __name__=='__main__': unittest.main()
