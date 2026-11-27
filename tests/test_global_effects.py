"""Global MOD commands through sequencing, event packing and actual ARM code."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

from modmagic.module import CLOCK, Module, Sample, Voice, Timeline, read_mod, sequence
from modmagic.convert import Settings, SampleSettings, convert, render_result
from modmagic.audio import FPS, sample_rate, samples_per_frame
from modmagic import led_filter
from validation.verify_fast import TrackedArm
from modmagic.kernel_fast import callback_limits


class GlobalEffectsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/'global.mod'; self.path.write_bytes(b'global effect regression')
        pcm=np.random.default_rng(42).integers(-100,101,512,dtype=np.int8)
        sample=Sample('noise',pcm,64,0,0,len(pcm))
        blank=Sample('',np.zeros(0,dtype=np.int8),0,0,0,0)
        self.mod=Module(self.path,'global',[sample]+[blank]*30,[0],
                        [[[(0,0,0,0) for _ in range(4)] for _ in range(64)]])

    def tearDown(self): self.tmp.cleanup()

    def verify_audio(self,result,rate):
        pcm=render_result(result); spf=samples_per_frame(rate)
        tail=pcm[:spf*2] if result.report['playback_loop'] else np.zeros(spf*2,dtype=np.int16)
        arm=TrackedArm(result.rom,result.report['arm_bytes'])
        # Physical cartridge SRAM is not guaranteed to begin at zero.
        arm.ram[:]=b'\xa5'*len(arm.ram)
        arm.run()
        addr=0x40001200 if rate==15734 else 0x40001000
        limits=callback_limits() if rate==15734 else None
        for index,value in enumerate(np.concatenate((pcm,tail))):
            arm.run()
            self.assertEqual((arm.read(addr,1)-8)*3500,int(value),(rate,index))
            if rate==15734 and 40<=index%spf<232:
                # Core-only upper bound; does NOT account for driver/bus time.
                self.assertLess(arm.last_estimated_core_cycles/70,
                                limits[index%spf]/(3579545/3/1e6))
        self.assertLessEqual(result.report['arm_bytes'],2048)
        return pcm

    def test_filter_switches_both_rates_and_loop_restart(self):
        voices=tuple(Voice(1,4200+i*313,64,1) for i in range(4))
        timeline=Timeline([(0,voices)],[],8/FPS,[],[],
                          [(0,True),(3/FPS,False),(5/FPS,True)])
        for rate in (7867,15734):
            for bits in (4,8):
                with self.subTest(rate=rate,bits=bits):
                    options=[SampleSettings(bits=bits) for _ in range(31)]
                    result=convert(self.mod,timeline,Settings(mixer_rate=rate),options)
                    pcm=self.verify_audio(result,rate)
                    dry=convert(self.mod,Timeline([(0,voices)],[],8/FPS,[],[]),Settings(mixer_rate=rate),options)
                    dry_pcm=render_result(dry); n=samples_per_frame(rate)
                    np.testing.assert_array_equal(pcm[3*n:5*n],dry_pcm[3*n:5*n])
                    self.assertFalse(np.array_equal(pcm[:3*n],dry_pcm[:3*n]))

    def test_filter_excerpt_inherits_state_and_off_only_has_no_runtime_cost(self):
        voice=Voice(1,9000,64,1)
        timeline=Timeline([(0,(voice,)*4)],[],1.,[],[],[(0,True),(.5,False)])
        options=[SampleSettings() for _ in range(31)]
        for start,enabled in ((.25,True),(.6,False)):
            result=convert(self.mod,timeline,Settings(start=start,end=start+.1),options)
            self.assertEqual(result.report['led_filter'],enabled)
            self.verify_audio(result,15734)

    def test_sequencer_filter_polarity_and_f00_ends_before_notes(self):
        pattern=self.mod.patterns[0]
        pattern[0][0]=(1,428,14,0)
        pattern[1][1]=(0,0,14,1)
        pattern[2][2]=(0,0,14,2)  # CIA low bit: even on, odd off
        pattern[3][0]=(1,214,15,0)
        pattern[4][0]=(1,113,0,0)
        timeline=sequence(self.mod)
        self.assertTrue(timeline.stopped)
        self.assertFalse(timeline.unsupported)
        self.assertAlmostEqual(timeline.duration,.36)
        self.assertEqual([v for _,v in timeline.filter_events],[True,False,True])
        self.assertTrue(all(t<.36 for t,_ in timeline.ticks))
        for rate in (7867,15734):
            result=convert(self.mod,timeline,Settings(mixer_rate=rate),[SampleSettings() for _ in range(31)])
            self.assertFalse(result.report['playback_loop'])
            self.verify_audio(result,rate)
        excerpt=convert(self.mod,timeline,Settings(end=.1),[SampleSettings() for _ in range(31)])
        self.assertTrue(excerpt.report['playback_loop'])

    def test_f00_on_first_row_and_explicit_one_shot(self):
        self.mod.patterns[0][0][0]=(1,428,15,0)
        timeline=sequence(self.mod)
        result=convert(self.mod,timeline,Settings(),[SampleSettings() for _ in range(31)])
        self.assertEqual(result.frames,1)
        self.assertTrue(np.all(self.verify_audio(result,15734)==0))
        timeline=Timeline([(0,(Voice(1,4000,64,1),)*4)],[],3/FPS,[],[])
        result=convert(self.mod,timeline,Settings(loop=False),[SampleSettings() for _ in range(31)])
        self.verify_audio(result,15734)

    def test_filter_frequency_response_and_integer_headroom(self):
        for rate in (7867,15734):
            coefficients=led_filter.coefficients(rate)
            rms=[]
            for hz in (200,3500):
                signal=np.rint(20000*np.sin(2*np.pi*hz*np.arange(8192)/sample_rate(rate)))
                state=[0,0]; output=[]
                for value in signal:
                    output.append(led_filter.step(value,state,coefficients))
                    self.assertTrue(all(-2**31<x<2**31 for x in state))
                rms.append(np.sqrt(np.mean(np.square(output[512:]))))
            self.assertGreater(rms[0],13500)
            self.assertLess(rms[1],rms[0]*.7)

    def test_vibrato_waveform_selectors(self):
        pattern = self.mod.patterns[0]
        pattern[1][0] = (0, 0, 4, 0xFC)
        pattern[2][0] = (0, 0, 0xF, 0)
        offsets = (
            [0, 0, 23, 4, -22, -9],
            [0, 0, 11, 22, -14, -2],
            [0, 23, 23, 23, -23, -23],
            [0, 23, 23, 23, -23, -23],
        )
        for wave in range(16):
            with self.subTest(wave=wave):
                pattern[0][0] = (1, 428, 0xE, 0x40 | wave)
                timeline = sequence(self.mod)
                self.assertEqual(timeline.unsupported, [])
                actual = [voice[0].frequency for _, voice in timeline.ticks]
                self.assertEqual(actual[:6], [CLOCK / 428] * 6)
                self.assertEqual(actual[6:], [CLOCK / (428 + offset) for offset in offsets[wave & 3]])

    def test_vibrato_phase_control_is_per_channel_and_reaches_the_rom(self):
        pattern = self.mod.patterns[0]
        pattern[0][:2] = [(1, 428, 0xE, 0x42), (1, 428, 0xE, 0x46)]
        pattern[1][:2] = [(0, 0, 4, 0x88)] * 2
        pattern[2][:2] = [(1, 428, 6, 2)] * 2
        pattern[3][0] = (0, 0, 0xF, 0)
        timeline = sequence(self.mod)
        self.assertEqual(timeline.unsupported, [])
        self.assertEqual([v.frequency for v in timeline.ticks[12][1][:2]], [CLOCK / 428] * 2)
        resumed = timeline.ticks[13][1][:2]
        self.assertEqual([v.frequency for v in resumed], [CLOCK / 443, CLOCK / 413])
        self.assertEqual([v.trigger for v in resumed], [2, 2])
        self.assertEqual([v.volume for v in resumed], [62, 62])
        self.verify_audio(convert(self.mod, timeline, Settings(mixer_rate=7867), [SampleSettings()] * 31), 7867)

    def test_all_examples_accept_new_commands(self):
        for path in (Path(__file__).resolve().parents[1]/'examples').glob('*'):
            if path.suffix.lower()!='.mod': continue
            timeline=sequence(read_mod(path),36000)
            self.assertEqual(timeline.unsupported,[],path.name)
            if path.stem=='Never_ending_story':
                self.assertTrue(timeline.stopped)
                self.assertAlmostEqual(timeline.duration,268.6875)


if __name__=='__main__': unittest.main()
