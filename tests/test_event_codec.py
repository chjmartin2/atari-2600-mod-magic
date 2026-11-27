"""Lossless event compression and actual Thumb streaming decoder regressions."""
import random
import unittest
from dataclasses import replace
import numpy as np
import test_fast_audio
from modmagic.convert import Settings,SampleSettings,convert,compile_events,prepare,Prepared
from modmagic.module import Voice,Timeline
from modmagic.audio import FPS,samples_per_frame
from modmagic.arm_player import EVENTS
from modmagic.event_codec import compress,decompress,encode,decode,information,RAM,CONTEXT
from modmagic import led_filter
from validation.verify_fast import TrackedArm
from modmagic.kernel_fast import callback_limits


class EventCodecTests(unittest.TestCase):
    def setUp(self):
        self.fixture=test_fast_audio.FastAudioTests();self.fixture.setUp()
        self.mod=self.fixture.make_module()
    def tearDown(self):self.fixture.tearDown()

    def check_audio(self,timeline,settings):
        result=convert(self.mod,timeline,settings,[SampleSettings(bits=8) for _ in range(31)])
        self.assertEqual(result.report['event_format'],'channel-lz-v3')
        from modmagic.convert import render_result
        pcm=render_result(result);spf=samples_per_frame(settings)
        tail=pcm[:2*spf] if result.report['playback_loop'] else np.zeros(2*spf,dtype=np.int16)
        arm=TrackedArm(result.rom,result.report['arm_bytes']);arm.ram[:]=b'\xa5'*8192;arm.run()
        peak=0
        for index,value in enumerate(np.concatenate((pcm,tail))):
            arm.run();peak=max(peak,arm.last_estimated_core_cycles)
            self.assertEqual((arm.read(result.report['audio_address'],1)-8)*3500,int(value),(index,settings))
            if settings.mixer_rate==15734 and 40<=index%spf<232:
                self.assertLess(arm.last_estimated_core_cycles/70,
                                callback_limits()[index%spf]/(3579545/3/1e6))
        self.assertLessEqual(result.report['arm_bytes'],2048)
        self.assertLess(RAM+4*CONTEXT,0x40001800)
        self.assertLess(peak,4400)
        return result

    def test_lz_overlap_window_literals_and_malformed_streams(self):
        rng=random.Random(7)
        for data in (b'',b'x',b'x'*1000,bytes(range(256))*3,bytes(range(128))*10,
                     bytes(rng.randrange(256) for _ in range(1000)),b'abcdef'*130):
            self.assertEqual(decompress(compress(data)),data)
        for bad in (b'\x80',b'\x80\x00',b'\x03x',b'\x00x\x80\xff'):
            with self.assertRaises(ValueError):decompress(bad)

    def test_clock_fold_filter_offsets_loop_and_stop_both_rates(self):
        voices=[Voice(ch+1,4000+ch*177,64,1) for ch in range(4)]
        ticks=[]
        for i in range(28):
            ch=i%4
            voices[ch]=Voice(ch+1,4000+177*((i//4)%3),32 if i%3 else 64,1+i//4,300 if i%7==0 else 0)
            ticks.append((i*.02,tuple(voices)))
        timeline=Timeline(ticks,[],28*.02,[],[],[(0,True),(.12,False),(.34,True)])
        for rate in (7867,15734):
            for stopped in (False,True):
                result=self.check_audio(replace(timeline,stopped=stopped),Settings(mixer_rate=rate,event_codec='channel-lz'))
                info=result.report['event_codec_info']
                self.assertGreater(info['numerator'],info['denominator'])
                self.assertEqual(info['mode_bytes'],4)
        self.check_audio(timeline,Settings(start=.1,end=.4,event_codec='channel-lz'))

    def test_wide_record_ids_and_dictionary_fields(self):
        # Every channel has >256 records; pitch IDs, mode IDs, record IDs all
        # cross byte boundaries. Large offsets require 32-bit modes.
        ticks=[]
        for i in range(260):
            ticks.append((i/FPS,tuple(Voice(ch+1,3000+i*7+ch,64,i+1,i%512) for ch in range(4))))
        timeline=Timeline(ticks,[],260/FPS,[],[],[(0,True)])
        result=self.check_audio(timeline,Settings(event_codec='channel-lz'))
        info=result.report['event_codec_info']
        self.assertTrue(info['wide']);self.assertTrue(info['wide_ids']);self.assertFalse(info['packed20'])

    def test_frame_clock_tempo_changes_and_long_filter_spans(self):
        ticks=[(0,(Voice(1,4000,64,1),)*4),(.02,(Voice(1,4300,64,2),)*4),(.05,(Voice(1,4100,64,3),)*4)]
        timeline=Timeline(ticks,[],.1,[],[])
        result=self.check_audio(timeline,Settings(event_codec='channel-lz'))
        self.assertEqual(result.report['event_codec_info']['numerator'],1)
        frames=60000
        ordered=[(0,{ch:(1,16,1,23000,0) for ch in range(4)})]
        timeline=Timeline([],[],frames/FPS,[],[],[(0,True)])
        data=encode(ordered,frames,timeline,Settings(),EVENTS)
        actual,filters,end=decode(data,EVENTS)
        self.assertEqual(actual,ordered);self.assertEqual(end,frames)
        self.assertTrue(all(filters.values()))

    def test_packed24_pitches_cross_byte_boundary(self):
        ticks=[(i/FPS,(Voice(1,4000+i*7,64,1),Voice(),Voice(),Voice())) for i in range(300)]
        result=self.check_audio(Timeline(ticks,[],300/FPS,[],[]),Settings(event_codec='channel-lz'))
        self.assertTrue(result.report['event_codec_info']['packed24'])
        self.assertTrue(result.report['event_codec_info']['wide_ids'])

    def test_packed24_redistributes_unused_index_bits_to_waits(self):
        at=0
        events=[]
        for i in range(360):
            events.append((at,{ch:(ch+1,i%64,i%2,10000+i,0) for ch in range(4)}))
            at+=i%80+1
        timeline=Timeline([],[],at/FPS,[],[])
        stream=encode(events,at,timeline,Settings(),EVENTS)
        info=information(stream,EVENTS)
        self.assertTrue(info['packed24'])
        self.assertEqual(info['pitch_bits'],9)
        self.assertEqual(decode(stream,EVENTS)[0],events)

    def test_32bit_pitch_and_small_song_fallback(self):
        # A one-shot allows a huge increment without invalid tiny-loop wraps.
        self.mod.samples[0]=replace(self.mod.samples[0],loop_start=0,loop_end=0)
        timeline=Timeline([(0,(Voice(1,5000000,64,1),Voice(),Voice(),Voice()))],[],4/FPS,[],[])
        result=self.check_audio(timeline,Settings(event_codec='channel-lz'))
        self.assertEqual(result.report['event_codec_info']['pitch_bytes'],4)
        automatic=convert(self.mod,timeline,Settings(),[SampleSettings(bits=8) for _ in range(31)])
        self.assertLessEqual(automatic.report['event_bytes'],result.report['event_bytes'])
        self.assertNotEqual(automatic.report['event_format'],'channel-lz-v3')


if __name__=='__main__':unittest.main()
