"""Exercise compressed sample bytes through the emitted ARM, not a mock mixer."""
import unittest
from dataclasses import replace
import numpy as np
import test_fast_audio
from modmagic.sample_codec import encode,decode
from modmagic.convert import Settings,SampleSettings,convert,render_result,prepare,estimate_size
from modmagic.audio import samples_per_frame
from modmagic.kernel_fast import callback_limits
from validation.verify_fast import TrackedArm


class SampleCodecTests(unittest.TestCase):
    def setUp(self):
        self.fixture=test_fast_audio.FastAudioTests();self.fixture.setUp()
    def tearDown(self): self.fixture.tearDown()

    def test_payload_deterministic_silence_and_length(self):
        for length in (1,16,17,513,65535):
            source=bytes(length)
            data=encode(source)
            self.assertEqual(len(data),256+(length+15)//16)
            np.testing.assert_array_equal(decode(data,length),np.zeros(length))
            self.assertEqual(data,encode(source))
        with self.assertRaises(ValueError):decode(b'',32)

    def test_random_access_all_points_and_gain_codes(self):
        shapes=np.arange(256,dtype=np.uint8).tobytes()
        codes=bytes(range(256))
        decoded=decode(shapes+codes,4096)
        for index in range(4096):
            code=codes[index//16]; val=shapes[(code&15)*16+index%16]
            expected=((val if val<128 else val-256)*((code>>4)+1))>>4
            self.assertEqual(decoded[index],expected)

    def test_mixed_codecs_offsets_loops_filter_and_stop(self):
        mod=self.fixture.make_module()
        mod.samples[1]=replace(mod.samples[1],loop_start=0,loop_end=0)
        timeline=replace(self.fixture.timeline(),filter_events=[(0,True)])
        options=[SampleSettings(bits=8,codec='vq16') for _ in range(31)]
        options[2]=SampleSettings(bits=4)
        options[3]=SampleSettings(bits=8)
        for rate in (7867,15734):
            for event_codec in ('legacy','channel-lz'):
                for stopped in (False,True):
                    settings=Settings(mixer_rate=rate,event_codec=event_codec)
                    result=convert(mod,replace(timeline,stopped=stopped),settings,options)
                    self.assertEqual(result.prepared[1].bits,16)
                    self.assertEqual(result.prepared[2].bits,16)
                    pcm=render_result(result); spf=samples_per_frame(rate)
                    tail=np.zeros(spf,dtype=np.int16) if stopped else pcm[:spf]
                    arm=TrackedArm(result.rom,result.report['arm_bytes'])
                    arm.ram[:]=b'\xa5'*8192;arm.run()
                    for index,value in enumerate(np.concatenate((pcm,tail))):
                        arm.run()
                        self.assertEqual((arm.read(result.report['audio_address'],1)-8)*3500,int(value),(rate,event_codec,stopped,index))
                        if rate==15734 and 40<=index%spf<232:
                            self.assertLess(arm.last_estimated_core_cycles/70,callback_limits()[index%spf]/(3579545/3/1e6),(index,arm.last_estimated_core_cycles))
                    self.assertLessEqual(result.report['arm_bytes'],2048)
        estimate=estimate_size(mod,timeline,settings,options)
        self.assertEqual(estimate['used_bytes'],result.report['used_bytes'])

    def test_short_sample_pcm_fallback_and_unchanged_duration(self):
        sample=self.fixture.make_module().samples[0]
        for divisor in (1,3,7,16):
            opt=SampleSettings(bits=8,divide=divisor,codec='vq16')
            compressed=prepare(sample,opt)
            literal=prepare(sample,replace(opt,codec='pcm'))
            self.assertEqual(len(compressed.pcm),len(literal.pcm))
            self.assertEqual(compressed.loop_start,literal.loop_start)
            self.assertLessEqual(len(compressed.packed),len(literal.packed))

    def test_unheard_tail_keeps_dictionary_and_decoded_prefix(self):
        sample=replace(self.fixture.make_module().samples[0],loop_start=0,loop_end=0)
        for divisor in (1,3):
            original=SampleSettings(codec='vq16',divide=divisor)
            full=prepare(sample,original)
            trimmed=prepare(sample,replace(original,tail_limit=517))
            self.assertEqual(full.bits,16);self.assertEqual(trimmed.bits,16)
            self.assertEqual(full.packed[:256],trimmed.packed[:256])
            np.testing.assert_array_equal(full.pcm[:len(trimmed.pcm)],trimmed.pcm)

    def test_four_compressed_voices_scanline_budget(self):
        mod=self.fixture.make_module()
        timeline=replace(self.fixture.timeline(),filter_events=[(0,True)])
        result=convert(mod,timeline,Settings(event_codec='channel-lz'),[SampleSettings(bits=8,codec='vq16') for _ in range(31)])
        self.assertTrue(all(p.bits==16 for p in result.prepared[1:5]))
        arm=TrackedArm(result.rom,result.report['arm_bytes']);arm.run()
        from modmagic.visualizer import RAM,CAPTURE
        from modmagic.mixer_fast import STATE,VISUAL
        reference=render_result(result);captures=0;swaps=0
        for index,value in enumerate(reference):
            before=arm.read(RAM,4); buffer=arm.read(STATE+8,4)
            work=arm.read(VISUAL+12,4)
            arm.run()
            self.assertEqual((arm.read(result.report['audio_address'],1)-8)*3500,int(value))
            if before==63:
                self.assertEqual(index%262,33)
                captured=[arm.read(CAPTURE+j,1) for j in range(64)]
                expected=[(int(x)//3500)&255 for x in reference[index-63:index+1]]
                self.assertEqual(captured,expected);captures+=1
            if arm.read(STATE+8,4)!=buffer:
                self.assertEqual(work,160);self.assertEqual(before,192);swaps+=1
            if 40<=index%262<232:
                self.assertLess(arm.last_estimated_core_cycles/70,callback_limits()[index%262]/(3579545/3/1e6),(index,arm.last_estimated_core_cycles))
        self.assertGreater(captures,0);self.assertGreater(swaps,0)


if __name__=='__main__': unittest.main()
