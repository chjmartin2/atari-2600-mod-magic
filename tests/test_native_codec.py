"""Native samples must preserve source time, quiet passages and ARM deadlines."""
import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import test_fast_audio
from modmagic.native_codec import encode,decode,quality,acceptable
from modmagic.convert import SampleSettings,Settings,prepare,convert,render_result,estimate_size
from modmagic.kernel_fast import callback_limits
from validation.verify_fast import TrackedArm


class NativeCodecTests(unittest.TestCase):
    def setUp(self):
        self.fixture=test_fast_audio.FastAudioTests();self.fixture.setUp()
    def tearDown(self): self.fixture.tearDown()

    def test_dictionary_literals_and_quiet_passage(self):
        fmt,packed=encode(bytes(4097))
        self.assertGreaterEqual(fmt,256)
        np.testing.assert_array_equal(decode(packed,4097,fmt),np.zeros(4097))
        rng=np.random.default_rng(71)
        repeated=np.tile(np.rint(90*np.sin(np.arange(64)*2*np.pi/64)),128)
        repeated[256:512]=rng.integers(-100,100,256)  # uncompressible attack escape
        repeated[4096:4352]=np.rint(4*np.sin(np.arange(256)*2*np.pi/17))
        source=repeated.astype(np.int8).tobytes()
        fmt,payload=encode(source,12)
        self.assertGreaterEqual(fmt,256); self.assertLess(len(payload),len(source))
        decoded=decode(payload,len(source),fmt)
        self.assertTrue(acceptable(quality(repeated,decoded),12))
        self.assertTrue(np.any(decoded[4096:4352]))
        self.assertEqual((fmt,payload),encode(source,12))
        with self.assertRaises(ValueError):decode(payload[:-1],len(source),fmt)
        bad=payload[:fmt]+b'\x01\x00'+payload[fmt+2:]
        with self.assertRaises(ValueError):decode(bad,len(source),fmt)

    def test_native_never_decimates_or_retrains_trimmed_prefix(self):
        mod=self.fixture.make_module();sample=replace(mod.samples[0],loop_start=0,loop_end=0)
        options=SampleSettings(codec='native',bits=8)
        a=prepare(sample,options);b=prepare(sample,replace(options,tail_limit=517))
        self.assertEqual(len(a.pcm),len(sample.pcm));self.assertEqual(a.divide,1)
        np.testing.assert_array_equal(a.pcm[:517],b.pcm)
        for invalid in (replace(options,divide=2),replace(options,bits=4)):
            with self.assertRaises(ValueError):prepare(sample,invalid)

    def test_overflow_does_not_sacrifice_samples(self):
        mod=self.fixture.make_module();timeline=self.fixture.timeline()
        # Deterministic noise is a legitimate PCM fallback, not a reason to
        # increase the divisor. Use four different long instruments.
        rng=np.random.default_rng(27)
        for i in range(4):
            mod.samples[i]=replace(mod.samples[i],pcm=rng.integers(-128,128,16000,dtype=np.int8),loop_end=16000)
        opts=[SampleSettings(codec='native',bits=8) for _ in mod.samples]
        size=estimate_size(mod,timeline,Settings(),opts)
        self.assertGreater(size['used_bytes'],32768)
        self.assertIn('no divisor was increased',size['error'])
        self.assertTrue(all(o.divide==1 for o in opts))
        self.assertFalse(size['auto_fit_changes'])
        with self.assertRaisesRegex(ValueError,'Native /1 plan'):
            convert(mod,timeline,Settings(),opts)

    def test_arm_mixed_formats_offsets_loops_and_timing(self):
        mod=self.fixture.make_module()
        for i in range(4):
            pcm=np.tile(np.rint((40+15*i)*np.sin(np.arange(64)*2*np.pi/64)),64).astype(np.int8)
            mod.samples[i]=replace(mod.samples[i],pcm=pcm,loop_start=17,loop_end=4096)
        mod.samples[1]=replace(mod.samples[1],loop_start=0,loop_end=0)
        opts=[SampleSettings(codec='native',bits=8) for _ in mod.samples]
        for rate in (7867,15734):
            for mixed in (False,True):
                options=[replace(o) for o in opts]
                if mixed:
                    options[1]=SampleSettings(codec='vq16',bits=8)
                    options[2]=SampleSettings(bits=4)
                    options[3]=SampleSettings(bits=8)
                for event_codec in ('legacy','channel-lz'):
                    result=convert(mod,replace(self.fixture.timeline(),filter_events=[(0,True)]),
                                   Settings(mixer_rate=rate,event_codec=event_codec),options)
                    self.assertGreaterEqual(result.prepared[1].bits,256)
                    self.assertLessEqual(result.report['arm_bytes'],2048)
                    self.assertEqual(estimate_size(mod,replace(self.fixture.timeline(),filter_events=[(0,True)]),
                        Settings(mixer_rate=rate,event_codec=event_codec),options)['used_bytes'],result.report['used_bytes'])
                    expected=render_result(result);spf=result.report['samples_per_frame']
                    expected=np.concatenate((expected,expected[:spf]))
                    arm=TrackedArm(result.rom,result.report['arm_bytes']);arm.ram[:]=b'\xa5'*8192;arm.run()
                    for index,value in enumerate(expected):
                        arm.run()
                        self.assertEqual((arm.read(result.report['audio_address'],1)-8)*3500,int(value),
                                         (rate,mixed,event_codec,index))
                        if rate==15734 and 40<=index%spf<232:
                            self.assertLess(arm.last_estimated_core_cycles/70,
                                callback_limits()[index%spf]/(3579545/3/1e6))


if __name__=='__main__':unittest.main()
