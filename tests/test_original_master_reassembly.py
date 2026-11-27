from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import unittest

from build_demo import ARM_ORIGIN, POINTERS
from modmagic.convert import Settings
from modmagic.dac import volume_dac
from modmagic.kernel_scope96 import callback_limits
from modmagic.mixer_fast import RAM
from modmagic.module import read_mod, sequence
from modmagic.original_master import retarget_original_seed, retime_original_seed
from modmagic.z_cartridge import read_cartridge, read_cartridge_bytes, verified_master_path
from modmagic.z_render import make_renderer
from validation.verify_fast import TrackedArm


class OriginalMasterReassemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        cls.mod=read_mod(root/'examples/Rhythm_is_a_dancer.mod')
        cls.timeline=sequence(cls.mod)
        path=verified_master_path(cls.mod)
        cls.old_settings=Settings(**json.loads(path.with_suffix('.json').read_bytes())['settings'])
        cls.seed=read_cartridge(path,cls.mod,cls.timeline,cls.old_settings)
        cls.settings=replace(cls.old_settings,output_dither=False,trace_depth=3,auto_fit=True,
                             trace_source='',trace_pool_limit=0)
        cls.result=retarget_original_seed(cls.seed,cls.mod,cls.timeline,cls.settings)

    def test_recovers_archived_decode_and_off_output_without_rewriting_instruments(self):
        before=self.seed
        after=self.result
        self.assertEqual(before.report['rom_sha256'],'354fd972092ac105058731ec9cce1fa011b2eb663d51d365150398805f2975d5')
        self.assertEqual(after.report['digital_pcm8_sha256'],'a6f4408d22da87d2e799d06704af238e20c57d423bc23619fe72f03c78e98174')
        self.assertEqual(after.report['arm_bytes'],2356)
        self.assertNotEqual(after.rom,before.rom)
        self.assertEqual(after.rom[:ARM_ORIGIN],before.rom[:ARM_ORIGIN])
        end=ARM_ORIGIN+before.report['arm_bytes']
        self.assertEqual(after.rom[end:],before.rom[end:])
        self.assertEqual(after.rom[ARM_ORIGIN+2356:end],bytes(24))
        self.assertIn([ARM_ORIGIN+2356,0x2180],after.report['event_compaction']['packing']['hole_ranges'])
        for field in ('song_snr_db','song_zimtohrli_distance','z_optimization','pareto_search'):
            self.assertNotIn(field,after.report)
        recovered=retarget_original_seed(after,self.mod,self.timeline,self.old_settings)
        self.assertEqual(recovered.rom,before.rom)
        self.assertEqual(recovered.report['digital_pcm8_sha256'],before.report['digital_pcm8_sha256'])

    def test_actual_machine_code_outputs_the_two_register_values(self):
        rendered=volume_dac(True).pcm8(make_renderer()(self.result),validate=True)
        arm=TrackedArm(self.result.rom,self.result.report['arm_bytes'])
        arm.run()
        schedule=callback_limits(dual=True)
        pointer=POINTERS+6*4
        audible=False
        for pos in range(1024):
            fixed=arm.read(pointer,4)
            addr=RAM+(fixed>>16)
            actual=(arm.read(addr,1),arm.read(addr+1,1))
            level=16 if pos==0 else 16+int(rendered[pos-1])//8
            self.assertEqual(actual,(level//2,(level+1)//2),pos)
            audible|=level!=16
            arm.write(pointer,fixed+(2<<16),4)
            if schedule[pos%262]:
                arm.run()
        self.assertTrue(audible)

    def test_migrates_archived_tempo_pitch_and_filter_without_replacing_samples(self):
        from modmagic import led_filter
        from modmagic.audio import FPS, sample_rate, uses_current_clock
        from modmagic.convert import schedule_voice_events
        from modmagic.packed_events import canonical
        seed=self.seed
        self.assertFalse(uses_current_clock(seed.report))
        result=retime_original_seed(seed,self.mod,self.timeline,self.old_settings)
        self.assertTrue(uses_current_clock(result.report))
        self.assertEqual(seed.frames,29057)
        self.assertEqual(result.frames,28993)
        self.assertAlmostEqual(result.frames/FPS,self.timeline.duration,places=3)
        clock=result.report['event_codec_info']
        self.assertEqual((clock['numerator'],clock['denominator']),(65625,54758))
        self.assertEqual(result.report['output_rate'],sample_rate(self.old_settings))
        self.assertEqual(led_filter.playback_coefficients(result.report),led_filter.coefficients(self.old_settings))
        self.assertNotEqual(led_filter.playback_coefficients(seed.report),led_filter.playback_coefficients(result.report))
        expected,_=schedule_voice_events(self.timeline,seed.prepared,self.old_settings)
        self.assertEqual(canonical(expected),canonical(result.events))
        reopened=read_cartridge_bytes(result.rom,result.report,self.mod,self.timeline,self.old_settings)
        self.assertEqual([p.packed for p in reopened.prepared],[p.packed for p in seed.prepared])
        self.assertEqual(reopened.report['digital_pcm8_sha256'],result.report['digital_pcm8_sha256'])
        self.assertIs(retime_original_seed(reopened,self.mod,self.timeline,self.old_settings),reopened)

    def test_rejects_irreproducible_or_incompatible_player(self):
        raw=bytearray(self.seed.rom)
        raw[ARM_ORIGIN+30]^=1
        report=dict(self.seed.report,rom_sha256=sha256(raw).hexdigest())
        forged=replace(self.seed,rom=bytes(raw),report=report)
        with self.assertRaisesRegex(ValueError,'reproduce the retained ARM'):
            retarget_original_seed(forged,self.mod,self.timeline,self.settings)
        with self.assertRaisesRegex(ValueError,'different playback'):
            retarget_original_seed(self.seed,self.mod,self.timeline,replace(self.settings,filter=False))
