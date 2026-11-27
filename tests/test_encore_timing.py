import ctypes as ct
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from modmagic.encore_arm.fit import PhysicalFit
from modmagic.visual_timing import check_encore, check_encore_media


class EncoreTimingTests(unittest.TestCase):
    def test_raster_refill_rechecks_the_same_song_if_only_direct_sd_fails(self):
        for rate, count, budget in [('0.5x',131,620),('1x',262,1300)]:
            with self.subTest(rate=rate):
                fit=PhysicalFit(Path('.'),rate,count,None,32,None)
                song=object()
                proofs=[dict(passed=True,direct_sd=dict(passed=False,audio_underruns=0)),
                        dict(passed=True,direct_sd=dict(passed=True))]
                with patch.object(fit,'check_timing',side_effect=proofs) as check, \
                        patch.object(fit,'_compile_score') as compile_score:
                    fit._check_raster_refill(song,None)
                    compile_score.assert_called_once_with(song,None,slice_ticks=budget)
                    self.assertEqual(check.call_count,2)

    def test_failed_stage_only_skips_sd_for_fail_fast_search(self):
        staged=dict(status='Measured',passed=False,audio_underruns=1)
        direct=dict(status='Measured',passed=True,audio_underruns=0)
        for fast in (True,False):
            with self.subTest(fail_fast=fast), patch('modmagic.visual_timing.check_encore',side_effect=[staged,direct]) as run:
                result=check_encore_media('player.CU','DATA.BIN',{},3000,524,
                                          dict(custom_playfield=True),fail_fast=fast)
                self.assertFalse(result['passed'])
                self.assertEqual(run.call_count,1 if fast else 2)
                self.assertEqual(result.get('direct_sd'),None if fast else direct)

    def test_streamed_lz_checks_direct_sd_even_when_staged_playback_passes(self):
        staged=dict(status='Measured',passed=True,audio_underruns=0)
        direct=dict(status='Measured',passed=False,audio_underruns=0,early_bus_accesses=1)
        with patch('modmagic.visual_timing.check_encore',side_effect=[staged,direct]) as run:
            result=check_encore_media('player.CU','DATA.BIN',{},3000,524,
                                      dict(event_format='channel-lz-v3',event_storage='bank'),fail_fast=True)
        self.assertTrue(result['passed'])
        self.assertEqual(result['direct_sd'],direct)
        self.assertTrue(run.call_args_list[1].kwargs['direct_sd'])
        fit=PhysicalFit(Path('.'),'2x',524,None,32,None)
        fit.enforce_timing=True
        fit.selected='candidate'
        fit.checked.add(fit.selected)
        fit.artifacts=({'sample_layout':'linear','placement':{
            path:{'missed_pairs':0} for path in ('nominal','slow_card')}},b'player',b'bank')
        with patch.object(fit,'check_timing',return_value=result):
            self.assertFalse(fit.accepts(SimpleNamespace(report={'rom_sha256':'candidate'}),None,link=True))
        self.assertIn('1 early bus accesses',fit.rejections['candidate'])

    def test_underrun_veto_stops_early_and_cache_identifies_exact_pair_and_schedule(self):
        symbols={'played':0x40000904,'ticks':0x40000908,'underflows':0x4000090c}
        runs=[]

        @contextmanager
        def console(path,*,bank):
            ram=ct.create_string_buffer(0x2000)
            played,ticks,under=(ct.c_uint32.from_buffer(ram,addr-0x40000000) for addr in symbols.values())
            bad=bank.read_bytes()==b'slow'
            late=bank.read_bytes()==b'late'
            fields=[]
            runs.append(fields)
            def run():
                fields.append(1)
                ticks.value+=262
                played.value+=524
                if bad and len(fields)==2:
                    under.value+=1
            def api(name,*signature):
                return {'retro_run':run,'encore_arm_ram':lambda:ct.addressof(ram),
                        'encore_stat':lambda *_:0,
                        'encore_overlap_stat':lambda stat,_: -3 if late and stat==3 else 0}[name]
            yield api,[]

        with TemporaryDirectory() as temp:
            root=Path(temp)
            player=root/'player.CU'
            media=root/'sample.BIN'
            player.write_bytes(b'firmware')
            media.write_bytes(b'slow')
            with patch('modmagic.visual_timing._console',console), patch('modmagic.visual_timing.sys.platform','win32'), \
                 patch('modmagic.visual_timing.LIBRARY',player), patch('modmagic.visual_timing.verifier_identity',return_value='core'), \
                 patch('modmagic.visual_timing.database_path',return_value=root/'test.sqlite3'):
                def measure(frames=5):
                    return check_encore(player,media,symbols,frames,524,fail_fast=True)
                rejected=measure()
                self.assertFalse(rejected['passed'])
                self.assertFalse(rejected['completed_song'])
                self.assertEqual(rejected['audio_underruns'],1)
                self.assertTrue(measure()['reused'])
                self.assertEqual(list(map(len,runs)),[2])
                media.write_bytes(b'fast')
                proof=measure()
                self.assertTrue(proof['passed'])
                self.assertEqual(proof['expected_samples'],5*524)
                self.assertTrue(measure(6)['completed_song'])
                player.write_bytes(b'different firmware')
                self.assertEqual(measure()['image_sha256'],sha256(player.read_bytes()).hexdigest())
                self.assertEqual(list(map(len,runs)),[2,5,6,5])
                media.write_bytes(b'late')
                late=measure()
                self.assertEqual(late['audio_underruns'],0)
                self.assertFalse(late['passed'])
                self.assertNotIn('passed',check_encore(player,media,{},5,524))

    def test_saving_another_compilation_cannot_reuse_a_different_proof(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            fit=PhysicalFit(root,'2x',524,None,0,None)
            def compile_bank(bank,progress):
                fit.selected=bank.report['rom_sha256']
                fit.artifacts=({'bank':'DATA.BIN'},fit.selected.encode(),b'samples')
            a=SimpleNamespace(report={'rom_sha256':'first'},frames=5)
            b=SimpleNamespace(report={'rom_sha256':'second'},frames=5)
            with patch.object(fit,'compile',side_effect=compile_bank), \
                 patch('modmagic.visual_timing.check_encore',return_value={'passed':True}) as measured:
                proof=fit.check_timing(a,None)
                self.assertEqual(proof['image_sha256'],sha256(b'first').hexdigest())
                self.assertNotIn('timing_preflight',fit.save(b,root/'test.cu',None))
                self.assertEqual(fit.save(a,root/'test.cu',None)['timing_preflight'],proof)
                self.assertEqual(fit.check_timing(a,None),proof)
                self.assertEqual(measured.call_count,1)
