"""PCM defaults report overflow honestly; legacy projects still build."""
import unittest,tempfile,time,json,struct
from pathlib import Path
from unittest.mock import patch
from modmagic.gui import App
from modmagic.convert import SampleSettings,Settings,convert,estimate_size
from modmagic.module import read_mod,sequence
from modmagic.arm_player import TABLE
from modmagic.audio import FPS
from modmagic.original_master import retime_original_seed
from modmagic.z_cartridge import read_cartridge

ROOT=Path(__file__).resolve().parents[1]

class AutoCompressionTests(unittest.TestCase):
    def pump(self,app,condition,timeout=120):
        deadline=time.monotonic()+timeout
        while not condition():
            if time.monotonic()>deadline: self.fail('GUI timed out: '+app.status.get()+' / '+app.size_text.get())
            app.update();time.sleep(.01)
        app.update()

    def test_open_rhythm_reports_pcm_overflow_without_downsampling(self):
        app=App();app.withdraw()
        app.select_rate(1)
        app.reference_mode.set('native8')
        try:
            with tempfile.TemporaryDirectory() as temp,patch('modmagic.gui.ROOT',Path(temp)),patch('modmagic.gui.messagebox.showerror') as errors:
                app.open_mod(str(ROOT/'examples/Rhythm_is_a_dancer.mod'))
                self.pump(app,lambda:app.mod is not None and not app.busy and not app.size_running and 'OVER budget' in app.size_text.get())
                self.assertFalse(errors.called)
                self.assertTrue(all(o.codec=='pcm' and o.bits==8 and o.divide==1 for o in app.options))
                self.assertIn('OVER budget',app.size_text.get())
                self.assertFalse(app.fit.get())
                # Also exercise a fitting full-rate PCM ROM build from the GUI.
                app.open_mod(str(ROOT/'examples/Mod-Magic-Demo.mod'))
                self.pump(app,lambda:app.mod.title!='rhythm is a dancer' and not app.busy and not app.size_running and app.size_activity.message=='Complete')
                app.build_rom(standard_z=False)
                self.pump(app,lambda:not app.busy and app.output_path is not None)
                self.assertFalse(errors.called)
                self.assertLessEqual(app.result.report['used_bytes'],32768)
                self.assertTrue(all(o.divide==1 and o.codec=='pcm' for o in app.options))
                self.assertTrue(app.result.report['settings']['output_dither'])
                self.assertIsNotNone(app.result.report['song_snr_db'])
                self.assertEqual(len(app.output_path.read_bytes()),32768)
                self.assertTrue(app.output_path.with_suffix('.wav').exists())
        finally:app.close()

    def test_small_song_keeps_pcm_and_saved_pcm_settings_survive(self):
        mod=read_mod(ROOT/'examples/Mod-Magic-Demo.mod');timeline=sequence(mod)
        options=[SampleSettings(bits=8,codec='auto') for _ in mod.samples]
        result=convert(mod,timeline,Settings(),options)
        self.assertTrue(all(p.bits!=16 for p in result.prepared))
        app=App();app.withdraw()
        try:
            app.pending_project=dict(settings={},samples=[dict(bits=4) for _ in mod.samples])
            app.loaded((mod,timeline))
            self.assertTrue(all(o.codec=='pcm' and o.bits==4 for o in app.options))
        finally:app.close()

    def test_locked_auto_and_explicit_pcm_are_not_changed(self):
        mod=read_mod(ROOT/'examples/Rhythm_is_a_dancer.mod');timeline=sequence(mod)
        for codec,locked in (('auto',True),('pcm',False)):
            options=[SampleSettings(bits=8,codec=codec,locked=locked) for _ in mod.samples]
            size=estimate_size(mod,timeline,Settings(auto_fit=False),options)
            self.assertGreater(size['used_bytes'],32768)
            self.assertEqual(size['compressed_samples'],0)

    def test_legacy_auto_preserves_saved_instruments_with_console_timing(self):
        mod=read_mod(ROOT/'examples/Rhythm_is_a_dancer.mod');timeline=sequence(mod)
        result=convert(mod,timeline,Settings(),[SampleSettings(bits=8,codec='auto') for _ in mod.samples])
        archived=(ROOT/'exports/Rhythm-VQ16.bin').read_bytes()
        manifest=json.loads((ROOT/'exports/Rhythm-VQ16.json').read_bytes())
        self.assertEqual(result.frames,round(timeline.duration*FPS))
        self.assertNotEqual(result.frames,manifest['frames'])
        self.assertEqual(result.report['sample_bytes'],manifest['sample_bytes'])
        for instrument in manifest['sample_analysis']:
            sid=instrument['sample']
            address=struct.unpack_from('<I',archived,TABLE+16*sid)[0]
            packet=result.prepared[sid].packed
            self.assertEqual(len(packet),instrument['stored_bytes'])
            self.assertEqual(packet,archived[address:address+len(packet)])
        saved=read_cartridge(ROOT/'exports/Rhythm-VQ16.bin',mod,timeline,Settings(**manifest['settings']))
        self.assertEqual(retime_original_seed(saved,mod,timeline,Settings()).rom,result.rom)

if __name__=='__main__':unittest.main()
