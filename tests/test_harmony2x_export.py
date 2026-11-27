from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
import sys
from unittest.mock import patch

import numpy as np

from modmagic.audio import FPS
from modmagic.convert import Prepared, Result, SampleSettings, convert, render_result, save_result
from modmagic.dac import DUAL
from modmagic.harmony2x_export import default_name, stage_player
from modmagic.module import read_mod, sequence
from modmagic.presets import scope96
from modmagic.z_render import make_renderer


DEMO = Path(__file__).resolve().parents[1] / 'examples' / 'Mod-Magic-Demo.mod'


class Harmony2xExportTest(unittest.TestCase):
    def test_superseding_and_closing_stop_background_timing(self):
        from threading import Event
        from modmagic.harmony2x_export import _BackgroundTiming
        from modmagic.progress import Cancelled
        first = Result(b'first', [], [], 1, {}, [])
        second = replace(first, rom=b'second')
        signals = {player.rom: (Event(), Event()) for player in (first, second)}
        def measure(_worker, player, stop):
            started, stopped = signals[player.rom]
            started.set()
            if stop.wait(5):
                stopped.set()
            raise Cancelled()
        with patch.object(_BackgroundTiming, '_measure', measure):
            with _BackgroundTiming(Path('unused.bin')) as worker:
                worker.consider(first)
                self.assertTrue(signals[first.rom][0].wait(2))
                worker.consider(second)
                self.assertTrue(signals[first.rom][1].wait(2))
                self.assertTrue(signals[second.rom][0].wait(2))
            self.assertTrue(signals[second.rom][1].is_set())

    @unittest.skipUnless(sys.platform=='win32', 'Bundled Stella timing core requires Windows')
    def test_background_timing_reuses_only_the_exact_winner(self):
        from modmagic.harmony2x import convert_master
        from modmagic.harmony2x_export import _BackgroundTiming
        song = read_mod(DEMO)
        master = convert(song, sequence(song), scope96(), [SampleSettings(bits=8) for _ in song.samples])
        player = convert_master(master)
        with TemporaryDirectory() as directory:
            staged = Path(directory)/'first.bin'
            with _BackgroundTiming(staged) as audit:
                audit.consider(player)
                self.assertFalse(audit.finish(replace(player, frames=player.frames+1), None))
                self.assertTrue(audit.finish(player, None))
            self.assertTrue(player.report['timing_overlapped_search'])
            staged.with_suffix('.bin.json').write_text(json.dumps(player.report), encoding='utf-8')
            with _BackgroundTiming(Path(directory)/'next.bin', staged) as audit:
                audit.consider(player)
                self.assertIsNone(audit.future)
                staged.write_bytes(b'incomplete')
                self.assertFalse(audit.finish(player, None))
            with _BackgroundTiming(Path(directory)/'next.bin', staged) as audit:
                audit.consider(player)
                self.assertTrue(audit.finish(player, None))

    @unittest.skipUnless(sys.platform=='win32', 'Bundled Stella timing core requires Windows')
    def test_repeat_timing_needs_identical_image_core_and_complete_measurement(self):
        from modmagic.harmony2x_export import _previous_timing, _time_player
        from modmagic.harmony2x import convert_master
        song = read_mod(DEMO)
        master = convert(song, sequence(song), scope96(), [SampleSettings(bits=8) for _ in song.samples])
        player = convert_master(master)
        with TemporaryDirectory() as directory:
            first = Path(directory)/'saved.bin'
            second = Path(directory)/'next.bin'
            _time_player(first, player, None)
            receipt = json.dumps(player.report)
            sidecar = first.with_suffix('.bin.json')
            sidecar.write_text(receipt, encoding='utf-8')
            identity = player.report['timing_verifier_sha256']
            with patch('modmagic.stella_original.verify', side_effect=AssertionError('unnecessary timing run')):
                _time_player(second, player, None, first)
            self.assertTrue(player.report['timing_preflight_reused'])
            self.assertEqual(second.read_bytes(), first.read_bytes())
            self.assertIsNone(_previous_timing(first, replace(player, frames=player.frames+1), identity))
            self.assertIsNone(_previous_timing(first, player, 'old verifier'))
            changed = bytearray(player.rom)
            changed[-1] ^= 1
            self.assertIsNone(_previous_timing(first, replace(player, rom=bytes(changed)), identity))
            damaged = json.loads(receipt)
            damaged['timing_preflight']['producer_underruns'] = 1
            sidecar.write_text(json.dumps(damaged),encoding='utf-8')
            self.assertIsNone(_previous_timing(first, player, identity))
            sidecar.write_text(receipt,encoding='utf-8')
            first.write_bytes(b'broken')
            self.assertIsNone(_previous_timing(first, player, identity))

    def test_sd_bin_export_uses_the_embedded_driver_and_preserves_its_source(self):
        mod = read_mod(DEMO)
        seed = convert(mod, sequence(mod), scope96(), [SampleSettings(bits=8) for _ in mod.samples])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            master = root/'DEMO.bin'
            save_result(seed,master)
            old_report = master.with_suffix('.json').read_bytes()
            with self.assertRaisesRegex(ValueError,'preserves the source and master'):
                stage_player(DEMO,master,master=master)
            output = root/default_name(DEMO)
            self.assertEqual(output.name,'MODMAG2X.BIN')
            updates = []
            stage, info = stage_player(DEMO,output,master=master,exact_master=True,
                                       progress=lambda fraction,message:updates.append((fraction,message)))
            try:
                stage.publish()
            finally:
                stage.close()
            fractions = [fraction for fraction,_ in updates]
            self.assertEqual(fractions,sorted(fractions))
            self.assertEqual(set(fractions),{0,.25,.5,.75,1})
            self.assertTrue(any('Verify playback timing' in msg for _,msg in updates))
            self.assertEqual(output.stat().st_size,32768)
            self.assertTrue(output.with_suffix('.bin.json').is_file())
            self.assertFalse(list(root.glob('*.cu')))
            self.assertEqual(info['harmony_sd_loader']['file_extension'],'.bin')
            self.assertEqual(output.read_bytes()[0x20:0x24],bytes.fromhex('1e ab ad 10'))
            self.assertEqual(master.read_bytes(),seed.rom)
            self.assertEqual(master.with_suffix('.json').read_bytes(),old_report)

    def test_timing_retry_publishes_only_the_verified_image(self):
        from modmagic.harmony2x_export import _time_player
        from modmagic.original_2x_transport import DEFAULT_SLICE_TICKS, transport_image
        rom = bytes(transport_image({}).rom)
        player = Result(rom, [], [], 1, {}, [])
        attempts = []
        def measured(path, _frames, *, progress):
            digest = sha256(path.read_bytes()).hexdigest()
            attempts.append(digest)
            return dict(passed=len(attempts)==2, image_sha256=digest,
                        early_cartridge_accesses=int(len(attempts)==1), producer_underruns=0)
        with TemporaryDirectory() as directory, patch('sys.platform','win32'), patch(
                'modmagic.stella_original.verify', side_effect=measured):
            path = Path(directory)/'retry.CU'
            _time_player(path, player, None)
            self.assertEqual(attempts, [sha256(rom).hexdigest(),sha256(path.read_bytes()).hexdigest()])
        self.assertNotEqual(*attempts)
        self.assertLess(player.report['arm_slice_ticks'],DEFAULT_SLICE_TICKS)
        self.assertEqual(player.report['rom_sha256'],attempts[-1])

    def test_refit_respects_locked_instruments_and_preserves_the_score(self):
        from modmagic.harmony2x import Harmony2xCapacityError, convert_master
        from modmagic.harmony2x_fit import fit_master
        from modmagic.z_cartridge import _packets
        mod = read_mod(DEMO)
        opts = [SampleSettings(bits=8, locked=i != 0) for i in range(len(mod.samples))]
        master = convert(mod, sequence(mod), scope96(), opts)
        original = master.prepared[1]
        def tight_image(trial):
            if trial.prepared[1] is original:
                raise Harmony2xCapacityError('Instrument bank is too large',10)
            return convert_master(trial)
        with patch('modmagic.harmony2x_fit.convert_master', side_effect=tight_image):
            with self.assertRaises(Harmony2xCapacityError):
                fit_master(master, allow_refit=False)
            result = fit_master(master)
        self.assertEqual(result.report['double_rate_refit']['samples'],[1])
        self.assertEqual(master.events,result.events)
        self.assertEqual(master.prepared[1].bits,8)
        for actual, expected in zip(_packets(result.rom,result.report,result.sample_settings),result.prepared,strict=True):
            np.testing.assert_array_equal(actual.pcm,expected.pcm)
            self.assertEqual(actual.loop_start,expected.loop_start)

    def test_q17_phase_preserves_odd_pitch_steps_and_retrigger_offsets(self):
        points = np.array([-88, 16, 96, -32], dtype=np.int16)
        packet = Prepared(points, bytes(), 0, 8, 1)
        voice = (1, 64, 1, 65535, 1 << 16)
        result = Result(b'', [replace(packet, pcm=points[:1]*0), packet],
                        [(0, {0:voice}), (1, {0:voice})], 2,
                        {'samples_per_frame':524, 'output_rate':524*FPS, 'led_filter':False,
                         'settings':{'dual_volume':True}, 'tracker_layout':'original-harmony-dual-2x-v1'}, [])
        source = points[((1 << 17) + np.arange(524) * 65535) // (1 << 17) % 4]
        expected = np.tile(source*64, 2)
        np.testing.assert_array_equal(render_result(result, raw_mix=True), expected)
        np.testing.assert_array_equal(make_renderer()(result), (expected >> DUAL.shift) * DUAL.preview_step)

    def test_single_file_export_preserves_same_name_master_and_report(self):
        mod = read_mod(DEMO)
        seed = convert(mod, sequence(mod), scope96(), [SampleSettings(bits=8) for _ in mod.samples])
        with TemporaryDirectory() as directory:
            master = Path(directory) / 'DEMO.bin'
            output = master.with_suffix('.CU')
            save_result(seed, master)
            old_report = master.with_suffix('.json').read_bytes()
            stage, info = stage_player(DEMO, output, master=master)
            try:
                self.assertFalse(output.exists())
                stage.publish()
            finally:
                stage.close()
            self.assertEqual(output.stat().st_size, 32768)
            self.assertEqual(info['samples_per_frame'], 524)
            self.assertAlmostEqual(info['output_rate'], FPS*524)
            self.assertEqual(master.read_bytes(), seed.rom)
            self.assertEqual(master.with_suffix('.json').read_bytes(), old_report)
            self.assertEqual({p.name for p in Path(directory).iterdir()},
                             {'DEMO.bin','DEMO.CU','DEMO.json','DEMO.cu.json'})
