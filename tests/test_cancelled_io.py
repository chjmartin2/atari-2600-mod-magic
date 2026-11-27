from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from modmagic.export_files import stage_export
from modmagic.original_playback import decode_original
from modmagic.progress import Cancelled, Relay


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.target = self.root / 'previous.bin'
        self.result = SimpleNamespace(rom=b'new ROM', report={'output_rate': 15734.26})
        self.audio = np.arange(400000, dtype=np.int16)

    def seed(self):
        for ext in ('.bin', '.wav', '.json'):
            self.target.with_suffix(ext).write_bytes(b'old' + ext.encode())

    def test_stop_during_stage_and_after_worker_finishes(self):
        self.seed()
        def stop(_, message):
            if message == 'Preparing audio preview':
                raise Cancelled()
        with self.assertRaises(Cancelled):
            stage_export(self.result, self.audio, self.target, progress=stop)
        ready = stage_export(self.result, self.audio, self.target)
        ready.close()
        self.assertEqual(len(list(self.root.iterdir())), 3)
        for ext in ('.bin', '.wav', '.json'):
            self.assertEqual(self.target.with_suffix(ext).read_bytes(), b'old' + ext.encode())

    def test_commit_and_retry_completed_commit(self):
        self.seed()
        ready = stage_export(self.result, self.audio, self.target)
        self.addCleanup(ready.close)
        self.assertEqual(ready.publish(), self.target)
        self.assertEqual(ready.publish(), self.target)
        self.assertEqual(self.target.read_bytes(), self.result.rom)
        self.assertEqual(json.loads(self.target.with_suffix('.json').read_text()), self.result.report)
        with wave.open(str(self.target.with_suffix('.wav')), 'rb') as wav:
            self.assertEqual(wav.getframerate(), 15734)
            self.assertEqual(wav.readframes(wav.getnframes()), self.audio.tobytes())
        self.assertEqual(len(list(self.root.iterdir())), 3)

    def test_mid_commit_failure_restores_previous_set_with_and_without_links(self):
        for hard_links in (True, False):
            with self.subTest(hard_links=hard_links):
                self.seed()
                self.target.with_suffix('.json').unlink()
                ready = stage_export(self.result, self.audio, self.target)
                self.addCleanup(ready.close)
                real_replace = os.replace
                def fail_install(source, destination):
                    if Path(destination) == self.target:
                        raise PermissionError('cartridge in use')
                    real_replace(source, destination)
                with patch('modmagic.export_files.os.replace', side_effect=fail_install), \
                     patch('modmagic.export_files.os.link', side_effect=os.link if hard_links else OSError()):
                    with self.assertRaises(PermissionError):
                        ready.publish()
                self.assertEqual(self.target.read_bytes(), b'old.bin')
                self.assertEqual(self.target.with_suffix('.wav').read_bytes(), b'old.wav')
                self.assertFalse(self.target.with_suffix('.json').exists())
                self.assertEqual(ready.staged.read_bytes(), self.result.rom)
                ready.publish()
                self.assertEqual(self.target.read_bytes(), self.result.rom)
                self.assertEqual(len(list(self.root.iterdir())), 3)

    def test_private_audition_survives_cross_drive_copy_until_user_saves(self):
        target = self.root / 'exports' / 'music.BIN'
        scratch = self.root / 'auditions'
        ready = stage_export(self.result, self.audio, target, stage_root=scratch)
        self.addCleanup(ready.close)
        self.assertFalse(target.parent.exists())
        self.assertEqual(ready.staged.parent.parent, scratch)
        audition = {p.name:p.read_bytes() for p in ready.staged.parent.iterdir()}
        with patch('modmagic.export_files.os.link', side_effect=OSError('different volumes')):
            self.assertEqual(ready.publish(), target)
        self.assertEqual({p.name:p.read_bytes() for p in target.parent.iterdir()}, audition)
        self.assertEqual(list(scratch.iterdir()), [])

    def test_convert_without_saving_then_discard(self):
        target = self.root / 'exports' / 'music.BIN'
        ready = stage_export(self.result, self.audio, target, stage_root=self.root / 'private')
        ready.close()
        self.assertFalse(target.parent.exists())
        self.assertFalse(ready.staged.exists())
        with self.assertRaisesRegex(RuntimeError, 'discarded'):
            ready.publish()

    def test_obsolete_targets_cannot_publish_standalone_images(self):
        target = self.root / 'exports' / 'music.BIN'
        for retired in ('tracker', 'encore'):
            self.result.report['settings'] = {'cartridge_target':retired}
            with self.subTest(retired=retired), self.assertRaisesRegex(ValueError, 'Original Harmony'):
                stage_export(self.result, self.audio, target)
        self.assertFalse(target.parent.exists())

    def test_physical_players_can_be_auditioned_with_all_companions(self):
        from modmagic.encore_arm.export import stage_player as encore
        from modmagic.harmony2x_export import stage_player as original
        scratch = self.root / 'auditions'
        def build_double(*args, progress):
            staged, canonical = args[4], args[8]
            self.assertEqual(canonical, (self.root / 'original' / 'SONG.BIN').resolve())
            staged.write_bytes(b'original')
            staged.with_suffix('.bin.json').write_bytes(b'report')
            staged.with_suffix('.bin.wav').write_bytes(b'audio')
            return {'preview_audio':staged.with_suffix('.bin.wav').name}
        def build_encore(*args, progress):
            staged, manifest = args[4], args[9]
            staged.write_bytes(b'player')
            staged.with_name('12345678.BIN').write_bytes(b'samples')
            staged.with_name(manifest).write_bytes(b'report')
            staged.with_suffix('.cu.wav').write_bytes(b'audio')
            return {'preview_audio':staged.with_suffix('.cu.wav').name, 'bank':'12345678.BIN'}
        with patch('modmagic.harmony2x_export._build', side_effect=build_double):
            classic, _ = original('demo.mod', self.root / 'original' / 'SONG.BIN', stage_root=scratch)
        self.addCleanup(classic.close)
        with patch('modmagic.encore_arm.export.build_to_stage', side_effect=build_encore):
            extended, _ = encore('demo.mod', self.root / 'encore' / 'SONG.CU', '2x', stage_root=scratch)
        self.addCleanup(extended.close)
        for stage, count in ((classic,3), (extended,4)):
            self.assertFalse(stage.target.parent.exists())
            audition = {p.name:p.read_bytes() for p in stage.staged.parent.iterdir()}
            self.assertEqual(len(audition), count)
            self.assertEqual(stage.publish(), stage.target)
            self.assertEqual({p.name:p.read_bytes() for p in stage.target.parent.iterdir()}, audition)


class OriginalPlaybackTests(unittest.TestCase):
    def test_explicit_stop_reaps_active_decoder_and_removes_temporary_output(self):
        real_popen = subprocess.Popen
        children = []
        cancel = threading.Event()
        def launch(_command, **kwargs):
            child = real_popen([sys.executable, '-c', 'import time; time.sleep(25)'], **kwargs)
            children.append(child)
            return child
        def tick(_, message):
            if message.startswith('Rendering'):
                cancel.set()
        relay = Relay(tick, cancel, interval=0)
        with tempfile.TemporaryDirectory() as work, \
             patch('modmagic.original_playback.shutil.which', return_value='ffmpeg'), \
             patch('modmagic.original_playback.subprocess.Popen', side_effect=launch):
            with self.assertRaises(Cancelled):
                decode_original('song.mod', 8., work, progress=relay)
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll())
            self.assertEqual(list(Path(work).iterdir()), [])

    def test_success_loads_complete_pcm_and_closes_scratch(self):
        program = ('import sys,wave; w=wave.open(sys.argv[1],"wb"); '
                   'w.setparams((1,2,44100,0,"NONE","not compressed")); '
                   'w.writeframes(bytes([1,0,255,255])*150000); w.close()')
        real_popen = subprocess.Popen
        def launch(command, **kwargs):
            return real_popen([sys.executable, '-c', program, command[-1]], **kwargs)
        with tempfile.TemporaryDirectory() as work, \
             patch('modmagic.original_playback.shutil.which', return_value='ffmpeg'), \
             patch('modmagic.original_playback.subprocess.Popen', side_effect=launch):
            pcm = decode_original('song.mod', 8., work)
            np.testing.assert_array_equal(pcm, np.tile([1,-1], 150000))
            self.assertEqual(list(Path(work).iterdir()), [])
