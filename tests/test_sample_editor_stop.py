from dataclasses import replace
import threading
import time
import unittest
from unittest.mock import patch

from build_demo import ROOT
from modmagic.convert import prepare
from modmagic.gui import App
from modmagic.module import read_mod, sequence
from modmagic.progress import Cancelled


class EditorStopTests(unittest.TestCase):
    def test_apply_commits_real_worker_packet_and_reuses_waveform(self):
        app = App()
        self.addCleanup(app.close)
        app.withdraw()
        song = read_mod(ROOT/'examples/Mod-Magic-Demo.mod')
        with patch.object(app, 'schedule_size'):
            app.loaded((song, sequence(song)))
            app.samples.selection_set('0')
            app.update()
            app.svars['codec'].set('vq16')
            app.svars['force_codec'].set(True)
            request = app.packet_request
            app.apply_sample()
            self.assertTrue(app.busy)
            end = time.monotonic() + 10
            while app.busy and time.monotonic() < end:
                app.update()
                time.sleep(.01)
            self.assertFalse(app.busy)
            self.assertEqual(app.options[0].codec, 'vq16')
            self.assertIs(app.packet_request, request)
            self.assertEqual(request.future.result().bits, 16)
            with patch.object(app, 'draw_sample_comparison') as draw:
                app.refresh_sample()
                self.assertIs(draw.call_args.args[1], request.future.result().pcm)

    def test_stop_discards_waveform_and_pending_audition_and_allows_new_action(self):
        app = App()
        self.addCleanup(app.close)
        app.withdraw()
        song = read_mod(ROOT/'examples/Mod-Magic-Demo.mod')
        started = threading.Event()
        ended = threading.Event()
        def prepare_draft(_fn, args, relay):
            if not started.is_set():
                started.set()
                relay.cancelled.wait(3)
                ended.set()
                raise Cancelled()
            _, _, settings, _, i, option = args
            return prepare(song.samples[i], replace(option, codec='pcm'), settings.filter)
        def settle():
            end = time.monotonic() + 3
            while app.busy and time.monotonic() < end:
                app.update()
                time.sleep(.01)
            self.assertFalse(app.busy)
        with (patch.object(app, 'schedule_size'), patch.object(app, 'play') as play,
              patch('modmagic.sample_editor.run_isolated', side_effect=prepare_draft) as search):
            app.loaded((song, sequence(song)))
            app.samples.selection_set('0')
            app.update()
            app.svars['codec'].set('vq16')
            request = app.packet_request
            request.start()
            self.assertTrue(started.wait(1))
            app.refresh_sample()
            app.audition_sample(True)
            self.assertIs(app.packet_request, request)
            app.stop()
            self.assertTrue(ended.wait(1))
            settle()
            self.assertEqual(search.call_count, 1)
            play.assert_not_called()
            app.refresh_sample()
            self.assertIs(app.packet_request, request)
            self.assertIn('stopped', app.sample_details.get().lower())
            app.audition_sample(True)
            settle()
            self.assertEqual(search.call_count, 2)
            play.assert_called_once()
