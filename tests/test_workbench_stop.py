import multiprocessing
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from tkinter import ttk

from modmagic.convert import SampleSettings, Settings
from modmagic.fit import fit_cartridge
from modmagic.gui import App
from modmagic.module import read_mod, sequence
from modmagic.progress import Cancelled


def button(parent, label):
    for child in parent.winfo_children():
        if isinstance(child, ttk.Button) and child.cget('text') == label:
            return child
        found = button(child, label)
        if found is not None:
            return found


class TestFitMeasurements(unittest.TestCase):
    def test_live_observer_preserves_fit_choice_and_snr_fits_can_finish_without_dtw(self):
        mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        timeline=sequence(mod)
        settings=Settings(end=.5)
        options=[SampleSettings(bits=8) for _ in mod.samples]
        expected,original=fit_cartridge(mod,timeline,settings,options,objective='full')
        events=[]
        fitted,measured=fit_cartridge(mod,timeline,settings,options,objective='full',on_candidate=events.append)
        self.assertEqual(fitted,expected)
        self.assertEqual(measured['song_total_snr_db'],original['song_total_snr_db'])
        chosen=next(e['selected'] for e in events if 'selected' in e)
        self.assertTrue(any(e.get('scope')=='song' and e['id']==chosen for e in events))
        events.clear()
        with patch('modmagic.z_context.ZRenderScorer.whole_distance_pcm8',side_effect=RuntimeError('unavailable')):
            fitted,partial=fit_cartridge(mod,timeline,settings,options,objective='full',on_candidate=events.append)
        self.assertEqual(fitted,expected)
        self.assertTrue(any('Whole-song map unavailable' in w for w in partial['warnings']))
        self.assertTrue(any(e.get('scope','').startswith('fit:') for e in events))
        self.assertFalse(any(e.get('scope')=='song' for e in events))


class TestWorkbenchStop(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.app.withdraw()
        self.addCleanup(self.app.close)
        self.stop_button = button(self.app, '■ Stop')

    def pump(self, ready, seconds=30):
        deadline = time.monotonic() + seconds
        while not ready():
            self.app.update()
            self.assertLess(time.monotonic(), deadline, self.app.status.get())
            time.sleep(.005)

    def test_stop_discards_finished_unpublished_result_and_allows_new_work(self):
        app=self.app
        released=threading.Event()
        discard=Mock()
        done=Mock()
        app.work('First',lambda: 'prepared files',done,discard=discard)
        self.assertTrue(self.wait_without_tk(lambda:not app.tasks.empty()))
        self.stop_button.invoke()
        self.pump(lambda:not app.busy)
        discard.assert_called_once_with('prepared files')
        done.assert_not_called()
        self.assertIsNone(app.size_after)
        app.work('Second',lambda: True,lambda value: released.set())
        self.pump(released.is_set)

    @staticmethod
    def wait_without_tk(ready):
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            if ready():return True
            time.sleep(.005)
        return False

    def test_stop_ends_size_worker_and_scheduled_retry(self):
        app=self.app
        app.select_rate(1)
        mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        running,finished=threading.Event(),threading.Event()
        def estimate(*_,progress):
            running.set()
            try:
                while True:
                    progress(None,'Fitting')
                    time.sleep(.005)
            except Cancelled:
                finished.set()
                raise
        with patch('modmagic.gui.estimate_size',side_effect=estimate) as estimate_mock:
            app.loaded((mod,sequence(mod)))
            self.pump(running.is_set)
            self.stop_button.invoke()
            self.pump(lambda:finished.is_set() and not app.size_running)
            self.assertIsNone(app.size_after)
            self.assertEqual(estimate_mock.call_count,1)
            self.assertEqual(app.size_activity.message,'Stopped')

    def test_song_fit_button_streams_real_points_and_marks_chosen_mix(self):
        app=self.app
        app.select_rate(1)
        app.trace_depth.set('Quick')
        mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        app.loaded((mod,sequence(mod)))
        app.end.set(.8)
        observed=[]
        app.show_search_map()
        update=app.pareto_view.update_state
        def receive(event):
            if app.busy and 'values' in event:
                observed.append(event['scope'])
            update(event)
        with patch.object(app.pareto_view,'update_state',side_effect=receive), \
                patch('modmagic.gui.messagebox.showerror') as errors:
            button(app,'Optimize to fit 32 KiB').invoke()
            self.pump(lambda:not app.busy)
        errors.assert_not_called()
        self.assertTrue(any(scope.startswith('fit:') for scope in observed))
        self.assertIn('song',observed)
        song=app.pareto_view.scopes['song']
        self.assertIn(song.chosen,song.points)

    def test_superseded_fit_cannot_replace_or_finish_the_live_map(self):
        app=self.app
        previous=app.begin_search_map()
        current=app.begin_search_map()
        def point(key):
            return dict(id=key,scope='song',stage='Trial',values=[1]*5,bytes=12000,frontier=[key])
        app.pareto_queue.put((previous,point('earlier')))
        app.pareto_queue.put((current,point('current')))
        app.end_search_map(previous,'Previous fit complete')
        app.drain_search_map(finish=True)
        self.assertTrue(app.pareto_running)
        self.assertEqual(list(app.pareto_view.scopes['song'].points),['current'])
        self.stop_button.invoke()
        app.search_event(current,point('after-stop'))
        self.assertNotIn('after-stop',app.pareto_view.scopes['song'].points)

    def test_stop_kills_live_converter_and_preserves_existing_files(self):
        app=self.app
        mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Rhythm_is_a_dancer.mod')
        app.loaded((mod,sequence(mod)))
        with tempfile.TemporaryDirectory() as name, patch('modmagic.gui.ROOT',Path(name)), \
                patch('modmagic.gui.messagebox.showerror') as errors:
            out=Path(name)/'exports'
            out.mkdir()
            for ext in ('bin','json','wav'):
                (out/f'Rhythm_is_a_dancer-Harmony-Dual.{ext}').write_bytes(b'prior export')
            with patch.object(app, 'choose_export_destination',
                              return_value=out/'Rhythm_is_a_dancer-Harmony-Dual.bin'):
                button(app,'Export .BIN').invoke()
            self.pump(lambda:app.work_activity.message!='Converting to BIN' and
                      any(p.is_alive() for p in multiprocessing.active_children()))
            children=list(multiprocessing.active_children())
            self.stop_button.invoke()
            self.pump(lambda:not app.busy and not app.size_running)
            self.assertTrue(children)
            self.assertFalse(multiprocessing.active_children())
            self.assertEqual(app.pareto_view.end_message,'Search stopped')
            self.assertTrue(all(p.read_bytes()==b'prior export' for p in out.iterdir()))
            self.assertEqual(app.work_activity.message,'Stopped')
            errors.assert_not_called()


if __name__=='__main__':
    unittest.main()
