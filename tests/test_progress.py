"""Progress must preserve exports and safely retire stale GUI calculations."""
import tempfile
import pickle
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import test_converter
from modmagic.convert import Settings,SampleSettings,convert,estimate_size,render_result
from modmagic.module import read_mod,sequence
from modmagic.progress import BuildStep,Cancelled,Relay,StageEstimate,WorkUnits,optimization_progress
from modmagic.gui import App


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.path=Path(self.temp.name)/'progress.mod';test_converter.fixture(self.path)
        self.mod=read_mod(self.path);self.timeline=sequence(self.mod)
        self.options=[SampleSettings() for _ in range(31)]

    def tearDown(self):self.temp.cleanup()

    def test_progress_preserves_rom_preview_and_size(self):
        settings=Settings(event_codec='channel-lz')
        baseline=convert(self.mod,self.timeline,settings,self.options)
        updates=[]; callback=lambda fraction,message:updates.append((fraction,message))
        observed=convert(self.mod,self.timeline,settings,self.options,progress=callback)
        size=estimate_size(self.mod,self.timeline,settings,self.options,progress=callback)
        np.testing.assert_array_equal(render_result(baseline),render_result(observed,progress=callback))
        self.assertEqual(baseline.rom,observed.rom)
        self.assertEqual(size['used_bytes'],observed.report['used_bytes'])
        self.assertTrue(any('Compressing voice' in message for _,message in updates))
        self.assertTrue(any('Rendering Atari audio' in message for _,message in updates))
        self.assertTrue(all(fraction is None or 0<=fraction<=1 for fraction,_ in updates))
        self.assertEqual(updates[-1][0],1)

    def test_cancellation_checked_even_when_notifications_are_throttled(self):
        cancelled=threading.Event();updates=[]
        relay=Relay(lambda *args:updates.append(args),cancelled,interval=100)
        relay(0,'starting');relay(.5,'working');self.assertEqual(len(updates),1)
        cancelled.set()
        with self.assertRaises(Cancelled):relay(.6,'still working')
        with self.assertRaises(Cancelled):
            estimate_size(self.mod,self.timeline,Settings(),self.options,progress=relay)

    def test_steps_advance_through_throttling_and_nested_restarts(self):
        updates=[]
        cancelled=threading.Event()
        relay=Relay(lambda *args:updates.append(args),cancelled,interval=100)
        search=BuildStep(relay,1,3,'Search')
        for fraction in (0.8, 1, None, 0.1, 1):
            search(fraction,'Comparing another candidate')
        BuildStep(relay,2,3,'Render')
        saving=BuildStep(relay,3,3,'Save')
        self.assertEqual([f for f,_ in updates],[0,1/3,2/3])
        self.assertIn('Step 3 of 3',updates[-1][1])
        cancelled.set()
        with self.assertRaises(Cancelled):saving(None,'Writing audio')

    def test_eta_uses_only_clocked_units_from_the_current_batch(self):
        estimate=StageEstimate()
        def blocks(done,task='selectors'):
            return WorkUnits(f'Searching {done}/80 blocks',done,80,task)
        for instant,done in ((0,8),(.6,16),(1.2,24)):
            estimate.observe(blocks(done),instant)
        self.assertEqual(estimate.remaining(1.2),4)
        self.assertIn('left in this batch',optimization_progress(.64,estimate.remaining(1.2)))
        self.assertIsNone(estimate.remaining(10))
        self.assertNotIn('left',optimization_progress(.64,estimate.remaining(10)))
        estimate.observe(blocks(4,'different pool'),11)
        self.assertIsNone(estimate.remaining(11))
        estimate.observe('Packing song events',12)
        self.assertIsNone(estimate.remaining(12))
        self.assertNotIn('100%',optimization_progress(.9999))

    def test_counted_step_survives_worker_serialization(self):
        messages=[]
        step=BuildStep(lambda fraction,msg:messages.append((fraction,msg)),2,3,'Search')
        step(None,WorkUnits('Selectors · 64/256',64,256,'selector blocks'))
        fraction,message=pickle.loads(pickle.dumps(messages[-1]))
        self.assertEqual(fraction,1/3)
        self.assertIsInstance(message,WorkUnits)
        self.assertEqual((message.completed,message.total),(64,256))
        self.assertIn('64/256',message)

    def test_trace_layout_batches_advance_the_fitter_without_restarting_the_gauge(self):
        from test_optimize import OptimizeTests
        from modmagic.fit import fit_cartridge
        mod,timeline,options=OptimizeTests().fixture()
        settings=Settings(auto_fit=False,trace_depth=0,trace_pool_limit=256)
        updates=[]
        fit_cartridge(mod,timeline,settings,options,lambda f,msg:updates.append((f,msg)),
                      quality='best fit',formats={('pcm',8),('traceflex',8)},max_divide=1,objective='full')
        fractions=[f for f,_ in updates if f is not None]
        self.assertEqual(fractions,sorted(fractions))
        counts=[(f,m) for f,m in updates if isinstance(m,WorkUnits) and 'Screening Trace' in m]
        self.assertTrue(counts)
        self.assertLess(counts[0][0],counts[-1][0])
        self.assertEqual(counts[-1][1].completed,counts[-1][1].total)
        self.assertIn('Instrument 1',counts[-1][1])

    def pump(self,app,condition,timeout=10):
        deadline=time.monotonic()+timeout
        while not condition():
            if time.monotonic()>deadline:self.fail('GUI worker did not reach expected state')
            app.update();time.sleep(.01)
        app.update()

    def test_gui_latest_size_only_and_conversion_progress(self):
        app=App();app.withdraw()
        app.select_rate(1)
        started=[];active=0;peak=0;lock=threading.Lock();release=threading.Event()
        def fake_size(mod,timeline,settings,options,progress=None):
            nonlocal active,peak
            with lock:active+=1;peak=max(peak,active);started.append(settings.gain)
            try:
                while not release.is_set():
                    progress(None,'Testing sample choices');time.sleep(.01)
                progress(1,'Size ready')
                return dict(used_bytes=10000,requested_bytes=10000,auto_fit_changes=[],
                    sample_bytes=0,event_bytes=0,fixed_bytes=10000,alignment_bytes=0,
                    sample_sizes=[0]*31,error=None)
            finally:
                with lock:active-=1
        try:
            with patch('modmagic.gui.estimate_size',side_effect=fake_size):
                app.loaded((self.mod,self.timeline))
                self.pump(app,lambda:len(started)==1 and 'Testing sample' in app.size_activity.message)
                self.assertTrue(app.size_activity.running)
                self.assertEqual(str(app.size_activity.bar['mode']),'determinate')
                self.assertEqual(float(app.size_activity.bar['value']),0)
                app.gain.set(2);app.gain.set(3)
                self.pump(app,lambda:len(started)==2)
                self.assertEqual(started,[1,3]);self.assertEqual(peak,1)
                release.set();self.pump(app,lambda:not app.size_running and not app.size_activity.running)
                self.assertEqual(app.size_activity.message,'Complete')
                self.assertEqual(float(app.size_activity.bar['value']),100)

            # Exercise the real conversion worker, audio renderer and file save
            # into a temporary export folder, with UI progress polling active.
            app.gain.set(1)
            app.reference_mode.set('native8')
            messages=[];values=[];original=app.work_activity.update_progress
            def observe(fraction,message):
                messages.append(message)
                original(fraction,message)
                values.append(float(app.work_activity.bar['value']))
            with patch('modmagic.gui.ROOT',Path(self.temp.name)),patch.object(app.work_activity,'update_progress',side_effect=observe):
                app.build_rom(standard_z=False)
                self.assertTrue(app.work_activity.running)
                self.pump(app,lambda:not app.busy and app.output_path is not None,timeout=30)
                self.assertEqual(app.output_path.stat().st_size,32768)
                self.assertTrue(app.output_path.with_suffix('.wav').exists())
                self.assertEqual(float(app.work_activity.bar['value']),100)
                self.assertTrue(any('audio preview' in message for message in messages))
                self.assertEqual(values,sorted(values))
                self.assertTrue(any('Step 1 of 3' in msg for msg in messages))
                self.assertTrue(any('Step 2 of 3' in msg for msg in messages))
                self.assertTrue(any('Step 3 of 3' in msg for msg in messages))
                self.assertLess(max(values),100)
        finally:
            release.set();app.close()

    def test_gui_compression_respects_locks_and_undo(self):
        app=App();app.withdraw()
        try:
            app.loaded((self.mod,self.timeline));app.options[0].locked=True;app.options[0].codec='pcm'
            for option in app.options[1:]: option.codec='auto'; option.divide=7
            app.compress_samples()
            self.assertEqual(app.options[0].codec,'pcm')
            self.assertTrue(all(o.codec=='native' and o.bits==8 and o.divide==1 for o in app.options[1:]))
            app.all_bits(4)
            self.assertTrue(all(o.codec=='pcm' for o in app.options))
            app.undo_sample_change()
            self.assertEqual(app.options[1].codec,'native')
            app.undo_sample_change()
            self.assertEqual(app.options[0].codec,'pcm')
            self.assertTrue(all(o.codec=='auto' and o.divide==7 for o in app.options[1:]))
        finally:app.close()

    def test_gui_errors_stop_activity(self):
        app=App();app.withdraw()
        app.select_rate(1)
        try:
            with patch('modmagic.gui.estimate_size',side_effect=ValueError('invalid sample')):
                app.loaded((self.mod,self.timeline))
                self.pump(app,lambda:app.size_activity.message=='Failed')
                self.assertFalse(app.size_activity.running)
                self.assertIn('invalid sample',app.size_text.get())
            with patch('modmagic.gui.messagebox.showerror') as error_dialog:
                def fail(progress):progress(.25,'Building');raise ValueError('failed build')
                app.work('Converting to BIN',fail,lambda value:None,with_progress=True)
                self.pump(app,lambda:not app.busy)
                self.assertFalse(app.work_activity.running)
                self.assertEqual(float(app.work_activity.bar['value']),0)
                error_dialog.assert_called_once()
        finally:app.close()


if __name__=='__main__':unittest.main()
