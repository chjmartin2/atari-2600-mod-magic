from dataclasses import replace,asdict
from functools import partial
from pathlib import Path
from unittest.mock import patch
import multiprocessing
import os
import itertools,tempfile,time,unittest
from tkinter import ttk
import numpy as np
from modmagic.gui import App
from modmagic.tuner import SampleTuner
from modmagic.module import read_mod,sequence
from modmagic.fit import Candidate,allocate,fidelity,acceptable,usage_profiles,fit_cartridge
from modmagic.convert import SampleSettings,prepare

ROOT=Path(__file__).resolve().parents[1]

def _blocking_fit(marker,*_args,progress):
    # Emulate a native call with no progress/cancellation callbacks.
    Path(marker).write_text(str(os.getpid()))
    time.sleep(30)


def widgets(parent):
    for child in parent.winfo_children():
        yield child
        yield from widgets(child)


class AllocationTests(unittest.TestCase):
    def test_zimtohrli_selects_smallest_raw_distance_across_finalists_and_refinements(self):
        from test_optimize import OptimizeTests
        from modmagic.convert import Settings,plan_rom
        from modmagic.fit import ZIMTOHRLI
        from modmagic.song_snr import SongReference,render_plan
        mod,timeline,options=OptimizeTests().fixture()
        settings=Settings(auto_fit=False,trace_depth=1)
        original=SongReference(mod,timeline,settings)
        distances={}

        def distance(reference,pcm):
            np.testing.assert_array_equal(reference.values,original.values)
            self.assertEqual(reference.rate,original.rate)
            # Each distinct later render receives a lower score; repeats retain theirs.
            key=pcm.tobytes()
            if key not in distances:distances[key]=1/(len(distances)+2)
            return distances[key]

        updates=[]
        with tempfile.TemporaryDirectory() as directory, patch('modmagic.perceptual.score_render',side_effect=distance):
            mod.path=Path(directory)/'synthetic.mod'
            mod.path.write_bytes(mod.samples[0].pcm.tobytes())
            fitted,report=fit_cartridge(mod,timeline,settings,options,quality='best fit',
                formats={('pcm',8),('pcm',4)},max_divide=4,objective=ZIMTOHRLI,on_candidate=updates.append)
        seen=set()
        incumbents={}
        for event in updates:
            if 'values' in event:
                seen.add((event['scope'],event['id']))
            if 'incumbent' in event:
                scope,key=event['scope'],event['incumbent']
                self.assertIn((scope,key),seen)
                self.assertNotEqual(incumbents.get(scope),key)
                incumbents[scope]=key
        self.assertIn('fit:1',incumbents)
        self.assertEqual(incumbents['song'],updates[-1]['selected'])
        self.assertTrue(report['fits'])
        self.assertEqual(report['optimization_objective'],ZIMTOHRLI)
        trials=report['zimtohrli_trials']
        self.assertEqual({row['stage'] for row in trials},{'finalist','refinement'})
        self.assertGreater(len(distances),1)
        self.assertEqual([row['distance'] for row in trials if row['selected']],[min(distances.values())])
        self.assertEqual(report['song_zimtohrli_distance'],min(distances.values()))
        prepared,_,events,frames,*_=plan_rom(mod,timeline,settings,fitted,True,sections=False)
        pcm=render_plan(timeline,settings,prepared,events,frames)
        self.assertEqual(distances[pcm.tobytes()],report['song_zimtohrli_distance'])

    def test_explicit_format_is_exported_even_for_a_short_sample(self):
        from test_optimize import OptimizeTests
        from modmagic.convert import Settings,convert
        from modmagic.sample_codec import FORMAT
        mod,timeline,options=OptimizeTests().fixture()
        options[0].trim=120
        settings=Settings(auto_fit=False)
        updates=[]
        fitted,report=fit_cartridge(mod,timeline,settings,options,lambda f,_: updates.append(f),
                                   quality='best fit',formats={('vq16',8)},max_divide=2,objective='full')
        self.assertTrue(report['fits'])
        self.assertEqual(fitted[0].codec,'vq16')
        self.assertLessEqual(fitted[0].divide,2)
        with tempfile.TemporaryDirectory() as directory:
            mod.path=Path(directory)/'synthetic.mod'
            mod.path.write_bytes(mod.samples[0].pcm.tobytes())
            self.assertEqual(convert(mod,timeline,settings,fitted).prepared[1].bits,FORMAT)
        self.assertIsNotNone(report['song_total_snr_db'])
        milestones=[f for f in updates if f is not None]
        self.assertEqual((milestones[0],milestones[-1]),(0,1))
        self.assertEqual(milestones,sorted(milestones))

    def test_pcm_rate_cap_can_reject_a_fit_available_to_best_fit(self):
        from test_optimize import OptimizeTests
        from modmagic.convert import Settings
        mod,timeline,options=OptimizeTests().fixture()
        sample=mod.samples[0]
        sample.pcm=np.random.default_rng(0).integers(-100,101,50_000,dtype=np.int8)
        sample.loop_start=sample.loop_end=len(sample.pcm)
        settings=Settings(auto_fit=False)
        _,failure=fit_cartridge(mod,timeline,settings,options,quality='best fit',
                                formats={('pcm',8)},max_divide=1)
        self.assertFalse(failure['fits'])
        self.assertGreater(failure['used_bytes'],32768)
        _,success=fit_cartridge(mod,timeline,settings,options,quality='best fit',
                                formats={('pcm',8)},max_divide=4)
        self.assertTrue(success['fits'])

    def test_allocation_matches_exhaustive_mixed_format_choices(self):
        groups=[[Candidate(SampleSettings(codec=codec,bits=bits),size,dict(score=score)) for codec,bits,size,score in row]
                for row in ((('pcm',8,80,0),('pcm',4,40,.2),('vq16',8,24,.7)),
                            (('pcm',8,80,0),('pcm',4,40,.8),('vq16',8,24,.1)))]
        weights=[1,1]
        for budget in (48,64,80,104,160):
            actual=allocate(groups,weights,budget)
            expected=min(sum(c.metrics['score'] for c in combination) for combination in itertools.product(*groups)
                         if sum(c.size for c in combination)<=budget)
            self.assertAlmostEqual(sum(c.metrics['score'] for c in actual),expected)
        mixed=allocate(groups,weights,64)
        self.assertEqual([(c.option.codec,c.option.bits) for c in mixed],[('pcm',4),('vq16',8)])

    def test_dc_cannot_hide_disappearing_instrument(self):
        from modmagic.module import Sample
        source=Sample('lead',np.rint(70*np.sin(np.arange(4096)*.17)).astype(np.int8),64,0,4096,4096)
        reference=prepare(source,SampleSettings(bits=8))
        damaged=replace(reference,pcm=np.full_like(reference.pcm,60))
        metrics=fidelity(reference,damaged,[(8287,16,1)])
        self.assertLess(metrics['level_ratio'],.01);self.assertFalse(acceptable(metrics))


class TunerTests(unittest.TestCase):
    def setUp(self):
        self.app=App();self.app.withdraw()
        self.mod=read_mod(ROOT/'examples/Mod-Magic-Demo.mod');self.timeline=sequence(self.mod)
        self.app.loaded((self.mod,self.timeline))
        self.tuner=SampleTuner(self.app);self.app.sample_tuner=self.tuner;self.tuner.withdraw()
        self.pump(lambda:self.tuner.validated_revision==self.tuner.revision)
    def tearDown(self):self.app.close()
    def pump(self,condition,timeout=15):
        end=time.monotonic()+timeout
        while not condition():
            if time.monotonic()>end:self.fail('Tuner timed out: '+self.tuner.status.get())
            self.app.update();time.sleep(.01)

    def test_draft_sliders_audition_and_apply(self):
        t=self.tuner;i=t.index;original=[asdict(o) for o in self.app.options]
        t.format.set('PCM 4-bit');t.divide.set(2);t.gain.set(1.25);t.locked.set(True);t.edit()
        self.pump(lambda:t.validated_revision==t.revision)
        self.assertEqual(original,[asdict(o) for o in self.app.options])
        self.assertEqual((t.options[i].bits,t.options[i].divide,t.options[i].gain,t.options[i].locked),(4,2,1.25,True))
        with patch.object(self.app,'play') as play:
            t.play(False);t.play(True)
            self.assertEqual(play.call_count,2)
            self.assertEqual(play.call_args.args[1],31400)
        t.apply()
        self.assertTrue(t.closed);self.assertFalse(self.app.fit.get())
        self.assertEqual(self.app.options[i].divide,2)
        self.app.undo_sample_change();self.assertEqual(original,[asdict(o) for o in self.app.options])

    def test_sample_transports_and_mix_use_the_selected_physical_clock(self):
        app=self.app
        app.samples.selection_set('0')
        app.select_sample()
        for target in ('harmony','encore-arm'):
            if target!=app.cartridge_target.get():
                app.cartridge_target.set(target)
                with patch.object(app,'play') as stale:
                    self.tuner.play(True)
                    self.tuner.mix_preview()
                    stale.assert_not_called()
                self.assertIn('Reopen the tuner',self.tuner.status.get())
                self.tuner.close()
                app.open_sample_tuner()
                self.tuner=app.sample_tuner
                self.tuner.withdraw()
            tuner=self.tuner
            for index,hz in enumerate((7850,15700,31400)):
                with self.subTest(target=target,rate=hz):
                    app.select_rate(index)
                    self.pump(lambda:tuner.quick is not None and tuner.validated_revision==tuner.revision)
                    self.assertEqual(tuner.quick[4][1],44100)
                    self.assertEqual(tuner.quick[5][1],hz)
                    with patch.object(app,'play') as play:
                        app.audition_sample(atari=True)
                        self.assertEqual(play.call_args.args[1],hz)
                        app.audition_sample(atari=False)
                        self.assertEqual(play.call_args.args[1],44100)
                        tuner.play(True)
                        self.assertEqual(play.call_args.args[1],hz)
                        play.reset_mock()
                        tuner.mix_preview()
                        self.pump(lambda:play.called)
                        self.assertEqual(play.call_args.args[1],hz)

    def test_cancel_preserves_project_and_native_rate_is_fixed(self):
        t=self.tuner;original=[asdict(o) for o in self.app.options]
        t.format.set('PCM 4-bit');t.divide.set(7);t.edit()
        t.format.set('Native /1');t.edit()
        self.assertEqual(t.divide.get(),1);self.assertEqual(t.options[t.index].bits,8)
        t.close();self.assertEqual(original,[asdict(o) for o in self.app.options])

    def test_native_quality_shortcut_slider_and_numeric_selection(self):
        t=self.tuner;i=t.index
        t.format.set('VQ16 shapes');t.divide.set(4);t.edit()
        self.assertEqual(t.native_slider.cget('state'),'disabled')
        self.assertIn('Native only',t.quality_text.get())
        t.native_button.invoke()
        self.assertEqual((t.options[i].codec,t.options[i].divide),('native',1))
        self.assertEqual(t.native_slider.cget('state'),'normal')
        t.native_slider.set(24)
        self.app.update();t.edit()
        self.assertEqual(t.options[i].quality_db,24)
        t.native_quality_box.set('9');t.native_quality_box.event_generate('<<ComboboxSelected>>')
        self.pump(lambda:t.validated_revision==t.revision)
        self.assertEqual(t.options[i].quality_db,9)
        expected=prepare(self.mod.samples[i],t.options[i],t.settings.filter)
        self.assertEqual(t.quick[1].packed,expected.packed)
        t.apply();self.assertEqual(self.app.options[i].quality_db,9)

    def test_latest_slider_change_wins_and_mix_preview_needs_no_export(self):
        t=self.tuner;t.format.set('PCM 4-bit')
        for divisor in (2,4,3):t.divide.set(divisor);t.edit()
        self.pump(lambda:t.validated_revision==t.revision)
        self.assertEqual(t.quick[1].divide,3)
        with patch.object(self.app,'play') as play:
            t.mix_preview();self.pump(lambda:play.called)
            self.assertGreater(len(play.call_args.args[0]),1000)
        self.assertEqual(t.validated_revision,t.revision)
        self.assertIsNone(self.app.output_path)

    def test_draft_updates_sample_and_whole_song_snr(self):
        t=self.tuner
        self.pump(lambda:' dB' in t.song_snr.get())
        opening=t.song_snr.get()
        self.assertIn('OpenMPT',opening)
        self.assertIn(' dB',t.tree.set(str(t.index),'cue'))
        self.assertEqual(t.tree.set(str(t.index),'snr'),'Exact')
        t.format.set('PCM 4-bit')
        t.divide.set(4)
        t.edit()
        self.pump(lambda:' dB' in t.song_snr.get())
        self.assertNotEqual(t.song_snr.get(),opening)
        self.assertIn(' dB',t.tree.set(str(t.index),'snr'))
        self.assertIn('Output dither on',t.song_snr.get())

    def test_flexible_trace_controls_match_the_built_instrument(self):
        from modmagic.convert import convert
        from modmagic.flex_trace import Geometry
        tuner=self.tuner
        index=tuner.index
        tuner.format.set('Flexible Trace')
        tuner.trace_pool.set(512)
        tuner.trace_points.set(60)
        tuner.trace_width.set(2)
        tuner.priority.set(2)
        tuner.edit()
        self.pump(lambda:tuner.validated_revision==tuner.revision)
        draft=tuner.quick[1]
        self.assertEqual(draft.trace_book.geometry,Geometry(512,60,2))
        tuner.apply()
        self.assertEqual(self.app.options[index].priority,2)
        built=convert(self.mod,self.timeline,self.app.settings(),self.app.options)
        self.assertEqual(built.prepared[index+1].trace_book,draft.trace_book)
        self.assertEqual(built.prepared[index+1].packed,draft.packed)

    def test_stop_suppresses_pending_mix_and_legacy_auto_is_explicit(self):
        t=self.tuner
        with patch.object(self.app,'play') as play:
            t.mix_preview();t.stop()
            self.pump(lambda:not t.running and t.pending is None)
            self.assertFalse(play.called)
        t.close()
        self.app.options[0]=SampleSettings(codec='auto',bits=4)
        self.tuner=SampleTuner(self.app);self.app.sample_tuner=self.tuner;self.tuner.withdraw()
        self.assertEqual(self.tuner.options[0].codec,'pcm')
        self.assertEqual(self.app.options[0].codec,'auto')
        self.tuner.reset_all();self.assertEqual(self.tuner.options[0].codec,'pcm')

    def test_stop_terminates_active_fit_and_preserves_validated_draft(self):
        t=self.tuner
        self.pump(lambda:not t.running)
        draft=[replace(option) for option in t.options]
        with tempfile.TemporaryDirectory() as tmp:
            marker=Path(tmp)/'started'
            with patch('modmagic.tuner._fit_draft',partial(_blocking_fit,marker)):
                t.optimize()
                self.pump(lambda:marker.is_file() and marker.stat().st_size>0)
                child=int(marker.read_text())
                self.assertIn(child,{p.pid for p in multiprocessing.active_children()})
                # Exercise the same callback as the button in the optimization row.
                t.cancel_fit_button.invoke()
                self.pump(lambda:not t.running,timeout=3)
                self.assertNotIn(child,{p.pid for p in multiprocessing.active_children()})
        self.assertIsNone(t.last_report)
        self.assertEqual(t.options,draft)
        self.assertEqual(t.validated_revision,t.revision)
        self.assertEqual(t.fit_progress.get(),'Optimization stopped')

    def test_stop_clears_debounce_and_replay_and_play_restarts_on_request(self):
        t=self.tuner
        self.pump(lambda:not t.running)
        t.replay.set(True)
        with patch.object(self.app,'play') as play:
            t.request()
            self.assertIsNotNone(t.debounce)
            self.assertTrue(t.want_play)
            self.app.stop()
            self.assertIsNone(t.debounce)
            self.assertIsNone(t.pending)
            self.assertIsNone(t.want_play)
            self.assertFalse(t.replay.get())
            self.assertFalse(t.running)
            self.app.update()
            play.assert_not_called()
            t.play(True)
            self.pump(lambda:play.called)
            self.assertEqual(play.call_count,1)

    def test_reset_and_optimizer_respect_protected_draft(self):
        t=self.tuner;i=t.index
        t.format.set('PCM 4-bit');t.divide.set(2);t.locked.set(True);t.edit()
        self.pump(lambda:t.validated_revision==t.revision)
        protected=replace(t.options[i])
        received=[]
        dispatch=self.app.search_event
        def observe(token,event):
            if t.fit_started is not None and 'values' in event:
                received.append((token,event))
            return dispatch(token,event)
        with patch.object(self.app,'search_event',side_effect=observe):
            # Select Quick for this protection and live-coordinate regression.
            t.optimize(replace(t.settings,trace_depth=0))
            token=t.fit_map_token
            t.tree.event_generate('<<TreeviewSelect>>')
            self.pump(lambda:t.last_report is not None and t.validated_revision==t.revision,30)
        self.assertTrue(received)
        self.assertTrue(all(incoming==token and len(e['values'])==5 for incoming,e in received))
        self.assertTrue(received[0][1]['scope'].startswith('fit:'))
        self.assertTrue(any(e['scope']=='song' for _,e in received))
        self.assertIsNone(t.fit_map_token)
        self.assertEqual(t.options[i],protected)
        t.reset_selected();self.assertEqual(t.options[i],t.original[i])

    def test_encore_tuner_can_open_the_shared_search_map(self):
        self.tuner.close()
        self.app.cartridge_target.set('encore-arm')
        self.app.open_sample_tuner()
        tuner=self.app.sample_tuner
        button=next(w for w in widgets(tuner) if isinstance(w,ttk.Button) and w['text']=='Search map')
        button.invoke()
        self.app.update_idletasks()
        self.assertTrue(self.app.pareto_view.window.winfo_viewable())
        self.assertFalse(self.app.pareto_running)

    def test_optimization_window_applies_dither_and_objective(self):
        t=self.tuner
        self.app.deiconify();t.deiconify();self.app.update()
        t.open_optimization()
        window=next(child for child in t.winfo_children() if child.winfo_toplevel()==child)
        controls=list(widgets(window))
        objective_box=next(w for w in controls if isinstance(w,ttk.Combobox) and 'Maximize total SNR' in w['values'])
        self.assertIn('Minimize whole-mix Zimtohrli distance',objective_box['values'])
        self.assertEqual(objective_box.get(),'Minimize whole-song Z and protect instrument presence')
        for label,selected in (('Maximize total SNR','Maximize total SNR'),('PCM only','PCM only'),
                               ('/16','/1'),('No fidelity minimum','No fidelity minimum')):
            box=next(w for w in controls if isinstance(w,ttk.Combobox) and label in w['values'])
            box.set(selected);box.event_generate('<<ComboboxSelected>>')
        next(w for w in controls if isinstance(w,ttk.Checkbutton) and w['text']=='Dither final TIA output').invoke()
        next(w for w in controls if isinstance(w,ttk.Button) and w['text']=='Go').invoke()
        self.assertIsNot(t.grab_current(),t)
        search_map=next(w for w in widgets(t) if isinstance(w,ttk.Button) and w['text']=='Search map')
        view=self.app.pareto_view
        token=t.fit_map_token
        self.assertIsNotNone(token)
        self.assertIsNone(view.window)
        search_map.invoke()
        self.app.update_idletasks()
        window=view.window
        self.assertTrue(window.winfo_viewable())
        view.close()
        search_map.invoke()
        self.assertIs(view.window,window)
        self.assertEqual(t.fit_map_token,token)
        self.pump(lambda:t.last_report is not None and t.validated_revision==t.revision,30)
        view.close()
        t.grab_set()
        search_map.invoke()
        self.assertIsNot(t.grab_current(),t)
        self.assertEqual(self.app.map_token,token)
        self.assertFalse(self.app.pareto_running)
        self.assertIn('song',view.scopes)
        self.assertEqual(view.end_message,'100% complete')
        self.assertEqual(t.last_report['snr_objective'],'full')
        self.assertEqual(t.last_report['allowed_formats'],['PCM 8-bit','PCM 4-bit'])
        self.assertEqual(t.last_report['max_divide'],1)
        self.assertEqual(t.fit_progress.get(),'100% complete')
        self.assertFalse(t.settings.output_dither)
        self.assertTrue(self.app.settings().output_dither)
        t.apply()
        self.assertFalse(self.app.settings().output_dither)
        self.app.undo_sample_change()
        self.assertTrue(self.app.settings().output_dither)
