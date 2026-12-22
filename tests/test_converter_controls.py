"""GUI persistence, safe background fitting, and the actual preview slider."""
from dataclasses import asdict,replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest
import numpy as np
from modmagic.gui import App,main
from modmagic.module import Timeline,Voice,read_mod,sequence
from modmagic.convert import SampleSettings,convert,render_result
from modmagic.fit import fit_cartridge
from modmagic.scope_preview import ScopePreview

ROOT=Path(__file__).resolve().parents[1]


class ConverterControlsTests(unittest.TestCase):
    def setUp(self):
        self.app=App();self.app.withdraw()
        self.mod=read_mod(ROOT/'examples/Mod-Magic-Demo.mod');self.timeline=sequence(self.mod)
        self.app.loaded((self.mod,self.timeline))
    def tearDown(self):self.app.close()

    def test_openmpt_gui_default_and_legacy_reference_restore(self):
        app=self.app
        self.assertEqual(app.settings().reference_mode,'openmpt48')
        self.assertIn('192 kHz',app.studio.reference_check.cget('text'))
        app.trace_depth.set('Balanced')
        self.assertIn('up to 3',app.studio.effort_note.cget('text'))
        app.dual_volume.set(False)
        self.assertEqual(app.settings().reference_mode,'openmpt48')
        self.assertTrue(app.studio.reference_check.winfo_manager())
        app.dual_volume.set(True)
        self.assertEqual(app.settings().reference_mode,'openmpt48')
        legacy=asdict(app.settings())
        del legacy['reference_mode']
        app.pending_project=dict(settings=legacy,samples=[asdict(o) for o in app.options])
        app.loaded((self.mod,self.timeline))
        self.assertEqual(app.settings().reference_mode,'native8')

    def test_export_saved_master_passes_exact_master_to_worker(self):
        app=self.app
        with (patch('modmagic.gui.filedialog.askopenfilename',return_value='saved.bin'),
              patch('modmagic.gui.filedialog.asksaveasfilename',return_value='song2x.bin'),
              patch('modmagic.harmony2x_export.stage_player') as stage,
              patch.object(app,'work',side_effect=lambda label,build,done,**kwargs:build(None))):
            app.studio.project_menu.invoke('Export 2× from saved 1× master…')
        self.assertEqual(stage.call_args.kwargs['master'],Path('saved.bin'))
        self.assertTrue(stage.call_args.kwargs['exact_master'])
        self.assertTrue(stage.call_args.kwargs['isolated'])

    def test_encode_tab_saves_two_pass_search_and_source_only_start(self):
        app=self.app
        app.studio.workflow_box.current(1)
        app.studio.seed_check.invoke()
        self.assertTrue(app.encode_workflow().fit_samples)
        self.assertFalse(app.encode_workflow().use_saved)
        with TemporaryDirectory() as folder:
            path=Path(folder)/'song.modmagic.json'
            with patch('modmagic.gui.filedialog.asksaveasfilename',return_value=str(path)):
                app.save_project()
            data=json.loads(path.read_text())
            data['starting_cartridge']='absent.bin'
            path.write_text(json.dumps(data))
            app.studio.workflow_box.current(0)
            app.studio.seed_check.invoke()
            with patch.object(app,'work',side_effect=lambda _,load,done,**kw:done(load())):
                app.load_project(path)
        self.assertTrue(app.encode_workflow().fit_samples)
        self.assertFalse(app.encode_workflow().use_saved)
        self.assertEqual(app.studio.project_menu.entrycget('Export 2× from saved 1× master…','state'),'disabled')

    def test_project_reopens_at_the_selected_physical_player_and_rate(self):
        app=self.app
        with TemporaryDirectory() as folder:
            for target,rate in (('harmony',1),('encore-arm',0),('harmony',2),('encore-arm',2)):
                path=Path(folder)/(target+'.modmagic.json')
                app.cartridge_target.set(target)
                app.select_rate(rate)
                expected=app.selected_rate()
                label=app.studio.rate_box.get()
                with patch('modmagic.gui.filedialog.asksaveasfilename',return_value=str(path)):
                    app.save_project()
                app.select_rate((rate+1)%3)
                with patch.object(app,'work',side_effect=lambda label,load,done,**kw:done(load())):
                    app.load_project(path)
                self.assertEqual(app.cartridge_target.get(),target)
                self.assertEqual(app.selected_rate(),expected)
                self.assertEqual(app.studio.rate_box.get(),label)
                self.assertIn(label.split(' · ')[1],app.output_description.get())

    def test_retired_targets_reopen_as_physical_encore_for_conversion(self):
        app=self.app
        with TemporaryDirectory() as folder, patch.object(app,'work',side_effect=lambda _,read,done,**kw:done(read())):
            project=Path(folder)/'old.modmagic.json'
            for target in ('tracker','encore','encore-tracker'):
                with self.subTest(target=target):
                    data=dict(source=str(self.mod.path),encore_arm_rate='2x',settings=asdict(replace(app.settings(),cartridge_target=target,
                              size_kib=96,mixer_rate=7867)),samples=[asdict(o) for o in app.options])
                    if target!='tracker':
                        data['starting_cartridge']='old-image.3e'
                    project.write_text(json.dumps(data))
                    app.load_project(project)
                    self.assertEqual(app.cartridge_target.get(),'encore-arm')
                    self.assertEqual(app.studio.export.cget('text'),'Export .CU')
                    self.assertIn('physical Harmony Encore',app.status.get())
                    self.assertIsNone(app.player_preview_path)
                    self.assertIsNone(app.starting_cartridge)
                    if target=='tracker': self.assertEqual(app.selected_rate(),'0.5x')

    def test_audition_stays_private_and_export_retries_the_exact_build(self):
        app=self.app
        app.select_rate(1)
        app.end.set(.3)
        def now(_,build,done,**kwargs):
            done(build(lambda *args:None))
        with TemporaryDirectory() as folder, patch('modmagic.gui.exports_directory',return_value=Path(folder)/'exports'),patch.object(app,'work',side_effect=now):
            app.studio.convert.invoke()
            stage=app.pending_export
            self.assertEqual(stage.staged,app.output_path)
            self.assertFalse(stage.target.parent.exists())
            snapshot={name:stage.staged.with_name(name).read_bytes() for name in (stage.staged.name,*stage.sidecars)}
            project=Path(folder)/'draft.modmagic.json'
            with patch('modmagic.gui.filedialog.asksaveasfilename',return_value=str(project)):
                app.save_project()
            self.assertNotIn('starting_cartridge',json.loads(project.read_text()))
            with patch.object(app,'play') as play:
                app.studio.atari_audio.invoke()
                self.assertEqual(play.call_args.args[1],48000)
            with (patch.object(stage,'publish',side_effect=PermissionError('locked')),
                  patch('modmagic.gui.filedialog.asksaveasfilename',return_value=str(stage.target)),
                  patch('modmagic.gui.messagebox.showerror') as alert):
                app.studio.export.invoke()
                alert.assert_called_once()
            self.assertIs(app.pending_export,stage)
            self.assertFalse(stage.target.parent.exists())
            with (patch.object(app,'build_selected',side_effect=AssertionError('Export ran the encoder')),
                  patch('modmagic.gui.filedialog.asksaveasfilename',return_value=str(stage.target))):
                app.studio.export.invoke()
            self.assertEqual(app.output_path,stage.target)
            self.assertFalse(stage.staged.exists())
            for name,contents in snapshot.items():
                self.assertEqual(stage.target.with_name(name).read_bytes(),contents)

    def test_changing_rate_discards_the_unpublished_audition(self):
        app=self.app
        app.end.set(.3)
        with (TemporaryDirectory() as folder, patch('modmagic.gui.ROOT',Path(folder)),
              patch.object(app,'work',side_effect=lambda _,build,done,**kw:done(build(lambda *_:None)))):
            app.studio.convert.invoke()
            stage=app.pending_export
            app.select_rate(1)
            self.assertFalse(stage.staged.exists())
            self.assertFalse(stage.target.parent.exists())
            self.assertIsNone(app.pending_export)
            self.assertTrue(app.studio.atari_audio.instate(['disabled']))

    def test_saved_player_excerpt_uses_the_same_seek_origin_for_both_listening_buttons(self):
        import wave
        app=self.app
        pcm=np.zeros(480,np.int16)
        with TemporaryDirectory() as folder:
            image=Path(folder)/'MASTER2X.BIN'
            preview=image.with_suffix('.bin.wav')
            with wave.open(str(preview),'wb') as audio:
                audio.setparams((1,2,48000,len(pcm),'NONE','not compressed'))
                audio.writeframes(pcm.tobytes())
            app.player_preview_path=image
            app.player_report=dict(preview_audio=preview.name,preview_start_seconds=2.,preview_end_seconds=3.)
            with patch.object(app,'play') as play, patch('modmagic.gui.run_isolated',return_value=pcm) as job, \
                    patch.object(app,'work',side_effect=lambda desc,build,done,**kw:done(build(None))):
                app.play_original()
                cfg=job.call_args.args[1][2]
                self.assertEqual((cfg.start,cfg.end),(2.,3.))
                self.assertEqual(play.call_args.args[1:],(48000,2.))
                app.play_converted()
                self.assertEqual(play.call_args.args[1:],(48000,2.))

    def test_default_gui_build_scores_the_openmpt_reference_after_a_quick_build(self):
        app=self.app
        app.select_rate(1)
        app.end.set(.4)
        def run_now(label,build,done,**kwargs):
            done(build(lambda *args:None))
        with (TemporaryDirectory() as directory, patch('modmagic.gui.ROOT',Path(directory)),
              patch.object(app,'work',side_effect=run_now)):
            self.assertTrue(app.studio.legacy[1].instate(['disabled']))
            app.reference_mode.set('native8')
            app.build_rom(standard_z=False)
            quick=app.output_path
            self.assertEqual(app.result.report['settings']['reference_mode'],'native8')
            app.reference_mode.set('openmpt48')
            app.build_rom()
            self.assertTrue(quick.is_file())
            self.assertTrue(app.output_path.name.endswith('-OpenMPT48.bin'))
            self.assertEqual(app.result.report['openmpt48_search']['selected'],
                             app.result.report['rom_sha256'])
            self.assertEqual(app.result.report['preview_rate_hz'],48000)

    def test_launcher_loads_a_project_with_a_relative_mod_and_migrates_options(self):
        app=self.app
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            mod_path=folder/'song with spaces.mod'
            mod_path.write_bytes(self.mod.path.read_bytes())
            settings=asdict(app.settings())
            options=[asdict(o) for o in app.options]
            options[0].update(divide=32,locked=True)
            path=folder/'starting profile.modmagic.json'
            path.write_text(json.dumps(dict(source=mod_path.name,settings=settings,samples=options)))
            with (patch('sys.argv',['modmagic.gui',str(path)]),
                  patch('modmagic.gui.App',return_value=app),
                  patch.object(app,'after') as after, patch.object(app,'mainloop'),
                  patch.object(app,'work',side_effect=lambda desc,read,done,**kwargs:done(read()))):
                main()
                delay,opener,target=after.call_args.args
                self.assertEqual(opener,app.load_project)
                opener(target)
            self.assertEqual(app.mod.path,mod_path.resolve())
            self.assertEqual(app.settings().dual_volume,settings['dual_volume'])
            self.assertEqual(app.options[0].divide,16)
            self.assertTrue(app.options[0].locked)
            self.assertIn('legacy /32',app.status.get())

    def test_window_persists_and_other_layouts_keep_working(self):
        app=self.app;app.select_rate(1);app.apply_single_scope()
        self.assertEqual(app.settings().scope_window_ms,10)
        app.scope_window_ms.set(20);saved=asdict(app.settings())
        app.scope_window_ms.set(5)
        app.pending_project=dict(settings=saved,samples=[asdict(o) for o in app.options])
        app.loaded((self.mod,self.timeline));self.assertEqual(app.settings().scope_window_ms,20)
        app.channel_scopes.set(True);self.assertEqual(app.settings().scope_window_ms,0)
        app.apply_single_scope();self.assertEqual(app.settings().scope_window_ms,20)
        saved.pop('scope_window_ms')
        app.pending_project=dict(settings=saved,samples=[asdict(o) for o in app.options])
        app.loaded((self.mod,self.timeline));self.assertEqual(app.settings().scope_window_ms,0)

    def test_preview_slider_updates_settings_without_audio_changes(self):
        app=self.app
        app.select_rate(1)
        app.apply_single_scope()
        result=convert(self.mod,self.timeline,app.settings(),app.options)
        preview=ScopePreview(app,render_result(result,raw_mix=True))
        try:
            before=[asdict(o) for o in app.options]
            preview.change('25');preview.animate()
            self.assertEqual(app.settings().scope_window_ms,25)
            self.assertEqual(before,[asdict(o) for o in app.options])
            self.assertGreater(len(preview.canvas.find_all()),40)
            other=convert(self.mod,self.timeline,app.settings(),app.options)
            np.testing.assert_array_equal(render_result(result),render_result(other))
        finally:preview.close()

    def test_fit_applies_and_undo_restores_and_stale_result_is_rejected(self):
        app=self.app;before=[asdict(o) for o in app.options]
        def work(description,fn,done,**kwargs):
            options=[replace(o,codec='pcm',bits=4) for o in app.options]
            done((options,dict(used_bytes=12000,free_bytes=20768,changes=[])))
        with patch.object(app,'work',work):app.optimize_fit()
        self.assertTrue(all(o.bits==4 for o in app.options));app.undo_sample_change()
        self.assertEqual(before,[asdict(o) for o in app.options])
        def stale(description,fn,done,**kwargs):
            app.gain.set(1.5)
            done(([replace(o,codec='pcm',bits=4) for o in app.options],dict(used_bytes=1,free_bytes=32767,changes=[])))
        with patch.object(app,'work',stale):app.optimize_fit()
        self.assertEqual(before,[asdict(o) for o in app.options])
        self.assertIn('Settings changed during fitting',app.status.get())

    def test_export_keeps_sample_numbers_when_slots_are_empty(self):
        app=self.app
        app.select_rate(1)
        sample=self.mod.samples[0]
        empty=replace(sample,pcm=sample.pcm[:0],loop_start=0,loop_end=0)
        samples=[empty]*31
        samples[2]=sample
        samples[14]=self.mod.samples[1]
        mod=replace(self.mod,samples=samples)
        timeline=Timeline([(0.,(Voice(15,8000,48,1),Voice(16,8000,48,1),Voice(),Voice()))],
                          [],.1,[],[])
        app.loaded((mod,timeline))

        def run_export(description,build,done,**kwargs):
            done(build(lambda fraction,message:None))

        with (
            TemporaryDirectory() as temp,
            patch('modmagic.gui.ROOT',Path(temp)),
            patch.object(app,'work',run_export),
        ):
            app.reference_mode.set('native8')
            app.build_rom(standard_z=False)
            self.assertEqual(app.output_path.stat().st_size,32768)
            rows={row['sample']:row for row in app.result.report['sample_analysis']}
            self.assertEqual(set(rows),{3,15})
            self.assertNotIn('snr_exact',rows[3])
            self.assertTrue(rows[15]['snr_exact'])
            self.assertEqual(int(app.samples.set('14','bytes')),rows[15]['stored_bytes'])

    def test_fitter_preserves_fitting_plan_and_locks(self):
        options=self.app.options;before=[asdict(o) for o in options]
        # This randomized lock/overflow fixture exercises the original Quick tier.
        # The studio's default search effort is covered independently.
        settings=replace(self.app.settings(),trace_depth=0,reference_mode='native8')
        fitted,report=fit_cartridge(self.mod,self.timeline,settings,options)
        self.assertEqual(before,[asdict(o) for o in options])
        self.assertLessEqual(report['used_bytes'],32768)
        # A large random waveform forces lossy fitting; a second voice is locked.
        import test_optimize
        mod,timeline,opts=test_optimize.OptimizeTests().fixture()
        mod.samples[0].pcm=np.random.default_rng(42).integers(-100,101,50000,dtype=np.int8)
        mod.samples[0].loop_end=50000
        opts[1]=SampleSettings(bits=8,locked=True,gain=.7)
        original=[asdict(o) for o in opts]
        fitted,report=fit_cartridge(mod,timeline,settings,opts)
        from modmagic.fit import acceptable
        self.assertTrue(all(acceptable(x) for x in report['instruments']))
        self.assertEqual(report['fits'],report['used_bytes']<=32768)
        self.assertEqual(opts[1],fitted[1]);self.assertEqual(original,[asdict(o) for o in opts])
        opts[0].locked=True
        protected,report=fit_cartridge(mod,timeline,settings,opts)
        self.assertFalse(report['fits'])
        self.assertEqual(protected[0],opts[0])
