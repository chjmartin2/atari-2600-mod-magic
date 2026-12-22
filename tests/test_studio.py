from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.gui import App, DISPLAY_MODES
from modmagic.convert import SampleSettings, convert, save_result
from modmagic.flex_search import DEPTHS
from modmagic.module import Sample, Timeline, Voice, read_mod, sequence
from modmagic.presets import scope96
from modmagic.studio import RATE_LABELS, TARGETS, channel_levels


class SampleScoreTest(unittest.TestCase):
    def test_short_note_between_decimation_points_keeps_its_packet(self):
        from modmagic.encore_arm.score_bank import prepare
        sample=SimpleNamespace(pcm=np.arange(128,dtype=np.int8))
        weights=np.zeros(128)
        weights[5]=64
        _,_,_,maps,chunks=prepare(SimpleNamespace(samples=[sample]),[],[weights],[4])
        self.assertEqual(len(chunks),1)
        self.assertEqual(maps[1][0],0)

    def test_instrument_change_always_sends_a_new_address(self):
        from modmagic.encore_arm.score_bank import assemble
        events=[(0,0,1,32,0,65536),(8,0,2,32,0,65536)]
        stream,_,addresses,count=assemble(events,[1,1,1],[None,np.array([0]),np.array([128])])
        self.assertEqual(count,2)
        self.assertEqual(addresses,[0,512])
        self.assertTrue(stream[4] & 8)

    def test_unmapped_instrument_fails_instead_of_silently_muting(self):
        from modmagic.encore_arm.score_bank import assemble
        with self.assertRaisesRegex(ValueError,'Instrument 1'):
            assemble([(0,0,1,12,0,65536)],[1,1],[None,np.array([-1])])


class ChannelEnvelopeTest(unittest.TestCase):
    def test_five_scopes_have_four_separate_channel_panes_and_a_full_width_mix(self):
        from modmagic.review_playfield import preview
        from modmagic.visual_recipe import Recipe
        from modmagic.visual_render import Analysis, RGB

        recipe = Recipe(mode='Five Scopes + Spectrum · Encore 15K')
        for channel in range(4):
            audio = np.zeros((4, 512))
            audio[channel] = 1
            image, _ = preview(recipe, Analysis(audio, .02))
            lit = np.any(image[::4, ::4] != RGB[0], axis=2)
            self.assertFalse(lit[:24, 19:21].any())
            for pane in range(4):
                x = 0 if pane % 2 == 0 else 21
                center = 5 if pane < 2 else 17
                self.assertTrue(lit[center, x:x+19].all())
                self.assertEqual(lit[center+3, x:x+19].all(), pane == channel)
            self.assertTrue(lit[29:33].all())

    def test_one_shot_retrigger_and_loop_energy(self):
        pcm = np.array([2, 2, 2, 2], dtype=np.int8)
        song = SimpleNamespace(samples=[Sample('once', pcm, 64, 0, 4, 4), Sample('loop', pcm, 64, 0, 0, 4)])
        ticks = [(float(t), (Voice(1, 4, 64, int(t >= 2)), Voice(2, 4, 32), Voice(), Voice()))
                 for t in range(4)]
        _, levels = channel_levels(song, Timeline(ticks, [], 4, [], []))
        np.testing.assert_array_equal(levels[:,0], [2, 0, 2, 0])
        np.testing.assert_array_equal(levels[:,1], [1, 1, 1, 1])
        self.assertFalse(levels[:,2:].any())


class StudioTargetTest(unittest.TestCase):
    def test_wrapping_status_keeps_following_control_in_place(self):
        import tkinter as tk
        from tkinter import ttk
        from modmagic.status_layout import reserve_lines

        window = tk.Toplevel(self.app)
        window.geometry('350x250+20+20')
        self.addCleanup(window.destroy)
        for widget_type in (tk.Label, ttk.Label):
            with self.subTest(widget_type=widget_type):
                label = reserve_lines(widget_type(window, text='Ready', wraplength=95))
                label.pack()
                following = ttk.Button(window, text='Convert')
                following.pack()
                window.update()
                initial = following.winfo_y()
                label.configure(text='Playback complete')
                window.update()
                self.assertEqual(following.winfo_y(), initial)
                label.configure(text='First line\nSecond line\nThird line')
                window.update_idletasks()
                self.assertGreater(following.winfo_y(), initial)
                label.destroy()
                following.destroy()

    def test_lower_rate_scenes_apply_and_reopen_on_their_own_targets(self):
        from modmagic.low_scenes import GROUPS, SCENES, label
        from modmagic.visual_recipe import Recipe, output_issue

        app = self.app
        for (target, rate), names in GROUPS.items():
            with self.subTest(target=target, rate=rate):
                app.cartridge_target.set(target)
                app.select_rate(0 if rate=='0.5x' else 1)
                app.open_visualization_studio()
                editor = app.visualization_window
                names=tuple(n for n in names if n!='Quartz Cathedral')
                all_labels={label(n) for n in SCENES}
                self.assertEqual(set(editor.mode_box.cget('values')) & all_labels,{label(n) for n in names})
                for name in names:
                    editor.mode.set(label(name))
                    editor.choose_mode(None)
                    recipe = editor.committed_recipe()
                    self.assertEqual(recipe, Recipe.read(recipe.data()))
                    self.assertIsNone(output_issue(recipe, target, rate))
                    self.assertTrue(output_issue(recipe, target, '2x'))
                editor.theme.set('Fire')
                editor.apply()
                self.assertEqual(app.settings().visualization['mode'], names[-1])
                self.assertIn(label(names[-1]), app.output_description.get())
                app.open_visualization_studio()
                editor = app.visualization_window
                self.assertEqual(editor.committed_recipe().layers[0].theme, 'Fire')
                self.assertEqual(editor.committed_recipe().mode, names[-1])
                editor.close()

    def test_lossy_grain_score_choice_only_affects_encore(self):
        a=self.app
        a.cartridge_target.set('encore-arm')
        a.compare_grain_scores.set(True)
        self.assertTrue(a.encode_workflow().compare_grain_scores)
        self.assertTrue(a.studio.grain_check.winfo_manager())
        a.cartridge_target.set('harmony')
        self.assertFalse(a.encode_workflow().compare_grain_scores)
        self.assertFalse(a.studio.grain_check.winfo_manager())

    def setUp(self):
        self.app = App()
        self.app.withdraw()
        self.addCleanup(self.app.close)
        self.song = read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        self.timeline = sequence(self.song)

    def test_encore_studio_palette_is_applied_at_every_rate(self):
        a = self.app
        a.cartridge_target.set('encore-arm')
        for index in range(3):
            a.select_rate(index)
            a.open_visualization_studio()
            editor = a.visualization_window
            from modmagic.low_scenes import GROUPS,label
            names=GROUPS.get(('encore-arm',a.selected_rate()),())
            self.assertEqual(tuple(editor.mode_box.cget('values')), ('Classic playfield scope',*(label(n) for n in names if n!='Quartz Cathedral')))
            self.assertFalse(editor.effects.winfo_manager())
            self.assertFalse(editor.title_entry.winfo_manager())
            editor.theme.set('Fire')
            editor.apply()
            self.assertEqual(a.settings().visualization['classic_palette'], 'Fire')
            self.assertIn('Fire', a.output_description.get())

    def test_scanline_gallery_selects_a_scene_and_applies_the_marquee(self):
        import tkinter as tk
        from tkinter import ttk
        a=self.app
        a.cartridge_target.set('encore-arm')
        a.select_rate(2)
        a.open_visualization_studio()
        editor=a.visualization_window
        editor.browse_scenes()
        window=next(w for w in editor.winfo_children() if isinstance(w,tk.Toplevel))
        buttons=window.winfo_children()[0].winfo_children()
        self.assertEqual(len(buttons),12)
        self.assertNotIn('Checker Grid',[b.cget('text') for b in buttons])
        next(b for b in buttons if isinstance(b,ttk.Button) and b.cget('text')=='Pulse Type').invoke()
        editor.marquee.set('AFTER HOURS')
        self.assertTrue(editor.marquee_entry.winfo_manager())
        self.assertFalse(editor.capture_box.winfo_manager())
        editor.apply()
        self.assertIn('Pulse Type',a.output_description.get())
        a.open_visualization_studio()
        self.assertEqual(a.visualization_window.committed_recipe().design.marquee,'AFTER HOURS')

    def test_five_scope_fill_control_survives_apply_and_reopen(self):
        a=self.app
        a.cartridge_target.set('encore-arm')
        a.select_rate(2)
        a.open_visualization_studio()
        editor=a.visualization_window
        editor.scene.set('Five Scopes')
        editor.choose_scene(None)
        self.assertTrue(editor.grid_fill_box.winfo_manager())
        self.assertTrue(editor.committed_recipe().design.grid_filled)
        editor.grid_fill_box.invoke()
        editor.apply()
        a.open_visualization_studio()
        editor=a.visualization_window
        self.assertFalse(editor.committed_recipe().design.grid_filled)
        editor.scene.set('Pulse Type')
        editor.choose_scene(None)
        self.assertFalse(editor.grid_fill_box.winfo_manager())

    def test_encore_split_bands_survive_apply_and_reopen(self):
        from modmagic.visual_recipe import Recipe
        a=self.app
        a.cartridge_target.set('encore-arm')
        a.select_rate(2)
        a.open_visualization_studio()
        editor=a.visualization_window
        editor.band_layout.set('Top and bottom')
        editor.show_controls()
        editor.top_effect.set('Filled scope')
        editor.top_height.set('11')
        editor.bottom_effect.set('Four-band spectrum')
        editor.capture_window.set('7')
        editor.rotate_ink.set(True)
        editor.background_ink.set('Black')
        recipe=editor.committed_recipe()
        editor.apply()
        self.assertEqual(Recipe.read(a.settings().visualization),recipe)
        a.open_visualization_studio()
        self.assertEqual(a.visualization_window.committed_recipe(),recipe)

    def test_mixer_clock_shows_physical_hz_and_preserves_saved_modes(self):
        a=self.app
        box=a.studio.rate_box
        self.assertEqual(tuple(box.cget('values')),RATE_LABELS)
        self.assertEqual(box.get(),RATE_LABELS[2])
        box.current(0)
        box.event_generate('<<ComboboxSelected>>')
        a.update()
        self.assertEqual(a.settings().mixer_rate,7867)
        self.assertIn('7,849.88 Hz',a.output_description.get())
        a.cartridge_target.set('encore-arm')
        a.update()
        self.assertTrue(box.instate(['readonly']))
        self.assertEqual(box.get(),RATE_LABELS[2])
        box.current(1)
        box.event_generate('<<ComboboxSelected>>')
        a.update()
        self.assertEqual(a.selected_rate(),'1x')
        a.cartridge_target.set('harmony')
        a.update()
        self.assertEqual(box.get(),RATE_LABELS[0])
        a.mixer_rate.set(15734)
        self.assertEqual(box.get(),RATE_LABELS[1])

    def test_default_double_rate_routes_each_physical_cartridge_without_a_format_prompt(self):
        a=self.app
        a.loaded((self.song,self.timeline))
        for target,method,suffix in (('harmony','build_harmony_2x','.BIN'),('encore-arm','build_encore_player','.CU')):
            with self.subTest(target=target):
                a.cartridge_target.set(target)
                box=a.studio.rate_box
                self.assertTrue(box.instate(['readonly']))
                self.assertEqual(box.get(),RATE_LABELS[2])
                self.assertEqual(a.selected_rate(),'2x')
                self.assertEqual(a.playback_spf(),524)
                self.assertIn('31,399.52 Hz',a.output_description.get())
                self.assertEqual(a.studio.convert.cget('text'), 'Convert')
                self.assertEqual(a.studio.export.cget('text'), 'Export '+suffix)
                self.assertEqual(a.settings().reference_mode, 'openmpt48')
                with patch.object(a, method) as build, patch('modmagic.gui.filedialog.asksaveasfilename') as dialog:
                    a.studio.convert.invoke()
                    build.assert_called_once_with(publish=False,choose_destination=False)
                    build.reset_mock()
                    a.studio.export.invoke()
                    build.assert_called_once_with(publish=True,choose_destination=True)
                    dialog.assert_not_called()

    def test_selector_lists_only_physical_carts_and_restores_original_display(self):
        a = self.app
        a.loaded((self.song,self.timeline))
        self.assertEqual(tuple(TARGETS.values()), ('harmony', 'encore-arm'))
        self.assertEqual(tuple(a.studio.target_box.cget('values')), tuple(TARGETS))
        original = a.settings()
        self.assertEqual(DEPTHS[original.trace_depth].name, 'Balanced')
        for index, expected_bytes in [(1, 512*1024), (0, 32*1024)]:
            a.studio.target_box.current(index)
            a.studio.target_box.event_generate('<<ComboboxSelected>>')
            a.update()
            self.assertEqual(a.target_bytes(), expected_bytes)
            self.assertIn(f'{expected_bytes//1024} KiB', a.studio.mapper_hint.cget('text'))
            self.assertEqual(tuple(a.studio.rate_box.cget('values')), RATE_LABELS)
            self.assertTrue(a.studio.rate_box.instate(['readonly']))
        self.assertEqual(a.settings(), original)
        self.assertEqual(tuple(a.display_mode_box.cget('values')), tuple(DISPLAY_MODES))

    def test_sample_score_routes_new_full_song_and_preserves_manual_changes(self):
        a=self.app
        a.loaded((self.song,self.timeline))
        a.cartridge_target.set('encore-arm')
        a.select_rate(2)
        a.studio.update()
        self.assertEqual(a.sample_score_reason(),'')
        self.assertTrue(a.sample_score.get())
        self.assertTrue(a.studio.effort_box.instate(['readonly','!disabled']))
        a.trace_depth.set('Deep')
        with patch.object(a,'work') as work, patch('modmagic.encore_arm.sample_score.compile_score') as compile_score:
            a.convert_selected()
            work.call_args.args[1](None)
            self.assertEqual(compile_score.call_args.kwargs['recipe'],a.active_visual_recipe())
            self.assertTrue(compile_score.call_args.kwargs['content_named_bank'])
            self.assertEqual(compile_score.call_args.kwargs['depth'],2)
        a.options[0].mute=True
        self.assertIn('instrument',a.sample_score_reason())
        a.options[0].mute=False
        a.start.set(1)
        self.assertIn('excerpt',a.sample_score_reason())

    def test_live_physical_export_map_finishes_on_the_current_winner(self):
        from modmagic.openmpt_trace import OpenMPTTrace
        a=self.app
        a.loaded((self.song,self.timeline))
        a.sample_score.set(False)
        def run_now(label,build,done,**kwargs):
            done(build(lambda *_:None))
        for target,tool,extension in [('harmony','modmagic.harmony2x_export.stage_player','.BIN'),
                                      ('encore-arm','modmagic.encore_arm.export.stage_player','.CU')]:
            a.cartridge_target.set(target)
            a.studio.rate_box.current(2)
            a.studio.rate_box.event_generate('<<ComboboxSelected>>')
            a.update()
            def worker(source,dest,*args,on_candidate,**kwargs):
                trace=OpenMPTTrace(on_candidate)
                trace.add('winner','Playable bank',16400,dict(rms=.02,mae=.01),
                          [dict(tone=.7,attack=.3)],.01,[],scope='song')
                a.drain_search_map(finish=True)
                self.assertTrue(a.pareto_running)
                self.assertEqual(a.pareto_view.scopes['song'].incumbent,'winner')
                path = dest
                staged = SimpleNamespace(staged=path,target=path,publish=lambda *_:path,close=lambda:None,
                                         destination_names=lambda target:{path.name:target.name})
                size = (dict(bank='AUDIO.BIN',bank_used_bytes=250000,bank_bytes=512*1024)
                        if target=='encore-arm' else dict(used_bytes=16000,rom_bytes=32*1024))
                return staged,dict(size,pareto_search=trace.summary('winner'))
            with (self.subTest(target=target),patch(tool,side_effect=worker),patch.object(a,'work',side_effect=run_now),
                  patch.object(a,'choose_export_destination',side_effect=lambda suggested:suggested)):
                a.export_selected()
                self.assertFalse(a.pareto_running)
                self.assertEqual(a.pareto_view.scopes['song'].chosen,'winner')
                self.assertIn('bytes free', a.studio.capacity_note.cget('text'))

    def test_audition_controls_follow_the_prepared_audio_and_cartridge(self):
        a = self.app
        ui = a.studio
        for button in (ui.convert, ui.export, ui.atari_audio):
            self.assertTrue(button.instate(['disabled']))
        with patch('modmagic.gui.messagebox.showinfo') as notice:
            ui.emulator.invoke()
            self.assertIn('click Convert', notice.call_args.args[1])
        a.loaded((self.song, self.timeline))
        self.assertTrue(ui.convert.instate(['!disabled']))
        self.assertTrue(ui.export.instate(['!disabled']))
        self.assertTrue(ui.atari_audio.instate(['disabled']))
        self.assertTrue(ui.emulator.instate(['!disabled']))
        a.output_pcm = np.zeros(8, dtype=np.int16)
        a.output_path = Path('audition.bin')
        ui.update()
        self.assertTrue(ui.atari_audio.instate(['!disabled']))
        self.assertTrue(ui.emulator.instate(['!disabled']))
        a.cartridge_target.set('encore-arm')
        self.assertTrue(ui.atari_audio.instate(['disabled']))
        self.assertTrue(ui.emulator.instate(['!disabled']))
        a.player_preview_path = Path('audition.CU')
        a.player_report = {'preview_audio': 'audition.CU.wav'}
        ui.update()
        self.assertTrue(ui.atari_audio.instate(['!disabled']))
        self.assertTrue(ui.emulator.instate(['!disabled']))
        a.busy = True
        ui.update()
        for button in (ui.convert, ui.export, ui.atari_audio, ui.emulator):
            self.assertTrue(button.instate(['disabled']))
        a.busy = False

    def test_old_harmony_project_reopens_verified_playable_cartridge(self):
        a=self.app
        cfg=replace(scope96(),end=.3,auto_fit=False)
        controls=[SampleSettings(bits=8) for _ in self.song.samples]
        result=convert(self.song,self.timeline,cfg,controls)
        with TemporaryDirectory() as d:
            cart=Path(d)/'original.bin'
            save_result(result,cart)
            fields=asdict(cfg)
            del fields['cartridge_target'],fields['size_kib']
            project=dict(settings=fields,samples=[asdict(o) for o in controls],starting_cartridge=str(cart))
            def now(label,task,done,**kwargs):done(task(lambda *_:None))
            def local(task,args,progress):return task(*args,progress=progress)
            with patch.object(a,'work',side_effect=now),patch('modmagic.gui.run_isolated',side_effect=local):
                a.open_mod(self.song.path,project=project)
            self.assertEqual(a.output_path,cart)
            self.assertEqual(a.result.rom,result.rom)
            self.assertEqual(len(a.output_pcm),result.frames*262)
            self.assertIn('Reopened',a.status.get())
            a.options[0].gain=.5
            self.assertEqual(a.result.sample_settings[0].gain,1.)


if __name__=='__main__':
    unittest.main()
