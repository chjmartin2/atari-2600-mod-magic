import hashlib
import json
import tkinter.ttk as ttk
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from modmagic import module
from modmagic.convert import SampleSettings, Settings, convert, convert_optimized, render_result, schedule_voice_events
from modmagic.dac import volume_dac
from modmagic.event_detail import apply_profile
from modmagic.gui import App
from modmagic.perceptual import distance_pcm8
from modmagic.presets import scope96
from modmagic.song_snr import SongReference
from modmagic.z_export import CartridgeBuilder


def demo():
    path = Path(module.__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod'
    song = module.read_mod(path)
    return song, module.sequence(song)


class StandardZExportTests(unittest.TestCase):
    def test_independent_restart_reports_local_winners_and_defers_song_selection(self):
        from modmagic.z_export import convert_standard_z
        song, timeline = demo()
        settings = replace(scope96(), end=.4)
        options = [SampleSettings(bits=8, locked=(i != 0)) for i in range(31)]
        search = Mock()
        convert_standard_z(song, timeline, settings, options, _search=search)
        measured = set()
        promoted = set()
        for name, args, _ in search.method_calls:
            if name == 'record':
                result, _, ids, *_ = args
                measured.add((result.report['rom_sha256'], tuple(ids)))
            elif name == 'promote':
                result, ids = args
                key = result.report['rom_sha256'], tuple(ids)
                self.assertIn(key, measured)
                promoted.add(tuple(ids))
        self.assertEqual(promoted, {(1,)})
        self.assertTrue(any(not ids for _, ids in measured))

    def test_resumed_event_profile_uses_original_mix_and_preserves_retriggers(self):
        song, _ = demo()
        ticks = []
        for index in range(48):
            # Start a second sample partway through an existing note. Both
            # pitches and volume move within a row, including an explicit cut.
            voice = module.Voice(1, 4000 + 100 * (index % 7),
                                 0 if index == 19 else 64 - 6 * (index % 6),
                                 1 + int(index >= 25), 8 if index >= 25 else 0)
            ticks.append((index / 50, (voice,) + (module.Voice(),) * 3))
        rows = [(time, 0, 0, i // 6) for i, (time, _) in enumerate(ticks) if i % 6 == 0]
        original = module.Timeline(ticks, rows, .96, [], [])
        settings = replace(scope96(), auto_fit=False, output_dither=True)
        options = [SampleSettings(bits=8, locked=(i != 0)) for i in range(31)]
        base = convert(song, original, settings, options)
        builder = CartridgeBuilder(song, original, settings)
        builder.set_event_profile('row-exact')
        seed = builder(base.prepared, options)
        self.assertNotEqual(seed.events, base.events)
        updates = []
        result = convert_optimized(song, original, settings, options, initial=seed, on_candidate=updates.append)
        archive = result.report['pareto_search']
        measurements = {}
        current = {}
        history = []
        sequence = 0
        for event in updates:
            if 'values' in event:
                sequence = event['sequence']
                measurements[event['scope'], event['id']] = sequence
            if 'incumbent' in event:
                scope, key = event['scope'], event['incumbent']
                self.assertIn((scope, key), measurements)
                self.assertEqual(event['after'], sequence)
                self.assertNotEqual(current.get(scope), key)
                current[scope] = key
                history.append(event)
        self.assertEqual(history[0], dict(after=1, scope='song', incumbent=seed.report['rom_sha256']))
        self.assertEqual(archive['incumbent_history'], history)
        self.assertEqual(archive['incumbents'], current)
        self.assertEqual(current['song'], archive['selected'])
        self.assertIn('sample:1', current)
        self.assertEqual(result.report['encoder_objective'], 'zimtohrli-presence')
        self.assertGreaterEqual(result.report['song_presence_distance'], 0)
        self.assertEqual(result.report['event_approximation']['profile'], 'row-exact')
        expected, frames = schedule_voice_events(apply_profile(original, 'row-exact'), result.prepared, settings)
        self.assertEqual(result.frames, frames)
        if result.report.get('joint_event_schedule'):
            from modmagic.packed_events import read_rewrite
            decoded, _, duration = read_rewrite(result.rom, result.report)
            self.assertEqual((decoded, duration), (result.events, frames))
            # Held gain corrections can add frames or change volume. The two
            # original note onsets, their pitches and offsets, and the explicit
            # cut must still execute on the same channel and frame.
            def onsets(events):
                return [(f, ch, sid, step, phase) for f,row in events for ch,(sid,_,trig,step,phase) in row.items()
                        if trig]
            self.assertEqual(onsets(decoded), onsets(expected))
            for frame, changes in expected:
                for channel, (sid, gain, *_) in changes.items():
                    if sid and gain == 0:
                        self.assertEqual(dict(decoded)[frame][channel][1], 0)
        else:
            self.assertEqual(result.events, expected)
        reference = SongReference(song, original, settings)
        original_pcm = np.asarray(reference.full_mix_values, dtype=np.int8)
        audit = result.report['z_optimization']
        self.assertEqual(audit['scoring']['reference_pcm8_sha256'], hashlib.sha256(original_pcm).hexdigest())
        self.assertGreater(audit['local_evaluations'], 0)
        actual_pcm = volume_dac(True).pcm8(render_result(result), validate=True)
        measured = distance_pcm8(original_pcm, actual_pcm, reference.rate, time_warp=True)
        self.assertEqual(measured, result.report['song_zimtohrli_dtw_distance'])

        # A fresh search tries multiple schedules on a shared builder. Force
        # its final profile to differ from either seed to exercise restoration
        # of the actual whole-song winner before the instrument search.
        from modmagic.z_encoder import optimize_z

        def candidates(mod, timeline, settings, options, build, progress):
            for profile in ('row-exact', 'note-onsets'):
                build.set_event_profile(profile)
                yield build(base.prepared, options), profile
            build.set_event_profile('tick-25c')

        def checked_optimization(mod, timeline, settings, initial, *, build, **kwargs):
            rebuilt = build(initial.prepared, initial.sample_settings)
            self.assertEqual(initial.rom, rebuilt.rom)
            self.assertEqual(initial.events, rebuilt.events)
            return optimize_z(mod, timeline, settings, initial, build=build, **kwargs)

        with patch('modmagic.z_export._starting_builds', candidates), \
                patch('modmagic.z_encoder.optimize_z', checked_optimization):
            fresh = convert_optimized(song, original, settings, options, objective='zimtohrli')
        self.assertEqual(fresh.report['z_optimization']['scoring']['reference_pcm8_sha256'],
                         hashlib.sha256(original_pcm).hexdigest())
        played = volume_dac(True).pcm8(render_result(fresh), validate=True)
        self.assertEqual(fresh.report['song_zimtohrli_dtw_distance'],
                         distance_pcm8(original_pcm, played, reference.rate, time_warp=True))

    def test_gui_trial_preserves_previous_rom_and_scores_the_actual_export(self):
        song, timeline = demo()
        app = App()
        self.addCleanup(app.close)
        app.withdraw()
        app.loaded((song, timeline))
        app.select_rate(1)
        app.reference_mode.set('native8')
        app.end.set(.4)

        def synchronous(description, build, done, **kwargs):
            done(build(lambda *args: None))

        with tempfile.TemporaryDirectory() as tmp, patch('modmagic.gui.ROOT', Path(tmp)), \
                patch.object(app, 'work', synchronous):
            def buttons(parent):
                for child in parent.winfo_children():
                    if isinstance(child,ttk.Button):
                        yield child
                    yield from buttons(child)

            next(button for button in buttons(app) if button.cget('text')=='Quick build').invoke()
            previous_path = app.output_path
            previous_bytes = previous_path.read_bytes()
            with patch.object(app, 'choose_export_destination',
                              side_effect=lambda path: Path(tmp)/path.name):
                next(button for button in buttons(app) if button.cget('text')=='Export .BIN').invoke()
            default_path = app.output_path
            default_bytes = default_path.read_bytes()
            self.assertTrue(default_path.name.endswith('-Harmony-Dual.bin'))
            self.assertEqual(app.result.report['encoder_objective'],'zimtohrli-presence')
            search=app.result.report['pareto_search']
            self.assertEqual(search['selected'],hashlib.sha256(default_bytes).hexdigest())
            self.assertEqual(app.pareto_view.scopes['song'].chosen,search['selected'])
            self.assertTrue(all(len(p['values'])==5 and p['bytes']<=32768 for p in search['points']))
            song_ids={p['id'] for p in search['points'] if p['scope']=='song'}
            self.assertTrue(all(b['parent'] in song_ids and b['child'] in song_ids for b in search['branches']))
            harmonic=app.result.report['harmonic_cues']['cues']
            self.assertTrue(harmonic)
            self.assertTrue(all(0<=c['distance']<=1 and c['end_sample']>c['start_sample'] for c in harmonic))
            self.assertIn('Instrument presence loss',app.status.get())
            next(button for button in buttons(app) if button.cget('text')=='Compare Z-only build').invoke()
            self.assertTrue(app.output_path.name.endswith('-Harmony-Dual-Z-Trial.bin'))
            self.assertNotIn('harmonic_cues',app.result.report)
            self.assertNotIn('pareto_search',app.result.report)
            self.assertEqual(default_path.read_bytes(),default_bytes)
            self.assertIn('Full-band SNR',app.status.get())
            self.assertIn('Zimtohrli DTW',app.status.get())
            app.stella.set(__file__)
            with patch('modmagic.gui.subprocess.Popen') as launch:
                app.preview_stella()
                arguments=launch.call_args.args[0]
                self.assertEqual(arguments[arguments.index('-dev.thumb.cyclefactor')+1],'1.00')
                self.assertEqual(arguments[-1],str(app.output_path))
            self.assertEqual(previous_path.read_bytes(), previous_bytes)
            report = json.loads(app.output_path.with_suffix('.json').read_text())
            self.assertEqual(report['encoder_objective'],'zimtohrli-only')
            self.assertEqual(report['z_optimization']['seed'], 'previously built cartridge')
            self.assertEqual(hashlib.sha256(app.output_path.read_bytes()).hexdigest(),
                             hashlib.sha256(app.result.rom).hexdigest())
            reference = SongReference(song,timeline,app.settings())
            pcm = (render_result(app.result) // 1750 * 8).astype(np.int8)
            measured = distance_pcm8(reference.full_mix_values, pcm, reference.rate, time_warp=True)
            self.assertEqual(measured, report['song_zimtohrli_dtw_distance'])
            self.assertLessEqual(measured, report['z_optimization']['starting_distance'])

    def test_reject_seed_with_different_playback_settings(self):
        song, timeline = demo()
        settings = scope96(Settings(end=.25))
        options = [SampleSettings(bits=8) for _ in song.samples]
        seed = convert(song,timeline,settings,options)
        with self.assertRaisesRegex(ValueError, 'must match'):
            convert_optimized(song,timeline,replace(settings, gain=1.25),options,
                              objective='zimtohrli',initial=seed)
