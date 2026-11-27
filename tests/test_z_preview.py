"""The desktop preview must audition the actual Z trial's selected codewords."""
from dataclasses import replace
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from build_demo import ROOT
from modmagic import sample_codec
from modmagic.convert import convert, render_result
from modmagic.gui import App
from modmagic.module import Timeline, Voice, read_mod
from modmagic.tuner import SampleTuner
from modmagic.z_export import CartridgeBuilder


class PackedPreviewTests(unittest.TestCase):
    def setUp(self):
        self.app=app=App()
        app.withdraw()
        app.select_rate(1)
        app.reference_mode.set('native8')
        mod=read_mod(ROOT/'examples/Mod-Magic-Demo.mod')
        timeline=Timeline([(0.,(Voice(1,8000,48,1),Voice(),Voice(),Voice()))],[],.18,[],[])
        app.loaded((mod,timeline))
        app.samples.selection_set('0')
        app.fit.set(True)
        options=list(app.options)
        options[0]=replace(options[0],codec='vq16',bits=8,force_codec=True)
        initial=convert(mod,timeline,app.settings(),options)
        prepared=initial.prepared.copy()
        p=prepared[1]
        # A deliberately distinct, valid VQ shape and code for every block.
        raw=bytes(240)+bytes([112])*16+bytes([255])*((len(p.pcm)+15)//16)
        prepared[1]=replace(p,packed=raw,pcm=sample_codec.decode(raw,len(p.pcm)))
        self.result=CartridgeBuilder(mod,timeline,app.settings())(prepared,initial.sample_settings)
        self.result.report['z_optimization']={'distance':.125}
        app.built((self.result,render_result(self.result),Path('preview-test.bin')))

    def tearDown(self):
        self.app.close()

    def wait_for_tuner(self,tuner):
        end=time.monotonic()+15
        while tuner.validated_revision!=tuner.revision:
            self.assertLess(time.monotonic(),end,tuner.status.get())
            self.app.update()
            time.sleep(.01)

    def test_waveform_audition_and_size_use_selected_packet(self):
        app=self.app
        with (patch.object(app,'draw_sample_comparison') as draw,
              patch('modmagic.playback_analysis.prepare_for_song',side_effect=AssertionError('retrained packet')),
              patch('modmagic.gui.estimate_size',side_effect=AssertionError('repacked estimated size')),
              patch.object(app,'play') as play):
            app.refresh_sample()
            self.assertIs(draw.call_args.args[1],self.result.prepared[1].pcm)
            app.audition_sample(atari=True)
            self.assertGreater(np.max(play.call_args.args[0]),0)
            app.preview_size()
            self.assertEqual(app.progress['value'],self.result.report['used_bytes'])
            self.assertIn('Measured cartridge size',app.size_activity.message)
        app.svars['gain'].set(.5)
        with patch.object(app,'draw_sample_comparison') as draw:
            app.refresh_sample()
            self.assertIsNot(draw.call_args.args[1],self.result.prepared[1].pcm)

    def test_tuner_reuses_selected_packet_until_edited_and_preserves_noop_apply(self):
        app=self.app
        tuner=SampleTuner(app)
        app.sample_tuner=tuner
        tuner.withdraw()
        with patch('modmagic.tuner.plan_rom',side_effect=AssertionError('replanned packed trial')):
            self.wait_for_tuner(tuner)
            self.assertIs(tuner.quick[1],self.result.prepared[1])
            self.assertIn(f"{self.result.report['used_bytes']:,}",tuner.budget.get())
            with patch.object(app,'play') as play:
                tuner.mix_preview()
                self.wait_for_tuner(tuner)
                self.assertEqual(play.call_count,1)
        tuner.gain.set(.75)
        tuner.edit()
        self.wait_for_tuner(tuner)
        self.assertIsNot(tuner.quick[1],self.result.prepared[1])
        tuner.reset_selected()
        self.wait_for_tuner(tuner)
        self.assertIs(tuner.quick[1],self.result.prepared[1])
        tuner.apply()
        self.assertIs(app.result,self.result)
        self.assertTrue(app.fit.get())
