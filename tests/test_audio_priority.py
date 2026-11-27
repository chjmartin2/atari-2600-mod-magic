"""Audio fidelity and real instruction schedules for reduced display modes."""
from dataclasses import replace
import unittest
import numpy as np
import test_fast_audio
from modmagic.convert import Settings,SampleSettings,convert,render_result
from build_demo import title_bitmap
from modmagic.kernel_audio import callback_limits,verify_timing,uniform_limit
from modmagic.mixer_fast import RAM,BUFFER_STRIDE,STATE,diagnostic_grid
from modmagic.module import Timeline,Voice
from modmagic.audio import FPS
from validation.verify_fast import TrackedArm


class AudioPriorityTests(unittest.TestCase):
    def setUp(self):
        self.fixture=test_fast_audio.FastAudioTests();self.fixture.setUp()
        self.mod=self.fixture.make_module()
    def tearDown(self):self.fixture.tearDown()

    def test_deadlines_include_frame_transitions_and_variable_stalls(self):
        for simple,limit in ((False,49),(True,36)):
            self.assertEqual(uniform_limit(simple),limit)
            verify_timing(limit,simple)
            verify_timing(lambda site,n:(n*17)%(limit+1),simple)
            with self.assertRaises(AssertionError):verify_timing(limit+1,simple)

    def test_stacked_display_timing_and_scope_updates(self):
        limits = callback_limits(True, stacked=True)
        verify_timing(lambda _, call: limits[(call - 1) % 262] if call else 36, simple=True)
        verify_timing(lambda _, call: (call * 17) % (limits[(call - 1) % 262] + 1), simple=True)

        voices = tuple(Voice(i+1,4100+i*300,64,1) for i in range(4))
        timeline = Timeline([(0,voices)], [], 5/FPS, [], [])
        result = convert(self.mod, timeline,
                         Settings(display_mode='stacked', output_dither=True, spectrum=True),
                         [SampleSettings(bits=8) for _ in range(31)])
        self.assertFalse(result.report['spectrum'])
        self.assertAlmostEqual(result.report['visual_fps'], FPS/4)
        self.fixture.run_audio(result,15734,wrap_frames=0)
        arm = TrackedArm(result.rom, result.report['arm_bytes'])
        arm.ram[:] = b'\xa5' * len(arm.ram)
        arm.run()
        base = RAM - 0x40000000
        for call in range(5 * 262):
            count = arm.read(STATE,4)
            before = bytes(arm.ram[base:base + 2 * BUFFER_STRIDE])
            arm.run()
            if not 4 <= count < 39:
                self.assertEqual(before, arm.ram[base:base + 2 * BUFFER_STRIDE], call)
        title = title_bitmap(compact=True)
        for buffer in (0,BUFFER_STRIDE):
            for plane in range(3):
                start = base + buffer + plane * 192
                self.assertEqual(arm.ram[start:start + 32], title[plane * 32:(plane + 1) * 32])
        front = BUFFER_STRIDE - arm.read(STATE + 8,4)
        for low,high in ((34,54),(63,83),(92,124),(133,153),(162,182)):
            self.assertTrue(any(arm.read(RAM + front + plane * 192 + row,1)
                                for plane in range(3) for row in range(low,high+1)))

    def test_displays_and_scope_switches_preserve_exact_audio(self):
        timeline=replace(self.fixture.timeline(),filter_events=[(0,True),(.08,False)])
        options=[SampleSettings(bits=8) for _ in range(31)]
        options[0]=SampleSettings(codec='vq16',bits=8)
        options[1]=SampleSettings(codec='native',bits=8,quality_db=6)
        for rate,mode,channels,master,spectrum in (
                (15734,'none',True,True,True),
                (15734,'simple',True,True,True),
                (15734,'simple',False,True,False),
                (15734,'full',False,True,True),
                (15734,'full',False,False,True),
                (15734,'full',False,False,False),
                (7867,'full',False,True,False),
                (7867,'full',False,False,False)):
            with self.subTest(rate=rate,mode=mode,channels=channels,master=master,spectrum=spectrum):
                result=convert(self.mod,timeline,Settings(mixer_rate=rate,display_mode=mode,
                    channel_scopes=channels,master_scope=master,spectrum=spectrum,event_codec='channel-lz'),options)
                self.fixture.run_audio(result,rate)
                self.assertLessEqual(result.report['arm_bytes'],2048)
                self.assertEqual(result.report['spectrum'],spectrum and mode=='full' and rate==15734)

    def test_disabled_channel_pixels_are_absent_after_buffer_swap(self):
        voices=tuple(Voice(i+1,4100+i*300,64,1) for i in range(4))
        timeline=Timeline([(0,voices)],[],4/FPS,[],[])
        for mode in ('full','simple'):
            result=convert(self.mod,timeline,Settings(display_mode=mode,channel_scopes=False,spectrum=False),
                           [SampleSettings(bits=8) for _ in range(31)])
            arm=TrackedArm(result.rom,result.report['arm_bytes']);arm.ram[:]=b'\xa5'*8192;arm.run()
            if mode!='full': self.assertEqual(arm.read(result.report['audio_address'],1),8)
            for _ in range(524):arm.run()
            front=BUFFER_STRIDE-arm.read(STATE+8,4)
            pixels=np.array([[arm.read(RAM+front+plane*192+row,1) for row in range(192)] for plane in range(6)])
            rows=np.flatnonzero(np.any(pixels,axis=0))
            if mode=='full':
                self.assertTrue(np.any((rows>=73)&(rows<=119)))
                self.assertFalse(np.any((rows>=32)&(rows<73)))
                self.assertFalse(np.any((rows>=120)))
            else:
                self.assertTrue(len(rows)>0)
                self.assertTrue(np.all((rows>=66)&(rows<=106)))

    def test_diagnostic_landmarks_survive_clear_draw_and_swaps(self):
        marks=diagnostic_grid()
        for master,fps in ((False,30),(True,30),(True,15)):
            result=convert(self.mod,self.fixture.timeline(),Settings(display_mode='simple',
                channel_scopes=False,master_scope=master,spectrum=False,
                diagnostic_grid=True,visual_fps=fps),[SampleSettings(bits=8) for _ in range(31)])
            arm=TrackedArm(result.rom,result.report['arm_bytes']);arm.ram[:]=b'\xa5'*8192;arm.run()
            changed=False
            for frame in range(9):
                for buffer in (0,BUFFER_STRIDE):
                    pixels=bytes(arm.read(RAM+buffer+i,1) for i in range(len(marks)))
                    # Every mark survives even while the back buffer is redrawn.
                    self.assertTrue(all((p&m)==m for p,m in zip(pixels,marks)))
                    if not master:self.assertEqual(pixels,marks)
                    changed |= pixels!=marks
                for _ in range(262):arm.run()
            self.assertEqual(changed,master)


if __name__=='__main__':unittest.main()
