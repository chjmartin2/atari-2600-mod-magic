"""Regression cases exposed by Alf: long songs and silent voice progression."""
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
from modmagic.module import Module, Sample, Voice, Timeline, read_mod, sequence
from modmagic.convert import Settings, SampleSettings, convert, render_result, FPS
from verify_demo import Arm
from build_demo import AUDIO
from modmagic.arm_player import EVENTS


class AlfTests(unittest.TestCase):
    def test_full_alf_fits_and_keeps_main_samples(self):
        path=Path(__file__).resolve().parents[1]/'examples'/'Alf.mod'
        if not path.exists(): self.skipTest('Local Alf MOD not installed')
        mod=read_mod(path); timeline=sequence(mod)
        self.assertAlmostEqual(timeline.duration,157.44,places=3)
        self.assertEqual(len(mod.orders),21)
        result=convert(mod,timeline,Settings(mixer_rate=7867),[SampleSettings() for _ in range(31)])
        self.assertLessEqual(result.report['used_bytes'],32768)
        self.assertAlmostEqual(result.report['duration'],157.44,delta=.02)
        # These were erased completely by the old /32 automatic fitting.
        for sid in (1,6,8,9,10,11):
            self.assertGreater(np.count_nonzero(result.prepared[sid].pcm),1,f'Sample {sid} lost its signal')
        self.assertEqual({c for _,changes in result.events for c in changes},{0,1,2,3})

    def test_silent_voice_advances_and_finished_voice_stays_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.mod'; path.write_bytes(b'synthetic voice state regression')
            pcm=np.rint(100*np.sin(np.arange(256)*2*np.pi/37)).astype(np.int8)
            blank=Sample('',np.zeros(0,dtype=np.int8),0,0,0,0)
            for loop in (False,True):
                sample=Sample('test',pcm,64,0,64 if loop else 256,256)
                mod=Module(path,'regression',[sample]+[blank]*30,[0],[])
                ticks=[]
                for tm,vol,trigger in ((0,64,1),(.02,0,1),(.06,64,1),(.10,32,1),(.15,64,2),(.20,0,2),(.25,64,2)):
                    ticks.append((tm,(Voice(1,4096,vol,trigger),Voice(),Voice(),Voice())))
                timeline=Timeline(ticks,[],.35,[],[])
                result=convert(mod,timeline,Settings(mixer_rate=7867, filter=False),[SampleSettings(divide=1) for _ in range(31)])
                reference=render_result(result); arm=Arm(result.rom); arm.run()
                for index,expected in enumerate(reference):
                    arm.run()
                    self.assertEqual((arm.read(AUDIO,1)-8)*3500,int(expected),f'loop={loop}, sample={index}')

    def test_extended_wait_wide_pitch_table_and_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.mod'; path.write_bytes(b'compact codec boundaries')
            pcm=np.rint(100*np.sin(np.arange(1024)*2*np.pi/43)).astype(np.int8)
            blank=Sample('',np.zeros(0,dtype=np.int8),0,0,0,0)
            mod=Module(path,'codec',[Sample('loop',pcm,64,0,128,1024)]+[blank]*30,[0],[])
            ticks=[(0,(Voice(1,2048,64,1,7),Voice(),Voice(),Voice()))]
            trigger=1; offset=7
            for i in range(258):
                if i%17==0: trigger+=1; offset=(i*3)%512
                ticks.append(((270+i)/FPS,(Voice(1,2055+i*7,64 if i%2 else 32,trigger,offset),Voice(),Voice(),Voice())))
            timeline=Timeline(ticks,[],(270+259)/FPS,[],[])
            result=convert(mod,timeline,Settings(mixer_rate=7867, filter=False,event_codec='legacy'),[SampleSettings(divide=1) for _ in range(31)])
            packet_start,pitch_count=struct.unpack_from('<II',result.rom,EVENTS)
            pitch_count &= 0x7fffffff
            self.assertGreater(pitch_count,256)
            self.assertEqual(result.rom[packet_start],255)
            self.assertEqual(struct.unpack_from('<H',result.rom,packet_start+1)[0],270)
            reference=render_result(result); arm=Arm(result.rom); arm.run()
            for index,expected in enumerate(reference):
                arm.run()
                self.assertEqual((arm.read(AUDIO,1)-8)*3500,int(expected),f'sample={index}')


if __name__=='__main__': unittest.main()
