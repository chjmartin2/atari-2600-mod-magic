import sys, struct, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from modmagic.module import read_mod, sequence
from modmagic.convert import Settings, SampleSettings, convert, render_result, estimate_size
from verify_demo import Arm, verify_kernel
from build_demo import AUDIO

def fixture(path):
    """Original four-voice melody; no third-party music in the repository."""
    data=bytearray(1084+1024)
    data[:20]=b'MOD MAGIC TEST'.ljust(20,b'\0'); data[950]=1; data[1080:1084]=b'M.K.'
    for i in range(4):
        h=20+30*i; n=128 if i<3 else 512
        data[h:h+22]=f'Original voice {i+1}'.encode().ljust(22,b'\0')
        struct.pack_into('>H',data,h+22,n//2); data[h+25]=48
        if i<3: struct.pack_into('>H',data,h+28,n//2)
        wave=np.rint(np.sin(np.arange(n)*2*np.pi/32)*100).astype(np.int8)
        if i==3: wave=(wave*np.linspace(1,0,n)).astype(np.int8)
        data.extend(wave.tobytes())
    for row in range(0,64,4):
        for ch in range(4):
            period=[428,339,285,214][(row//4+ch)%4]; ins=ch+1
            off=1084+row*16+ch*4
            data[off:off+4]=bytes([(ins&0xf0)|(period>>8),period&255,(ins&15)<<4,0])
    path.write_bytes(data)

class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.path=Path(self.tmp.name)/'test.mod'; fixture(self.path)
        self.mod=read_mod(self.path); self.time=sequence(self.mod)
    def tearDown(self): self.tmp.cleanup()
    def test_parse_and_reject(self):
        self.assertEqual(len(self.mod.patterns),1); self.assertAlmostEqual(self.time.duration,7.68)
        self.path.write_bytes(b'bad')
        with self.assertRaises(ValueError): read_mod(self.path)
    def test_arm_matches_preview(self):
        for bits in (4,8):
            result=convert(self.mod,self.time,Settings(mixer_rate=7867, end=.3),[SampleSettings(bits=bits) for _ in range(31)])
            pcm=render_result(result); arm=Arm(result.rom); arm.run(); actual=[]; peak=0
            for _ in pcm:
                peak=max(peak,arm.run()); actual.append((arm.read(AUDIO,1)-8)*3500)
            np.testing.assert_array_equal(actual,pcm)
            self.assertEqual(len(result.rom),32768)
            print('ARM exact samples',bits,len(pcm),'peak instructions',peak)
    def test_budget_and_palette(self):
        from modmagic.themes import THEMES, palette
        for name in THEMES: self.assertEqual(len(palette(name)),1024)
        result=convert(self.mod,self.time,Settings(mixer_rate=7867),[SampleSettings() for _ in range(31)])
        self.assertGreater(result.report['free_bytes'],0)
        for latency in (0,10,19): verify_kernel(result.rom,latency)

    def test_full_song_wrap(self):
        result=convert(self.mod,self.time,Settings(mixer_rate=7867),[SampleSettings() for _ in range(31)])
        pcm=render_result(result); arm=Arm(result.rom); arm.run(); peak=visible=0
        # Entire arrangement, all retriggers, one-shot ends, then the next loop.
        expected=np.concatenate((pcm,pcm[:131*3]))
        for i,value in enumerate(expected):
            count=arm.run(); peak=max(peak,count)
            if 21<=i%131<101: visible=max(visible,count)
            self.assertEqual((arm.read(AUDIO,1)-8)*3500,int(value),i)
        print('Full song + wrap exact:',len(expected),'samples; peak',peak,'visible',visible)

    def test_budget_failure_and_autofit(self):
        rng=np.random.default_rng(55)
        for s in self.mod.samples[:4]:
            s.pcm=rng.integers(-128,128,60000,dtype=np.int8); s.loop_start=s.loop_end=60000
        opts=[SampleSettings(bits=8,divide=1) for _ in range(31)]
        with self.assertRaisesRegex(ValueError,'over budget'): convert(self.mod,self.time,Settings(mixer_rate=7867, auto_fit=False),opts)
        raw=estimate_size(self.mod,self.time,Settings(mixer_rate=7867, auto_fit=False),opts)
        self.assertGreater(raw['used_bytes'],32768)
        preview=estimate_size(self.mod,self.time,Settings(mixer_rate=7867),opts)
        r=convert(self.mod,self.time,Settings(mixer_rate=7867),opts)
        self.assertEqual(preview['used_bytes'],r.report['used_bytes'])
        self.assertEqual(preview['auto_fit_changes'],r.report['auto_fit_changes'])
        self.assertLessEqual(r.report['used_bytes'],32768); self.assertTrue(r.report['auto_fit_changes'])
        self.assertEqual(opts[0].divide,1,'Auto-fit must not mutate caller settings')

    def test_sparse_channel_events(self):
        # Exercise every channel mask, not just simultaneous four-voice notes.
        for row in range(1,16):
            self.mod.patterns[0][row]=[(ch+1,428-ch*30,0xc,40+row) if row&(1<<ch) else (0,0,0,0) for ch in range(4)]
        timeline=sequence(self.mod)
        result=convert(self.mod,timeline,Settings(mixer_rate=7867, end=2),[SampleSettings() for _ in range(31)])
        pcm=render_result(result); arm=Arm(result.rom); arm.run()
        for i,value in enumerate(pcm):
            arm.run()
            self.assertEqual((arm.read(AUDIO,1)-8)*3500,int(value),f'sample {i}')

    def test_size_preview_matches_export(self):
        for bits,divide,end in ((4,2,0),(8,1,.5),(4,8,1.5)):
            opts=[SampleSettings(bits=bits,divide=divide) for _ in range(31)]
            settings=Settings(mixer_rate=7867, end=end)
            preview=estimate_size(self.mod,self.time,settings,opts)
            result=convert(self.mod,self.time,settings,opts)
            for key in ('used_bytes','free_bytes','event_bytes','sample_bytes'):
                self.assertEqual(preview[key],result.report[key],key)
            self.assertEqual(preview['used_bytes'],sum(preview[k] for k in ('fixed_bytes','alignment_bytes','event_bytes','sample_bytes')))

    def test_effect_refusal_and_trim_guard(self):
        self.mod.patterns[0][1][0]=(0,0,0xe,0xf1)
        timeline=sequence(self.mod)
        self.assertIn('EFx',timeline.unsupported)
        with self.assertRaisesRegex(ValueError,'Unsupported'): convert(self.mod,timeline,Settings(mixer_rate=7867),[SampleSettings() for _ in range(31)])
        from modmagic.convert import prepare
        with self.assertRaisesRegex(ValueError,'loop'): prepare(self.mod.samples[0],SampleSettings(trim=16))

if __name__=='__main__': unittest.main()
