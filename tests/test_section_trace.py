"""Exercise emitted Thumb at every point of every section mode."""
import struct,unittest
import numpy as np
from build_demo import Thumb
from verify_demo import Arm
from modmagic.arm_player import Ops
from modmagic.section_trace import SectionBook,emit,LENGTHS
from modmagic.trace_codec import make_book,DEFAULT_SKIPS,TRANSFORMS
from modmagic.flex_trace import Geometry,Book,bytes_for_codes,decode_blocks
from validation.trace_region_formats import pack_pages,decode_pages,pcm_bytes

class SectionTests(unittest.TestCase):
    def exercise(self,book,packet,expected,indices=None,*,cache=False,compact=False):
        t=Thumb();o=Ops(t)
        t.literal(0,0x40000004);o.ld(1,0)
        t.literal(3,0x2800|(3<<30));t.literal(7,0x2500)
        channel=4 if cache else 9
        o.mov(2,23);o.mov(4,channel);o.mov(5,11);o.mov(6,13)
        emit(t,cache=cache,compact_pages=compact)
        t.literal(1,0x40000000);o.st(0,1)
        for i,reg in enumerate((2,4,5,6,7),2):o.st(reg,1,i)
        t.emit(0x4770)
        rom=bytearray(32768);code=t.build();rom[0x1800:0x1800+len(code)]=code
        struct.pack_into('<I',rom,0x2500,0x4000)
        rom[0x2800:0x2820]=book.descriptor(0x3000)
        rom[0x3000:0x3000+len(book.pool)]=book.pool
        rom[0x4000:0x4000+len(packet)]=packet
        arm=Arm(bytes(rom))
        for i in range(len(expected)) if indices is None else indices:
            arm.write(0x40000004,int(i),4);arm.run()
            self.assertEqual(arm.read(0x40000000,4),int(expected[i])&0xffffffff,i)
            self.assertEqual([arm.read(0x40000000+4*j,4) for j in range(2,7)],[23,channel,11,13,0x2500])

    def test_all_modes_and_partial_last_section(self):
        rng=np.random.default_rng(374)
        pool=rng.integers(-128,128,2048,dtype=np.int8).tobytes()
        bank=make_book(pool,DEFAULT_SKIPS,TRANSFORMS);books={};chunks=[]
        for n in LENGTHS:
            g=Geometry(2048,n,3);books[n]=Book(g,pool,DEFAULT_SKIPS)
            codes=rng.integers(0,1<<24,768//n,dtype=np.uint32)
            chunks.append(bytes_for_codes(g,codes))
        chunks.extend([pcm_bytes(rng.integers(-128,128,768,dtype=np.int16),4),
                       pcm_bytes(rng.integers(-128,128,117,dtype=np.int16),8)])
        packet=pack_pages(range(8),chunks)
        expected=decode_pages(packet,7*768+117,books)
        self.exercise(SectionBook(bank),packet,expected)
        # Linear playback crosses every fixed, adaptive, and PCM page boundary.
        # Revisit the same points in reverse through populated quarter-runs.
        self.exercise(SectionBook(bank),packet,expected,
                      [*range(len(expected)),*range(len(expected)-1,-1,-3)],cache=True)
        from modmagic.convert import Prepared
        from modmagic.section_trace import compact_section_packets, expand_compact_pages
        sample = Prepared(expected,packet,len(expected),0,1,SectionBook(bank))
        packed, = compact_section_packets([sample])
        self.assertLess(len(packed.packed),len(packet))
        self.assertEqual(expand_compact_pages(packed.packed,len(expected)),packet)
        # Hit every directory slot, both sides of each boundary and the last partial page.
        indices = sorted({0, len(expected)-1, *range(0,len(expected),7),
                          *range(767,len(expected),768), *range(768,len(expected),768)})
        self.exercise(packed.trace_book,packed.packed,expected,indices,cache=True,compact=True)

    def test_fixed_patterns_cover_full_16_bit_index_range(self):
        rng=np.random.default_rng(184)
        pool=rng.integers(-128,128,2048,dtype=np.int8).tobytes()
        bank=make_book(pool,DEFAULT_SKIPS,TRANSFORMS)
        for n in LENGTHS:
            g=Geometry(2048,n,3);b=Book(g,pool,DEFAULT_SKIPS)
            codes=rng.integers(0,1<<24,(65535+n-1)//n,dtype=np.uint32)
            expected=decode_blocks(b,codes).ravel()[:65535]
            ids=np.unique(np.r_[np.arange(0,65535,n),np.arange(n-1,65535,n),65534])
            self.exercise(SectionBook(bank,n),bytes_for_codes(g,codes),expected,ids)
            self.exercise(SectionBook(bank,n),bytes_for_codes(g,codes),expected,
                          [65534,65533,65532,60,61,62,0,3,2,1,0],cache=True)


    def test_converter_selects_sections_and_preserves_locked_audio(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from modmagic.convert import Settings, SampleSettings, convert, estimate_size, plan_rom
        from modmagic.module import read_mod, sequence
        from tests.test_converter import fixture
        from validation.build_shared_vq import verify

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'sections.mod'
            fixture(path)
            mod = read_mod(path)
            timeline = sequence(mod)
            options = [SampleSettings(bits=8, codec='traceflex', trace_points=384) for _ in mod.samples]
            options[0].locked = True
            settings = Settings(display_mode='simple', spectrum=False, channel_scopes=False,
                                output_dither=True)
            baseline = plan_rom(mod, timeline, settings, options, sections=False)
            result = convert(mod, timeline, settings, options)
            variable = [stats for stats in result.report['sample_analysis']
                        if stats['codec'] == 'section-trace']
            self.assertTrue(variable)
            self.assertTrue(all(stats['trace']['section_points'] == 768 for stats in variable))
            self.assertEqual(result.prepared[1].trace_book.fixed_points, 384)
            np.testing.assert_array_equal(result.prepared[1].pcm, baseline[0][1].pcm)
            self.assertEqual(estimate_size(mod, timeline, settings, options)['used_bytes'],
                             result.report['used_bytes'])
            _, checks = verify(result, .12)
            self.assertGreater(checks['samples_checked'], 0)

if __name__=='__main__':unittest.main()
