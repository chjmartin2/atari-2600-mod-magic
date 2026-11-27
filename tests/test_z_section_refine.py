import unittest
import numpy as np

from modmagic.convert import Prepared
from modmagic.flex_trace import FORMAT, bytes_for_codes, decode_blocks, read_codes
from modmagic.section_trace import LENGTHS, SectionBook
from modmagic.z_encoder import _books, _pages, _seed_bank, _with_pages
from modmagic.z_section_refine import section_selector_proposals
from validation.trace_region_formats import decode_pages


class TraceSelectorRefitTests(unittest.TestCase):
    def sample(self, count):
        rng = np.random.default_rng(811)
        bank = _seed_bank(rng.integers(-88,89,2048,dtype=np.int16))
        book = _books(bank)[48]
        geometry = book.geometry
        unity = geometry.gains.index((16,)*4)
        codes = np.arange((count+47)//48,dtype=np.uint32) * 48 | np.uint32(unity << geometry.mode_shift)
        wave = decode_blocks(book,codes).ravel()[:count]
        packet = bytes_for_codes(geometry,codes)
        sample = Prepared(wave,packet,count,FORMAT,1,SectionBook(bank,48))
        return sample,decode_blocks(book,codes+3).ravel()[:count]

    def test_fixed_width_partial_last_block_independent_decode(self):
        original,source = self.sample(145)
        stats = {}
        proposals = list(section_selector_proposals(original,source,1,stats=stats))
        self.assertTrue(proposals)
        self.assertEqual(stats['selectors'],4)
        self.assertEqual(stats['codeword_evaluations'],4*47*2)
        self.assertEqual(stats['packet_bytes'],12)
        self.assertLessEqual(len(proposals),3)
        book = _books(original.trace_book.pool)[48]
        for label,result in proposals:
            self.assertEqual(len(result.packed),len(original.packed))
            self.assertEqual(result.trace_book,original.trace_book)
            self.assertEqual(result.loop_start,original.loop_start)
            codes = read_codes(book.geometry,result.packed)
            np.testing.assert_array_equal(result.pcm,decode_blocks(book,codes).ravel()[:145])
        np.testing.assert_array_equal(proposals[-1][1].pcm,source)
        self.assertEqual(list(section_selector_proposals(original,original.pcm)),[])

    def test_directory_and_literal_page_remain_unchanged(self):
        fixed,source = self.sample(768+21)
        pages = _pages(fixed)
        pages[1] = (7, bytes(range(21)))
        mixed = _with_pages(fixed,pages,retain_fixed=False)
        stats = {}
        result = list(section_selector_proposals(mixed,source,stats=stats))[-1][1]
        self.assertEqual(stats['literal_pages'],1)
        self.assertEqual(_pages(mixed)[1],_pages(result)[1])
        self.assertEqual(mixed.packed[:8],result.packed[:8])
        self.assertEqual(len(result.packed),len(mixed.packed))
        np.testing.assert_array_equal(result.pcm,decode_pages(result.packed,len(source),_books(mixed.trace_book.pool)))
        np.testing.assert_array_equal(result.pcm[:768],source[:768])

    def test_bounds_and_unrelated_codecs(self):
        fixed,source = self.sample(64)
        with self.assertRaises(ValueError):
            list(section_selector_proposals(fixed,source,0))
        with self.assertRaises(ValueError):
            list(section_selector_proposals(fixed,source,fractions=(0,)))
        with self.assertRaises(ValueError):
            list(section_selector_proposals(fixed,source[:-1]))
        other=Prepared(source,b'\0',64,4,1)
        self.assertEqual(list(section_selector_proposals(other,source)),[])


if __name__=='__main__':
    unittest.main()
