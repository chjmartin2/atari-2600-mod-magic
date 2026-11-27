"""Research formats must count and decode actual bytes, including partial ends."""
import unittest
import numpy as np
from modmagic.flex_trace import Geometry,Book,bytes_for_codes,seed_skips,AlignedWideGeometry,route_addresses
from validation.trace_region_formats import (pack_patches,decode_patches,pack_pages,decode_pages,pcm_bytes,pcm_decode,PAGE)


class RegionFormats(unittest.TestCase):
    def test_patches_preserve_unpatched_points_and_roundtrip_signed_pcm(self):
        original=np.arange(400,dtype=np.int16)%100-50
        patch=np.array([-128,-40,-1,0,1,64,127],np.int16)
        data=pack_patches(b'base codes',[(0,8,patch),(101,4,patch)])
        decoded=decode_patches(data,original)
        np.testing.assert_array_equal(decoded[:7],patch)
        np.testing.assert_array_equal(decoded[7:101],original[7:101])
        np.testing.assert_array_equal(decoded[101:108],pcm_decode(pcm_bytes(patch,4),7,4))
        self.assertEqual(len(data),6+2*7+10+7+4)

    def test_paged_pcm_and_trace_with_partial_final_page(self):
        g=Geometry(2048,192,3)
        b=Book(g,(np.arange(2048)%200-100).astype(np.int8).tobytes(),seed_skips(g))
        pcm=(np.arange(PAGE)%200-100).astype(np.int16)
        raw1=pcm_bytes(pcm,8);raw2=bytes_for_codes(g,np.array([0],np.uint32))
        packed=pack_pages([7,3],[raw1,raw2])
        output=decode_pages(packed,PAGE+113,{192:b})
        np.testing.assert_array_equal(output[:PAGE],pcm)
        from modmagic.flex_trace import decode_blocks
        np.testing.assert_array_equal(output[PAGE:],decode_blocks(b,np.array([0],np.uint32))[0,:113])
        self.assertEqual(len(packed),4+4+PAGE+3)
        with self.assertRaises(ValueError):pack_pages([7],[bytes(8193)])

    def test_full_wide_uses_all_24_bits_and_reaches_odd_bytes(self):
        g=AlignedWideGeometry(32768,192,3)
        self.assertEqual((g.start_bits,g.skip_bits,g.mode_shift+g.mode_bits),(14,2,24))
        self.assertEqual((1<<g.start_bits)*g.skip_count**3*len(g.gains),1<<24)
        pos=route_addresses(g,seed_skips(g),np.array([0,(1<<24)-1],np.uint32))
        self.assertTrue(np.any(pos&1))
        self.assertTrue(np.all((pos>=0)&(pos<32768)))


if __name__=='__main__':unittest.main()
