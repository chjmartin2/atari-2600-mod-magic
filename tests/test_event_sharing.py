"""Physical dictionary sharing must preserve the streaming EVC3 decoder contract."""
import struct
import unittest

from modmagic.audio import FPS
from modmagic.convert import Settings
from modmagic import event_codec
from modmagic.event_sharing import share_event_tables
from modmagic.arm_player import EVENTS
from modmagic.module import Timeline


def encode_family(count, pitches, modes, waits):
    rows = {}
    frames = 0
    for c, shift in enumerate((0,23,11,7)):
        pos = 0
        for index in range(count):
            # Private per-channel symbol orders, common musical instructions.
            k = (index+shift)%count
            sid,level = 1 + (k % modes)%20,1 + ((k % modes)//20)%64
            rows.setdefault(pos,{})[c] = (sid,level,1,k%pitches + 100,(k%modes//64)<<16)
            pos += 1 + (k % waits)
        frames = max(frames,pos)
    timeline = Timeline([],[],frames/FPS,[],[],[(.07,True),(.19,False)])
    return event_codec.encode(sorted(rows.items()),frames,timeline,Settings(),EVENTS)


class EventSharingTests(unittest.TestCase):
    def test_pack_formats_decode_identically_and_arm_addresses_are_aligned(self):
        cases = [
            (45,40,4,4,20,False),
            (303,93,24,5,20,True),
            (407,407,19,3,24,True),
            (1048,1048,300,100,48,True),
        ]
        for count,pitch,mode,wait,bits,wide_ids in cases:
            with self.subTest(bits=bits,wide_ids=wide_ids):
                original = encode_family(count,pitch,mode,wait)
                data = share_event_tables(original,EVENTS)
                info = event_codec.information(data,EVENTS)
                self.assertEqual(info["wide_ids"],wide_ids)
                actual_bits = 20 if info["packed20"] else 48 if info["wide"] and not info["packed24"] else 24
                self.assertEqual(actual_bits,bits)
                self.assertLess(len(data),len(original))
                self.assertEqual(event_codec.decode(data,EVENTS),event_codec.decode(original,EVENTS))
                self.assertEqual(info["filter_address"]%2,0)
                self.assertEqual(info["mode_address"]%info["mode_bytes"],0)
                for root,length,table,count,wait,_ in info["descriptors"]:
                    self.assertGreater(length,0)
                    self.assertEqual(wait%2,0)
                    self.assertTrue(EVENTS+136<=root<root+length<=EVENTS+len(data))
                    self.assertGreaterEqual(table,EVENTS+136)
                    self.assertLessEqual(table+(count*bits+7)//8,EVENTS+len(data))
                    if bits == 48:
                        self.assertEqual(table%2,0)

    def test_other_event_formats_are_preserved(self):
        data = struct.pack("<II",EVENTS+8,0x80000000) + bytes(180)
        self.assertIs(share_event_tables(data,EVENTS),data)
        self.assertIs(share_event_tables(b"",EVENTS),b"")

