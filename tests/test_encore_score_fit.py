import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from modmagic.convert import Prepared, SampleSettings
from modmagic.encore_arm.grain_stream import encode
from modmagic.encore_arm.fit import PhysicalFit
from modmagic.encore_arm.pack import BANK_HEADER_BYTES, EncoreCapacityError, physical_scores
from modmagic.encore_arm.score_fit import variants


def decode_span(notes, data):
    """Read the duration/mask and literal operands exactly as the ARM must."""
    pos = frame = 0
    result = []
    while data[pos]:
        duration, mask = data[pos:pos+2]
        pos += 2
        changes = {}
        for c in range(4):
            if not mask & (1<<c):
                continue
            step,offset,sid,gain,flag = notes[data[pos]]
            pos += 1
            if flag==2:
                offset *= data[pos]
                pos += 1
            if flag==3:
                offset = int.from_bytes(data[pos:pos+2],'little')
                pos += 2
            changes[c] = (sid,gain,int(bool(flag)),step,offset<<16)
        if changes:
            result.append((frame,changes))
        frame += duration
    assert pos==len(data)-1
    return result,frame


class EncoreScoreFitTest(unittest.TestCase):
    def offset_song(self):
        rows=[(3+i,{0:(1,16,1,100,(64*i)<<16)}) for i in range(400)]
        return SimpleNamespace(report={'rom_sha256':'offset-song'},events=rows,frames=405,prepared=[])

    def test_exact_offsets_selected_before_flash_fills_and_preserve_initial_rest(self):
        song=self.offset_song()
        compact,legacy=physical_scores(song,BANK_HEADER_BYTES)
        self.assertEqual((compact[3],legacy[3]),('grain',False))
        size=lambda entry: len(entry[1])+12*len(entry[0])
        self.assertLess(size(compact),size(legacy))
        self.assertLess(size(legacy),8192)
        self.assertEqual(decode_span(*compact[:2]),(song.events,song.frames))
        song.report['encore_sequential_score']=False
        self.assertEqual(physical_scores(song,BANK_HEADER_BYTES),[legacy])

    def test_timing_failure_retries_same_instruments_with_other_exact_decoder(self):
        song=self.offset_song()
        fit=PhysicalFit(None,'2x',524,None,0,None)
        fit.enforce_timing=True
        modes=[]
        def build(trial,progress):
            mode=trial.report['encore_sequential_score']
            modes.append(mode)
            self.assertIs(trial.prepared,song.prepared)
            self.assertIs(trial.events,song.events)
            fit.selected=trial.report['rom_sha256']
            fit.artifacts=({'sample_layout':'linear','placement':{
                'nominal':{'missed_pairs':0},'slow_card':{'missed_pairs':int(mode=='grain')}}},b'',b'')
        with patch.object(fit,'_compile_score',build), patch.object(fit,'check_timing',return_value={'passed':True}):
            self.assertTrue(fit.accepts(song,None,link=True))
        self.assertEqual(modes,['grain',False])
        self.assertNotIn('encore_sequential_score',song.report)

    def test_failed_timing_never_launches_an_impossible_dictionary_replay(self):
        song=self.offset_song()
        fit=PhysicalFit(None,'2x',524,None,0,None)
        candidates=[([],b'\0',1,'grain'),([None]*3000,b'\0',1,False)]
        with patch('modmagic.encore_arm.fit.physical_scores',return_value=candidates), \
                patch.object(fit,'_compile_score',side_effect=EncoreCapacityError('timing failed')) as compile_score:
            with self.assertRaisesRegex(EncoreCapacityError,'timing failed'):
                fit.compile(song,None)
        self.assertEqual(compile_score.call_count,1)
        self.assertEqual(compile_score.call_args.args[0].report['encore_sequential_score'],'grain')

    def test_classic_scope_retimes_the_exact_bank_after_a_late_bus_return(self):
        song=self.offset_song()
        song.report['encore_sequential_score']='grain'
        for second,expected in (({'passed':True,'direct_sd':{'passed':True}},True),
                                ({'passed':True,'direct_sd':{'status':'unavailable'}},False)):
            with self.subTest(second=second):
                fit=PhysicalFit(None,'2x',524,None,0,None)
                fit.enforce_timing=True
                clocks=[]
                def build(trial,progress,*,slice_ticks=None):
                    self.assertIs(trial.events,song.events)
                    self.assertIs(trial.prepared,song.prepared)
                    clocks.append(slice_ticks)
                    fit.selected=trial.report['rom_sha256']
                    fit.artifacts=({'sample_layout':'linear','custom_playfield':False,'placement':{
                        p:{'missed_pairs':0} for p in ('nominal','slow_card')}},b'',b'')
                late={'passed':False,'early_bus_accesses':1,'audio_underruns':0}
                with patch.object(fit,'_compile_score',build), patch.object(fit,'check_timing',side_effect=[late,second]):
                    self.assertEqual(fit.accepts(song,None,link=True),expected)
                self.assertEqual(clocks,[None,840])

    def test_literal_decoder_round_trip(self):
        rows = []
        for i in range(256):
            rows.append((i,{0:(1,16,1,100,(i*256)<<16),
                            1:(2,16,1,101,(i*i)<<16)}))
        rows.append((600,{2:(0,0,0,0,0)}))
        notes,stream,width = encode(rows,907)
        self.assertEqual(width,1)
        self.assertEqual({n[4] for n in notes},{0,1,2,3})
        self.assertEqual(decode_span(notes,stream),(rows,907))

    def test_rewrite_keeps_timing_voices_and_locked_starts(self):
        sound=np.tile(np.arange(32,dtype=np.int16),1024)
        packet=Prepared(sound,b'',len(sound),8,1)
        options=[SampleSettings(),SampleSettings(locked=True)]
        rows=[(i,{c:(c+1,16,1,65536,(i%256*64)<<16) for c in (0,1)})
              for i in range(1024)]
        bank=SimpleNamespace(report={},events=rows,frames=len(rows),
                             prepared=[packet]*3,sample_settings=options)
        schedule,record=next(variants(bank))
        self.assertGreater(record['changed_triggers'],0)
        self.assertLess(record['after']['resident_bytes'],record['before']['resident_bytes'])
        for (fr,source),(updated,trial) in zip(rows,schedule,strict=True):
            self.assertEqual(fr,updated)
            self.assertEqual(trial[1],source[1])
            self.assertEqual(trial[0][:4],source[0][:4])
            if source[0][4]==0:
                self.assertEqual(trial[0][4],0)
