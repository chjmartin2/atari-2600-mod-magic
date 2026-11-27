"""Flexible layouts must decode identically in Python and in the cartridge."""
from dataclasses import replace
from collections import OrderedDict
from contextlib import closing
import os
import sqlite3
from tempfile import TemporaryDirectory
from threading import get_ident
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.convert import SampleSettings, convert, estimate_size, save_result
from modmagic.flex_search import assign, blocks_for, starting_pool, train
from modmagic.flex_trace import Book, Geometry, decode_blocks, route_addresses, seed_skips
from modmagic import flex_candidates, trace_selector_native
from modmagic import trace_cuda, trace_parallel, trace_screen_cache
from modmagic.progress import Cancelled, WorkUnits
from modmagic.presets import single_scope
import test_fast_audio


class FlexibleTraceTests(unittest.TestCase):
    def test_parallel_weighted_search_keeps_selectors_ties_and_caller_progress(self):
        rng = np.random.default_rng(71)
        g = Geometry(1024, 48, 3)
        motif = rng.integers(-32, 33, 64, dtype=np.int8)
        book = Book(g, np.tile(motif, 16).tobytes(), seed_skips(g))
        target, weights = blocks_for(rng.integers(-128, 128, g.points*68+13, dtype=np.int8).tobytes(), g)
        weights *= rng.uniform(0, .001, weights.shape).astype(np.float32)
        weights[::13] = 0
        updates = []
        caller = get_ident()
        def progress(_, message):
            self.assertEqual(get_ident(), caller)
            updates.append(message.completed)
        with patch.object(trace_cuda, 'assign_exact', return_value=None):
            with patch.object(trace_parallel, 'worker_count', return_value=1):
                serial = assign(book, target, weights, 0)
            with patch.object(trace_parallel, 'worker_count', return_value=3):
                parallel = assign(book, target, weights, 0, progress)
        np.testing.assert_array_equal(parallel, serial)
        self.assertTrue(np.all(parallel[::13] == 0))
        self.assertEqual(updates, [0, 32, 64, 69])

    def test_cancelled_parallel_screen_never_commits_partial_results(self):
        raw = bytes(range(256))*2
        pool = bytes(range(256))*4
        profiles = (*flex_candidates.PROFILES[:3], ((32,2),(64,3),(96,3),(128,2),(96,4),(64,1)))
        with patch.object(flex_candidates,'PROFILES',profiles), patch.object(
                flex_candidates,'_screens',OrderedDict()), patch.object(trace_screen_cache,'lookup',return_value=None), patch.object(
                trace_screen_cache,'store') as save:
            def stop(done):
                if done==2:raise Cancelled()
            with patch.object(trace_parallel,'worker_count',return_value=2):
                with self.assertRaises(Cancelled):
                    flex_candidates._screen_layouts(raw,pool,None,3,False,stop)
                self.assertFalse(flex_candidates._screens)
                save.assert_not_called()
                progress = []
                parallel = flex_candidates._screen_layouts(raw,pool,None,3,False,progress.append)
            self.assertEqual(progress, [1,2,3,4,5,6,6])
            flex_candidates._screens.clear()
            with patch.object(trace_parallel,'worker_count',return_value=1):
                serial = flex_candidates._screen_layouts(raw,pool,None,3,False,lambda _:None)
            self.assertEqual(parallel,serial)

    def test_accelerated_selectors_match_numpy_on_wraps_ties_and_padding(self):
        if trace_selector_native.library() is None:
            self.skipTest('Native Trace library unavailable on this host')
        rng = np.random.default_rng(19)
        g = Geometry(512,84,4)
        pool = rng.integers(-4,5,g.pool_size,dtype=np.int8).tobytes()
        book = Book(g,pool,seed_skips(g))
        raw = rng.integers(-128,128,g.points*33+19,dtype=np.int8).tobytes()
        target,weights = blocks_for(raw,g)
        for paths,mask in ((4,weights),(0,weights*.000137)):
            with patch.object(trace_selector_native,'library',return_value=None):
                expected = assign(book,target,mask,paths)
            updates = []
            actual = assign(book,target,mask,paths,lambda _,m:updates.append(m))
            np.testing.assert_array_equal(actual,expected)
            self.assertTrue(all(isinstance(m,WorkUnits) for m in updates))
            self.assertEqual([m.completed for m in updates],[0,32,34])
            self.assertEqual(updates[-1].total,34)

    def test_complete_screens_are_reused_after_a_cancelled_retry(self):
        raw = np.arange(250,dtype=np.uint8).tobytes()
        pool = bytes(range(128))
        with patch.object(flex_candidates,'_screens',OrderedDict()), patch.object(
                flex_candidates,'assign',wraps=assign) as search:
            def stop(done):
                if done==2:raise Cancelled()
            with self.assertRaises(Cancelled):
                flex_candidates._screen_layouts(raw,pool,None,0,False,stop)
            self.assertFalse(flex_candidates._screens)
            result = flex_candidates._screen_layouts(raw,pool,None,0,False,lambda _:None)
            count = search.call_count
            updates = []
            again = flex_candidates._screen_layouts(raw,pool,None,0,False,updates.append)
            self.assertEqual(again,result)
            self.assertEqual(updates,[len(flex_candidates.QUICK)])
            self.assertEqual(search.call_count,count)
            flex_candidates._screen_layouts(raw[:-1],pool,None,0,False,lambda _:None)
            self.assertGreater(search.call_count,count)

    def test_exhaustive_disk_cache_validates_scores_and_recomputes_damage(self):
        raw = bytes(range(240))
        pool = bytes(range(128))
        profiles = (*flex_candidates.PROFILES[:3],((24,1),(64,2),(96,3)))
        with TemporaryDirectory() as folder, patch.dict(os.environ,MODMAGIC_CACHE_DIR=folder), patch.object(
                flex_candidates,'PROFILES',profiles), patch.object(flex_candidates,'_screens',OrderedDict()), patch.object(
                flex_candidates,'assign',wraps=assign) as search:
            def screen():
                flex_candidates._screens.clear()
                return flex_candidates._screen_layouts(raw,pool,None,3,False,lambda _:None)
            result = screen()
            self.assertEqual(search.call_count,3)
            self.assertEqual(screen(),result)
            self.assertEqual(search.call_count,3)
            with closing(sqlite3.connect(trace_screen_cache._path())) as db,db:
                db.execute('UPDATE layouts SET scores=zeroblob(24)')
            self.assertEqual(screen(),result)
            self.assertEqual(search.call_count,6)
            self.assertEqual(screen(),result)
            self.assertEqual(search.call_count,6)

    def test_one_rom_mixes_lengths_widths_and_pools(self):
        fixture = test_fast_audio.FastAudioTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        mod, timeline = fixture.make_module(), fixture.timeline()
        options = [SampleSettings(bits=8) for _ in mod.samples]
        geometries = ((512,28,1),(512,60,2),(512,192,3),(1024,384,4))
        for i,(size,points,width) in enumerate(geometries):
            options[i] = replace(options[i],codec='traceflex',trace_pool=size,
                                 trace_points=points,trace_width=width)
        settings = replace(single_scope(),output_dither=True,auto_fit=False)
        result = convert(mod,timeline,settings,options)
        proof = result.report['flex_trace']
        self.assertEqual(sorted(pool['bytes'] for pool in proof['pools']),[512,1024])
        self.assertEqual(proof['descriptor_bytes'],sum(Geometry(*g).descriptor_size for g in geometries))
        for slot,g in enumerate(geometries,1):
            p = result.prepared[slot]
            self.assertEqual(p.trace_book.geometry,Geometry(*g))
            self.assertEqual(len(p.packed),Geometry(*g).stream_size(len(p.pcm)))
        self.assertEqual(estimate_size(mod,timeline,settings,options)['used_bytes'],result.report['used_bytes'])
        fixture.run_audio(result,15734,wrap_frames=0)

    def test_exact_path_search_covers_reverse_and_partial_patterns(self):
        rng = np.random.default_rng(63)
        g = Geometry(128,20,2)
        book = Book(g,rng.integers(-100,101,g.pool_size,dtype=np.int8).tobytes(),seed_skips(g))
        target,weights = blocks_for(rng.integers(-100,101,15,dtype=np.int8).tobytes(),g)
        result = assign(book,target,weights,0)
        candidates = np.arange(1<<(g.mode_shift+g.mode_bits),dtype=np.uint32)
        bank = decode_blocks(book,candidates)
        error = np.sum((bank-target)**2*weights,axis=1)
        actual = np.sum((decode_blocks(book,result)-target)**2*weights)
        self.assertEqual(actual,error.min())

    def test_rom_address_mask_applies_to_every_join_and_keeps_absolute_starts(self):
        rng = np.random.default_rng(23)
        geometry = Geometry(128,20,2)
        pool = rng.integers(-128,128,128,dtype=np.int8).tobytes()
        book = Book(geometry,pool,seed_skips(geometry))
        target,weights = blocks_for(pool[73:91],geometry)
        eligible = np.zeros(128,dtype=bool)
        eligible[70:92] = True
        eligible[96:117] = True
        candidates = np.arange(1<<(geometry.mode_shift+geometry.mode_bits),dtype=np.uint32)
        legal = candidates[eligible[route_addresses(geometry,book.skips,candidates)].all(axis=1)]
        best = np.min(np.sum((decode_blocks(book,legal)-target)**2*weights,axis=1))
        for paths in (0,8):
            codes = assign(book,target,weights,paths,eligible=eligible)
            self.assertTrue(eligible[route_addresses(geometry,book.skips,codes)].all())
            if paths == 0:
                self.assertEqual(np.sum((decode_blocks(book,codes)-target)**2*weights),best)

    def test_imported_pool_is_shared_and_matching_selectors_survive(self):
        fixture = test_fast_audio.FastAudioTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        mod, timeline = fixture.make_module(), fixture.timeline()
        options = [SampleSettings(bits=8) for _ in mod.samples]
        options[0] = replace(options[0],codec='trace24')
        options[1] = replace(options[1],codec='trace24')
        settings = replace(single_scope(),auto_fit=False,output_dither=True,trace_sections=False)
        legacy = convert(mod,timeline,settings,options)
        archive = mod.path.with_suffix('.bin')
        save_result(legacy,archive)
        options[0] = replace(options[0],codec='traceflex',trace_reuse=True)
        options[2] = replace(options[2],codec='traceflex',trace_reuse=True,trace_points=80,trace_width=2)
        result = convert(mod,timeline,replace(settings,trace_source=str(archive)),options)
        self.assertEqual(result.report['shared_vq']['dictionary_count'],1)
        np.testing.assert_array_equal(result.prepared[1].pcm,legacy.prepared[1].pcm)
        fixture.run_audio(result,15734,wrap_frames=0)

    def test_training_refits_one_pool_against_different_geometries(self):
        g1,g2 = Geometry(256,32,1),Geometry(256,76,3)
        samples = tuple(np.rint(90*np.sin(np.arange(680)*rate)).astype(np.int8).tobytes()
                        for rate in (.062,.087))
        entries = ((g1,samples[0],1.),(g2,samples[1],2.))
        initial = starting_pool(tuple((raw,weight) for _,raw,weight in entries),256)
        messages = []
        books = train(entries,256,0,lambda _,message:messages.append(message))
        self.assertEqual(books[g1].pool,books[g2].pool)
        self.assertTrue(any('pass 1/1' in entry for entry in messages))
        before = after = 0.
        for g,raw,priority in entries:
            x,valid = blocks_for(raw,g,48)
            w = valid*priority/max(np.sum(valid*x*x),64*valid.sum(),1.)
            seed = Book(g,initial,seed_skips(g))
            before += np.sum(w*(x-decode_blocks(seed,assign(seed,x,w,6)))**2)
            after += np.sum(w*(x-decode_blocks(books[g],assign(books[g],x,w,6)))**2)
        self.assertLessEqual(after,before)


if __name__ == '__main__':
    unittest.main()
